"""Explicit models on a ghost-ring lattice as members of a coupled problem (`cuvox.core.coupling`).

A `Lattice` holds the settings of its steps and one interleaved state of the fields of the
`Model`s made on it, in their order. A model is `Rates` with the names its body reads but does
not advance (`inputs`) and the values it assigns besides its rates (`outputs`). `join`, every
model's joiner, compiles the models of a node on one lattice into one `Explicit`, and steps
the lattices of a node in turn, each reading the others' fields at the node (`Read`).
`Peridynamics` steps the bonds of `peridynamics.py` by velocity Verlet, `Wave` a pressure wave
of `scalar.py` or `maxwell.py`, each alone.
"""

import math
import re
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import NamedTuple

from ..core.adjoint import Bars
from ..core.backend import cp, cpt
from ..core.coupling import (
    Coupling,
    Input,
    Joined,
    Map,
    Member,
    Output,
    Rate,
    Reverse,
    Simultaneous,
    Staggered,
    _check_derivatives,
)
from ..core.graphs import TemporalBlock
from ..core.grid import Centres, Corners, Grid
from ..core.lattice import Simulation, interior
from .boundary import Dirichlet, Neumann
from .peridynamics import bond_counts, define_force
from .rates import Explicit, Rates, Read, Run, define_simulation, define_steps
from .scalar import PressureWave
from .wave import compile_kernels, define_driven_step, flatten_indices

_ATTRIBUTES = {
    "grid",
    "lattice",
    "rates",
    "inputs",
    "outputs",
    "compensated",
    "nonnegative",
    "transposed",
    "uniform",
}


# --------------------------------------- lattice -------------------------------------
@dataclass(eq=False)
class Lattice:
    """The nodes at the voxel centres of `grid`, a ghost ring along its closed axes: the settings of their steps and the state of the fields of the models on it."""

    grid: Grid
    dt: float  # time step
    threads: tuple[int, ...]  # threads per block, per axis
    precision: str = "float32"  # "float32" or "float64"
    _: KW_ONLY
    domain: cpt.NDArray | None = field(default=None, repr=False)  # (Nx) bool, stepped
    held: cpt.NDArray | None = field(default=None, repr=False)  # (Nx) bool, Dirichlet
    arithmetic: str | None = None  # "float32" or "float64" rates; the precision if None
    diagonals: bool = False  # nb2, open2, isolap and grad
    stages: tuple[float, ...] = (1.0,)  # dt fractions from the step's start; (0.5, 1) midpoint
    steps_per_pass: int = 1  # time steps per pass through memory; 3 marches rows (2D GPU)

    def __post_init__(self) -> None:
        voxels, periodic = self.grid.voxels, self.grid.periodic
        self.Nx = tuple(n if p else n + 2 for n, p in zip(voxels, periodic))
        layout = Simulation(self.Nx, 0, tuple(self.threads), self.precision)
        self.Nx_padded, self.dtype = layout.Nx_padded, layout.dtype
        self.dx = (self.grid.h,) * self.grid.ndim
        # the nodes inside the ghost ring of the padded state: the voxel centres
        self.inside = tuple(
            slice(0, n) if p else slice(1, n - 1) for n, p in zip(self.Nx, periodic)
        )
        self.models, self.fields, self.compensated = [], (), ()
        self.S = ()  # the buffers of the state, the first made when first read
        self._t, self._groups = 0, 1  # the steps taken (their parity), passes a step

    @property
    def state(self) -> cpt.NDArray:
        """The current state, (Nx_padded, nf): the fields in their order, then the compensations; zero when first read, after which no model joins the lattice."""
        if not self.S:
            nf = len(self.fields) + len(self.compensated)
            self.S = (cp.zeros((*self.Nx_padded, nf), self.dtype),)
        return self.S[self._groups * self._t % 2]

    def values(self) -> dict[str, cpt.NDArray]:
        """Views of the current state per field name, (Nx) each: the ghost ring in, the padding out."""
        nodes = tuple(slice(0, n) for n in self.Nx)
        return {f: self.state[(*nodes, k)] for k, f in enumerate(self.fields)}

    def _add(self, model: "Model") -> None:
        """The fields of `model` after the lattice's, its compensations after theirs."""
        if self.S:
            raise ValueError("the lattice's state exists: make its models before reading it")
        fields = (*self.fields, *model.rates.fields)
        if len(set(fields)) != len(fields):
            raise ValueError(f"the lattice holds {self.fields}, a model adds one again")
        self.fields, self.compensated = fields, (*self.compensated, *model.compensated)
        self.models.append(model)


# --------------------------------------- models --------------------------------------
class Model(Member):
    """A model on `lattice` stated by its `rates`, a member of a coupled problem.

    Its fields are outputs at the voxel centres, read in the lattice's current state (`read`).
    `inputs` maps the names its body reads but does not advance to the value read where no
    coupling writes one (None: a coupling must). `outputs` names the values its body assigns
    besides its rates (a medium's diffusivity from its phases): they exist inside a joined
    step only, so they cannot be read. No port has an array of its own. `compensated` and
    `nonnegative` are settings of its fields, as in `Explicit`. A model advances in the member
    `join` makes of its node, never alone.

    Its reverse takes `transposed`, a `Rates` written by hand whose fields name the
    cotangents of the model's fields in their order and whose body assigns `d<cotangent>`,
    the transposed Jacobian of the model's rates in its fields applied to the cotangents,
    and `d<input>` for every input, that of the rates in the input; it reads the
    cotangents with the helpers, the lattice's fields at the step's start by name (`nb`,
    `lap` of them too), the inputs at the node and the constants of both bodies. A model
    with a flux states its transposed flux, assigning from the cotangent `F<cotangent>` of
    each flux the cotangents of what it reads, and its body assigns `ddiv(<cotangent>)`,
    the cotangent of `div(<field>)`, and reads `div(<cotangent>)`, the transposed fluxes
    gathered at the node. `uniform` names the inputs its transposed body takes as one
    value at every node (a coefficient under a Laplacian): a coupling into one is refused
    by the reverse (docs/fdm/members.md).
    """

    graphed = True

    def __init__(
        self,
        lattice: Lattice,
        rates: Rates,
        *,
        inputs: Mapping[str, float | None] = {},
        outputs: tuple[str, ...] = (),
        compensated: tuple[str, ...] = (),
        nonnegative: tuple[str, ...] = (),
        transposed: Rates | None = None,
        uniform: tuple[str, ...] = (),
    ) -> None:
        names = (*rates.fields, *inputs, *outputs)
        if len(set(names)) != len(names) or not all(n.isidentifier() for n in names):
            raise ValueError(f"fields, inputs and outputs need distinct names: {names}")
        taken = [n for n in names if hasattr(Model, n) or n in _ATTRIBUTES]
        if taken:
            raise ValueError(f"names a model uses itself: {taken}")
        if not set(compensated) | set(nonnegative) <= set(rates.fields):
            raise ValueError(f"{compensated}, {nonnegative} are not all of {rates.fields}")
        if transposed is not None:
            _check_transposed(transposed, rates, names, tuple(inputs))
        if not set(uniform) <= set(inputs) or (uniform and transposed is None):
            raise ValueError(f"uniform {uniform} are not inputs of a transposed body")

        # the ports by name, without an array: the joined step reads and writes the state
        self.grid, self.lattice, self.rates = lattice.grid, lattice, rates
        self.transposed, self.uniform = transposed, tuple(uniform)
        self.inputs, self.outputs = dict(inputs), tuple(outputs)
        self.compensated, self.nonnegative = tuple(compensated), tuple(nonnegative)
        for name in self.inputs:
            setattr(self, name, Input(name, Centres(), None))
        for name in (*rates.fields, *self.outputs):
            setattr(self, name, Output(name, Centres(), None))
        lattice._add(self)

    @property
    def joiner(self) -> Callable:
        return join

    def read(self, output: Output) -> cpt.NDArray:
        """The current values of a field, (voxels), a view of the lattice's state."""
        if output.name not in self.rates.fields:
            raise ValueError(f"{output.name} exists inside a joined step only")
        k = self.lattice.fields.index(output.name)
        return self.lattice.state[(*self.lattice.inside, k)]

    def state(self) -> tuple[cpt.NDArray, ...]:
        """None of its own: its fields are its lattice's, which the member `join` makes saves."""
        return ()

    def reverse(self) -> Reverse:
        """None of its own, the member `join` makes reverses the step; ValueError without `transposed`."""
        if self.transposed is None:
            raise ValueError(f"{_named(self)} states no transposed rates")
        return Reverse()


def _named(model: Model) -> str:
    return f"the model of {', '.join(model.rates.fields)}"


def _ports(models: list[Model]) -> dict[int, tuple[Model, str]]:
    """The model and name of every port of `models`, by the port's id."""
    return {id(p): (m, p.name) for m in models for p in m.ports()}


def _check_transposed(
    transposed: Rates, rates: Rates, names: tuple[str, ...], inputs: tuple[str, ...]
) -> None:
    """Raise unless `transposed` names a distinct cotangent for each of the fields of `rates`, assigns its rate and every input's, and transposes a flux by a flux and `ddiv`."""
    cotangents = transposed.fields
    if (
        len(cotangents) != len(rates.fields)
        or len(set(cotangents)) != len(cotangents)
        or set(cotangents) & set(names)
        or not all(n.isidentifier() for n in cotangents)
    ):
        raise ValueError(
            f"transposed names a cotangent for each of {rates.fields}, apart from "
            f"{names}, not {cotangents}"
        )
    if transposed.bound or transposed.links or bool(transposed.flux) != bool(rates.flux):
        raise ValueError("a transposed body takes a flux where the rates have one, no bound")
    if rates.flux and re.search(r"\bdiv2\s*\(", rates.body):
        raise ValueError("a transposed flux transposes div, not div2")
    missing = [
        f"d{n}"
        for n in (*cotangents, *inputs)
        if not re.search(rf"\bd{n}\s*=(?!=)", transposed.body)
    ]
    missing += [
        f"ddiv({c})"
        for f, c in zip(rates.fields, cotangents)
        if re.search(rf"\bF{f}\s*=(?!=)", rates.flux)
        and not re.search(rf"\bddiv\(\s*{c}\s*\)\s*=(?!=)", transposed.body)
    ]
    if missing:
        raise ValueError(f"the transposed body assigns no {missing}")


# ---------------------------------------- join ---------------------------------------
class _Source(NamedTuple):
    """What a coupling reads of `model`: a field, its rate in the step, or a value it assigns."""

    model: Model
    name: str
    rate: bool
    derived: bool


def join(node: Simultaneous | Staggered, couplings: tuple[Coupling, ...]) -> Joined:
    """The models of `node` as one member, which takes over every coupling into them.

    A lattice's models step in one `Explicit`: in a `Simultaneous` node one pass, their
    bodies ordered so that a `Rate` of a field is its rate in the step and an output its
    value, both inlined; in a `Staggered` node a pass each, in order, plain fields only.
    Lattices step in turn, each reading the others' fields at the node: as before the node
    (`Simultaneous`) or the latest (`Staggered`), a `Rate` from the source's step, which
    comes first. ValueError for what this cannot compile.
    """
    together = isinstance(node, Simultaneous)
    models = list(node.items)
    ports = _ports(models)

    # the source of every coupling, a model of the node, and what each model reads first
    into, needs = {}, {id(m): [] for m in models}
    for c in couplings:
        output = c.source.output if isinstance(c.source, Rate) else c.source
        if id(output) not in ports:
            raise ValueError(f"{output.name} is not a port of a model of the node")
        model, name = ports[id(output)]
        source = _Source(model, name, isinstance(c.source, Rate), name in model.outputs)
        if source.rate and (source.derived or c.source.dt != model.lattice.dt):
            raise ValueError(f"a rate is of a field over its lattice's dt: {c.source}")

        # by its target; a rate or an output is read after its model's body
        target = ports[id(c.target)]
        into[target] = (source, c.map)
        if source.rate or source.derived:
            needs[id(target[0])].append(model)

    # a model reads the rate or the output of another after it
    def before(a: Model, b: Model) -> bool:
        return any(s is a for s in needs[id(b)])

    # the lattices in turn and their models in order, every model of a lattice in the node
    lattices = list(dict.fromkeys(m.lattice for m in models))
    for lattice in lattices:
        missing = [m for m in lattice.models if m not in models]
        if missing or len(lattice.S) > 1:
            raise ValueError(f"a lattice steps once, all its models in it: {missing}")
    if together:
        lattices = _ordered(
            lattices, lambda a, b: any(before(x, y) for x in a.models for y in b.models)
        )
        orders = [_ordered(lattice.models, before) for lattice in lattices]
    else:
        orders = [[m for m in models if m.lattice is lattice] for lattice in lattices]
        _check_staggered(orders, before)
    if len(lattices) > 1 and not together and max(map(len, orders)) > 1:
        raise ValueError(f"staggered lattices in turn take a pass each: {orders}")

    # lattices in turn read one another's pairs, made first; one alone as define_simulation
    across = len(lattices) > 1
    pairs = {id(lt): (lt.state, lt.state.copy()) for lt in lattices} if across else {}
    position = {id(lt): k for k, lt in enumerate(lattices)}
    runs = []
    for lattice, order in zip(lattices, orders):
        sim = _explicit(lattice, order, into, together, pairs, position)
        if across:
            runs.append(define_steps(sim, pairs[id(lattice)]))
        else:
            runs.append(define_simulation(sim, lattice.state, inplace=True))
    for lattice, order, run in zip(lattices, orders, runs):
        lattice.S, lattice._groups = run.S, 1 if together else len(order)
    return Joined(_Step(lattices, runs, tuple(couplings)), tuple(couplings))


class _Step(Member):
    """The lattices of a node stepped in turn by their runs: the member `join` returns, applying `couplings`."""

    graphed = True

    def __init__(
        self, lattices: list[Lattice], runs: list[Run], couplings: tuple[Coupling, ...]
    ) -> None:
        self.grid, self._steps = lattices[0].grid, list(zip(lattices, runs))
        self._couplings = couplings
        if len(runs) == 1 and runs[0].block is not None:
            self.block = TemporalBlock(runs[0].block.steps, lambda t: self._leap())

    def advance(self) -> None:
        for lattice, run in self._steps:
            run.step(lattice._t)
            lattice._t += 1

    def _leap(self) -> None:
        ((lattice, run),) = self._steps
        run.block.step(lattice._t)
        lattice._t += run.block.steps

    def state(self) -> tuple[cpt.NDArray, ...]:
        """The buffers of each lattice's state and its clock; the parity is the reverse's `phase`."""
        return tuple(a for lattice, run in self._steps for a in (*lattice.S, run.clock))

    def reverse(self) -> "_StepReverse":
        """The transposed Euler step of a lattice's models, by their `transposed` rates; ValueError for what it does not reverse."""
        return _StepReverse(self)


def _explicit(
    lattice: Lattice,
    order: list[Model],
    into: dict,
    together: bool,
    pairs: dict,
    position: dict,
) -> Explicit:
    """The `Explicit` of `lattice`: its models' bodies in `order`, each in a block with its inputs bound."""
    names = [(m, o) for m in order for o in m.outputs]
    derived = {(id(m), o): f"out{k}_" for k, (m, o) in enumerate(names)}
    body = ["rate_t " + ", ".join(derived.values())] if derived else []
    reads = []

    # each model in a block: its outputs by name, its inputs bound, its body
    for m in order:
        lines = [f"rate_t &{o} = {derived[(id(m), o)]}" for o in m.outputs]
        for name, default in m.inputs.items():
            # its default where no coupling writes it
            if (m, name) not in into and default is None:
                raise ValueError(f"input {name} of {m} has no coupling, no default")
            if (m, name) not in into:
                x = f"{float(default)!r}"
            else:
                # a field, its rate or an output of the lattice, or a read of another
                source, map = into[(m, name)]
                other = source.model.lattice
                if other is lattice and source.derived:
                    x = _mapped(map, derived[(id(source.model), source.name)])
                elif other is lattice:
                    x = _mapped(map, f"d{source.name}" if source.rate else source.name)
                else:
                    first = position[id(other)] < position[id(lattice)]
                    read = _read(source, reads, pairs[id(other)], first, together)
                    x = _mapped(map, read)

            # the field itself is read by name, anything else bound, hiding no namesake
            if x == name:
                continue
            if name in m.rates.constants or name in lattice.fields:
                raise ValueError(f"input {name} of {m} would hide its namesake")
            lines.append(f"const rate_t {name} = {x}")
        body.append("{ " + "; ".join([*lines, m.rates.body]) + "; }")

    # the constants, fluxes and bound of the models, a group each in a staggered node
    constants = _merged(m.rates.constants for m in order)
    flux = " ".join("{ " + m.rates.flux + "; }" for m in order if m.rates.flux)
    bounds = [m.rates.bound for m in order if m.rates.bound]
    if len(bounds) > 1:
        raise ValueError(f"one model of a lattice bounds its step, not {len(bounds)}")
    rates = Rates(lattice.fields, "; ".join(body), constants, flux, "".join(bounds))
    return _on_lattice(
        lattice,
        rates,
        domain=lattice.domain,
        groups=() if together else tuple(m.rates.fields for m in order),
        held=lattice.held,
        compensated=lattice.compensated,
        nonnegative=tuple(f for m in order for f in m.nonnegative),
        stages=lattice.stages,
        steps_per_pass=lattice.steps_per_pass,
        reads=tuple(reads),
    )


def _on_lattice(lattice: Lattice, rates: Rates, **settings) -> Explicit:
    """The `Explicit` of `rates` on `lattice`'s nodes, spacing, step, axes and arithmetic, with its other `settings`."""
    return Explicit(
        lattice.Nx,
        0,
        tuple(lattice.threads),
        lattice.precision,
        dx=lattice.dx,
        dt=lattice.dt,
        rates=rates,
        periodic=lattice.grid.periodic,
        arithmetic=lattice.arithmetic,
        diagonals=lattice.diagonals,
        **settings,
    )


def _merged(constants: Iterable[dict[str, float]]) -> dict[str, float]:
    """The `constants` of several bodies in one dict, in order; ValueError where a name has two values."""
    merged = {}
    for c in constants:
        for k, v in c.items():
            if merged.setdefault(k, v) != v:
                raise ValueError(f"constant {k} is {merged[k]} and {v}")
    return merged


def _read(
    source: _Source,
    reads: list[Read],
    pair: tuple[cpt.NDArray, cpt.NDArray],
    first: bool,
    together: bool,
) -> str:
    """The value of `source` from another lattice's `pair`, its reads appended to `reads`.

    In a step of parity p the pair holds the state before the node in `pair[p]`, and after
    the source's lattice stepped (`first`, before the reader) in `pair[1 - p]`.
    """
    if source.derived:
        raise ValueError(f"{source.name} exists inside its lattice's step only")
    if source.rate and not first:
        raise ValueError(f"the rate of {source.name} is read before its lattice steps")
    k = source.model.lattice.fields.index(source.name)
    before, after = Read(pair, k), Read(pair[::-1], k)
    if source.rate:
        reads += [after, before]
        return f"rate_t((rd_[{len(reads) - 2}] - rd_[{len(reads) - 1}]) / dt)"
    reads.append(after if first and not together else before)
    return f"rd_[{len(reads) - 1}]"


def _mapped(map: Map | None, x: str) -> str:
    """`x` through `map`, a lambda of rate_t inlined, its constants constexpr in it."""
    if map is None:
        return x
    for name in map.constants:
        if not name.isidentifier():
            raise ValueError(f"constant {name} is not a name")
    constants = "".join(
        f"constexpr rate_t {k} = {float(v)!r}; " for k, v in map.constants.items()
    )
    return f"[](const rate_t x) {{ {constants}return {map.expression}; }}({x})"


def _ordered(items: list, before: Callable) -> list:
    """`items` so that `before(a, b)` puts a first, else as given; ValueError for a cycle."""
    order, left = [], list(items)
    while left:
        free = [b for b in left if not any(before(a, b) for a in left if a is not b)]
        if not free:
            raise ValueError(f"a cycle of rates and outputs among {left}")
        order.append(free[0])
        left.remove(free[0])
    return order


def _check_staggered(orders: list[list[Model]], before: Callable) -> None:
    """Raise where staggered models of a lattice read a rate or an output of one another."""
    for order in orders:
        for a in order:
            for b in order:
                if before(a, b):
                    raise ValueError(f"{b} reads a rate or output of {a}: a pass each")


# -------------------------------------- reverse --------------------------------------
_enter = cp.ElementwiseKernel(
    "bool stepped",
    "T bar, T lam",
    "lam = stepped ? bar : T(0); if (stepped) bar = T(0)",
    "lattice_reverse_enter",
)  # a stepped node's cotangent into the reverse state; the others' stay, passed through


class _StepReverse(Reverse):
    """The reverse of a lattice's Euler step u' = u + dt R(u): u_bar + dt J^T u_bar, one `Explicit` of the transposed bodies.

    Its state holds the cotangents of the lattice's fields, then the fields at the step's
    start (still), which the forward step left in its other buffer, then what its earlier
    passes assign (`_transposed`); its clock is the forward's. The cotangents enter at the
    stepped nodes and pass through the others, the values no step writes being constants
    of both buffers; the held nodes inside the ghost ring step too, from a cotangent of 0,
    gaining what their neighbours read of them (a held ghost node is data). ValueError,
    naming the models, for lattices in turn, a staggered node, stages, compensated or
    clipped fields, a bound, an input coupled from an output, a map without its
    derivative, a rate mapped by a derivative not constant, a uniform input coupled.
    """

    def __init__(self, step: _Step) -> None:
        if len(step._steps) > 1:
            names = "; ".join(_named(m) for lt, _ in step._steps for m in lt.models)
            raise ValueError(f"lattices stepped in turn ({names}) have no reverse")
        ((lattice, run),) = step._steps
        names = "; ".join(_named(m) for m in lattice.models)
        if lattice._groups > 1 or len(lattice.stages) > 1:
            raise ValueError(f"{names} step in passes or stages: no reverse")
        for m in lattice.models:
            if m.transposed is None:
                raise ValueError(f"{_named(m)} states no transposed rates")
            if m.compensated or m.nonnegative or m.rates.bound:
                raise ValueError(f"{_named(m)} compensates, clips or bounds: no reverse")

        # the field and map of every coupled input: a field of the lattice or its rate
        ports, sources, rated = _ports(lattice.models), {}, {}
        for c in step._couplings:
            output = c.source.output if isinstance(c.source, Rate) else c.source
            map, (model, name) = c.map, ports[id(output)]
            reader, target = ports[id(c.target)]

            # neither an output nor a uniform input, a map with its derivative
            if name in model.outputs:
                raise ValueError(f"{target} reads an output: no reverse")
            if target in reader.uniform:
                raise ValueError(f"{target} of {_named(reader)} is coupled, uniform in its transposed body")
            if map is not None and map.derivative is None:
                raise ValueError(f"{name} maps by {map.expression}, without its derivative")
            if map is not None:
                values = {"x": model.read(output)}
                _check_derivatives(map.expression, {"x": map.derivative}, values, map.constants)
            if not isinstance(c.source, Rate):
                sources[(reader, target)] = (name, map)
                continue

            # a rate enters its field's cotangent at the node: a slope of no x, an input unread
            if map is not None and re.search(r"\bx\b", map.derivative):
                raise ValueError(f"the rate of {name} maps by {map.expression}: a derivative of no x")
            if re.search(rf"\b{target}\b", re.sub(rf"\bd{target}\b", "", reader.transposed.body)):
                raise ValueError(f"the transposed body of {_named(reader)} reads {target}, a rate")
            rated[(reader, target)] = (name, map)

        # the nodes stepped forward, and backward with the held ones inside the ring
        inner = cp.zeros(lattice.Nx, cp.bool_)
        inner[lattice.inside] = True
        domain = inner if lattice.domain is None else cp.asarray(lattice.domain, cp.bool_)
        held = cp.zeros_like(inner) if lattice.held is None else cp.asarray(lattice.held, cp.bool_)
        sim = _transposed(lattice, sources, rated, domain | held, held & ~inner)
        self._stepped = cp.ascontiguousarray(domain[lattice.inside])

        # the reverse state: the cotangents, the fields at the start, the passes' values
        nf = len(lattice.fields)
        pair = tuple(cp.zeros((*lattice.Nx_padded, sim.nf), lattice.dtype) for _ in range(2))
        for b in pair:  # the nodes no pass steps hold the fields in both buffers
            b[..., nf : 2 * nf] = lattice.state
        self._run, self._lattice, self._clock = define_steps(sim, pair), lattice, run.clock
        self._passes = len(sim.groups)
        self._ports = [getattr(m, f) for m in lattice.models for f in m.rates.fields]
        self._cotangents = [[b[(*lattice.inside, k)] for k in range(nf)] for b in pair]
        self._fields = [b[..., nf : 2 * nf] for b in pair]

    def advance(self, bars: Bars) -> None:
        """The cotangents of the fields at the step's start from theirs after it, in place."""
        lattice = self._lattice
        p = (lattice._t - 1) % 2  # the forward step's parity: its start in S[p]
        g = self._passes  # its passes run from S[g p % 2] to S[(g p + g) % 2]
        start, end = g * p % 2, (g * p + g) % 2
        for port, lam in zip(self._ports, self._cotangents[start]):
            _enter(self._stepped, bars[port], lam)
        cp.copyto(self._fields[start], lattice.S[p])
        cp.copyto(self._run.clock, self._clock)
        self._run.step(p)
        for port, lam in zip(self._ports, self._cotangents[end]):
            bars[port] += lam

    def phase(self) -> int:
        """The steps the lattice took, whose parity picks its current buffer."""
        return self._lattice._t

    def rewind(self, phase: int) -> None:
        self._lattice._t = phase


def _transposed(
    lattice: Lattice,
    sources: dict,
    rated: dict,
    domain: cpt.NDArray,
    held: cpt.NDArray,
) -> Explicit:
    """The `Explicit` of the cotangents of `lattice`'s fields on `domain` and `held` ((Nx) bool), in up to three passes.

    The last pass steps the cotangents: each model's transposed body in a block, its inputs
    bound as forward, each input coupled from a field adding its cotangent to the field's.
    Where an input reads the rate of a field (`rated`), a first pass assigns the cotangent
    of the rate, the field's plus the slope times the input's, which the last reads in the
    field's cotangent's name; with a flux it assigns the cotangent of each flux field's div
    (`ddiv`), and a second pass gathers the transposed fluxes over each node's links, read
    by `div` in the last (docs/fdm/members.md).
    """
    models = lattice.models
    cotangents = [c for m in models for c in m.transposed.fields]
    names = {n for m in models for n in (*m.rates.fields, *m.inputs, *m.outputs)}
    if set(cotangents) & names or len(set(cotangents)) != len(cotangents):
        raise ValueError(f"the cotangents {cotangents} meet the models' names {names}")

    # the fields whose rate an input reads, the flux fields, the cotangents fluxes reach
    bar, index = dict(zip(lattice.fields, cotangents)), {f: k for k, f in enumerate(lattice.fields)}
    feeding = [f for f in lattice.fields if any(f == s for s, _ in rated.values())]
    fluxed = [
        f for m in models for f in m.rates.fields if re.search(rf"\bF{f}\s*=(?!=)", m.rates.flux)
    ]
    reached = [
        c
        for c in cotangents
        if any(re.search(rf"\bd{c}_[ab]\b|\bdgrad\(\s*{c}\s*,", m.transposed.flux) for m in models)
    ]
    slots = [f"ub{k}_" if f in feeding else bar[f] for k, f in enumerate(lattice.fields)]

    # each model in a block: its inputs bound, their cotangents by reference, its body
    body, added, count = [], [], 0
    for m in models:
        lines = []
        for name, default in m.inputs.items():
            # a field through its map, its cotangent adding map' times the input's; a rate the first pass's; else the default
            cotangent, count = f"in{count}_", count + 1
            if (m, name) in sources:
                field, map = sources[(m, name)]
                x = _mapped(map, field)
                slope = "" if map is None else _mapped(Map(map.derivative, **map.constants), field) + " * "
                added.append(f"d{cotangents[lattice.fields.index(field)]} += {slope}{cotangent}")
            elif (m, name) in rated:
                x = name
            else:
                x = f"{float(default)!r}"

            # bound by name as forward, hiding no constant of the transposed body
            if x != name and name in m.transposed.constants:
                raise ValueError(f"input {name} of {_named(m)} would hide its namesake")
            if x != name:
                lines.append(f"const rate_t {name} = {x}")
            lines.append(f"rate_t &d{name} = {cotangent}")
        lines += [f"rate_t ddiv_{bar[f]}_" for f in m.rates.fields if f in fluxed]
        body.append("{ " + "; ".join([*lines, _spelled(m.transposed.body)]) + "; }")

    # the inputs' cotangents declared, the fluxes gathered, the rates' cotangents routed, the fields at the start still
    declared = ["rate_t " + ", ".join(f"in{k}_" for k in range(count))] if count else []
    gathered = [_gather(c, cotangents.index(c), lattice.grid.ndim) for c in reached]
    routed = [f"d{slots[index[f]]} = d{bar[f]}" for f in feeding]
    still = [f"d{f} = 0" for f in lattice.fields]
    first, assigned = _first_pass(models, sources, rated, bar, index, fluxed)
    second, links, more = _second_pass(models, reached, cotangents, bar, index, fluxed, lattice.grid.ndim)

    # the constants of both bodies, one value each
    constants = _merged(c for m in models for c in (m.rates.constants, m.transposed.constants))
    statements = [*declared, *gathered, *body, *added, *routed, *still, *first, *second]
    fields = (*slots, *lattice.fields, *assigned, *more)
    passes = (tuple(assigned), tuple(more), (*slots, *lattice.fields))
    rates = Rates(fields, "; ".join(statements), constants, links=links)
    return _on_lattice(
        lattice,
        rates,
        domain=domain,
        groups=tuple(g for g in passes if g) if assigned else (),
        held=held,
        assigned=(*assigned, *more),
    )


def _spelled(body: str) -> str:
    """`body` with `ddiv(c)`, `div(c)` and `dgrad(c, e)` spelled as the reverse's names `ddiv_c_`, `div_c_`, `dgrad_c_[e]`."""
    body = re.sub(r"\bddiv\(\s*(\w+)\s*\)", r"ddiv_\1_", body)
    body = re.sub(r"\bdiv\(\s*(\w+)\s*\)", r"div_\1_", body)
    return re.sub(r"\bdgrad\(\s*(\w+)\s*,\s*([^()]*?)\s*\)", r"dgrad_\1_[\2]", body)


def _gather(cotangent: str, k: int, ndim: int) -> str:
    """`div_<cotangent>_`: the transposed fluxes at the node, its own share `pt<k>_` and its neighbours' slopes `st<k>_<e>_` read back."""
    terms = [
        f"(open({e}, 0) * nb(st{k}_{e}_, {e}, 0) - open({e}, 1) * nb(st{k}_{e}_, {e}, 1)"
        f" + (open({e}, 0) - open({e}, 1)) * st{k}_{e}_)"
        for e in range(ndim)
    ]
    return f"const rate_t div_{cotangent}_ = pt{k}_ + " + " + ".join(terms)


def _first_pass(
    models: list[Model], sources: dict, rated: dict, bar: dict, index: dict, fluxed: list
) -> tuple[list[str], list[str]]:
    """The statements of the first pass and the fields it assigns: each rate's cotangent and each flux field's `ddiv`, the models' blocks in the reverse of the joined order, a rate's readers first."""
    feeding = [f for f in bar if any(f == s for s, _ in rated.values())]
    if not (feeding or fluxed):
        return [], []
    captures = {key: f"r{j}_" for j, key in enumerate(rated)}
    declared = [*(f"{c} = 0" for c in captures.values()), *(f"cdv{index[f]}_ = 0" for f in fluxed)]
    lines = ["rate_t " + ", ".join(declared)]

    # a model after the models reading its rates; its rates' cotangents before its block
    def read(a: Model, b: Model) -> bool:
        return any(s in a.rates.fields for (m, _), (s, _) in rated.items() if m is b)

    for m in _ordered(models, read)[::-1]:
        for f in (f for f in m.rates.fields if f in feeding):
            terms = [_slope(map) + captures[key] for key, (s, map) in rated.items() if s == f]
            lines.append(f"const rate_t c{index[f]}_ = ub{index[f]}_ + " + " + ".join(terms))

        # the block: the rates' cotangents shadowed, its assignments local but the captures
        block = [f"const rate_t {bar[f]} = c{index[f]}_" for f in m.rates.fields if f in feeding]
        block += [f"rate_t d{c}" for c in m.transposed.fields]

        # its inputs bound as in the last pass, a rate's cotangent captured
        for name, default in m.inputs.items():
            if (m, name) in sources:
                x = _mapped(sources[(m, name)][1], sources[(m, name)][0])
            else:
                x = name if (m, name) in rated else f"{float(default)!r}"
            if x != name:
                block.append(f"const rate_t {name} = {x}")
            capture = captures.get((m, name))
            block.append(f"rate_t &d{name} = {capture}" if capture else f"rate_t d{name}")
        block += [f"rate_t &ddiv_{bar[f]}_ = cdv{index[f]}_" for f in m.rates.fields if f in fluxed]
        lines.append("{ " + "; ".join([*block, _spelled(m.transposed.body)]) + "; }")

    # the rates' cotangents and the divs' assigned
    lines += [f"d{bar[f]} = c{index[f]}_" for f in feeding]
    lines += [f"ddv{index[f]}_ = cdv{index[f]}_" for f in fluxed]
    return lines, [*(bar[f] for f in feeding), *(f"dv{index[f]}_" for f in fluxed)]


def _slope(map: Map | None) -> str:
    """The derivative of `map`, constant in x, as a factor of source."""
    return "" if map is None else _mapped(Map(map.derivative, **map.constants), "rate_t(0)") + " * "


def _second_pass(
    models: list[Model],
    reached: list[str],
    cotangents: list[str],
    bar: dict,
    index: dict,
    fluxed: list,
    ndim: int,
) -> tuple[list[str], str, list[str]]:
    """The statements of the second pass, its links body and the fields it assigns: per cotangent a transposed flux reaches, the node's share `pt` and its slopes' `st` per axis, gathered over its links."""
    if not fluxed:
        return [], "", []
    lines, more = ["const rate_t ih_[] = INV_H"], []
    for c in reached:
        k = cotangents.index(c)
        lines.append(f"dpt{k}_ = links(pt{k}_)")
        lines += [
            f"dst{k}_{e}_ = links(st{k}_{e}_) * ih_[{e}] * (open({e}, 0) && open({e}, 1) ? rate_t(0.5) : rate_t(1))"
            for e in range(ndim)
        ]
        more += [f"pt{k}_", *(f"st{k}_{e}_" for e in range(ndim))]

    # a link's flux cotangents from its ends' ddiv, the transposed fluxes, each end's share
    inverse = ", ".join(f"INV_H2_{d}" for d in range(ndim))
    links = [f"const rate_t ih2_[] = {{{inverse}}}, ih_[] = INV_H"]
    links += [
        f"const rate_t F{bar[f]} = (dv{index[f]}__a - dv{index[f]}__b) * ih2_[axis]" for f in fluxed
    ]
    links += [f"rate_t d{c}_a = 0, d{c}_b = 0, dgrad_{c}_[NDIM] = {{}}" for c in reached]
    links += ["{ " + _spelled(m.transposed.flux) + "; }" for m in models if m.transposed.flux]
    for c in reached:
        k, along = cotangents.index(c), f"dgrad_{c}_[axis] * ih_[axis]"
        links.append(f"Lpt{k}_ = end ? d{c}_b + {along} : d{c}_a - {along}")
        links += [f"Lst{k}_{e}_ = axis == {e} ? rate_t(0) : dgrad_{c}_[{e}] / 2" for e in range(ndim)]
    return lines, "; ".join(links), more



# ------------------------------------ peridynamics -----------------------------------
# velocity Verlet, products rounded before their sums (no FMA) as in the array form
_kick_drift = cp.ElementwiseKernel(
    "float64 F, raw float64 load, bool loaded, float64 c, float64 dt, bool held, "
    "raw float64 velocity",
    "float64 v, float64 u",
    "v = __dadd_rn(v, __dmul_rn(c, loaded ? __dadd_rn(F, load[i]) : F));"
    "if (held) v = velocity[i];"
    "u = __dadd_rn(u, __dmul_rn(dt, v))",
    "peridynamics_kick_drift",
)  # half kick, the held velocities, drift
_kick = cp.ElementwiseKernel(
    "float64 F, raw float64 load, bool loaded, float64 c",
    "float64 v",
    "v = __dadd_rn(v, __dmul_rn(c, loaded ? __dadd_rn(F, load[i]) : F))",
    "peridynamics_kick",
)
_damage = cp.ElementwiseKernel(
    "uint32 bits, int32 initial",
    "float64 damage",
    "damage = 1.0 - (double)__popc(bits) / (double)initial",
    "peridynamics_damage",
)  # 1 - intact / initial bonds, as 1 - bond_counts(bits) / initial in CuPy


class Peridynamics(Member):
    """Bond-based peridynamics (`define_force`) on the voxel centres of `grid`, stepped by velocity Verlet.

    Outputs, (2, *voxels) float64 but `damage`: `u` (the displacements it is given, kept),
    `v` (the velocities, zero at the start), `force` (the bond force density at `u`), `damage`
    (1 - the intact bonds of a particle over its bonds at the start, (voxels), by a kernel).
    Inputs: `load` (a body force density, applied once a coupling writes it), `velocity` (the
    velocity of the components `held` marks, set after the first half kick). The bonds
    `intact` break in place; the force at the start is evaluated here.
    """

    graphed = True

    def __init__(
        self,
        grid: Grid,
        u: cpt.NDArray,
        intact: cpt.NDArray[cp.uint32],
        offsets: list[tuple[int, int]],
        *,
        k: float,
        s0: float,
        density: float,
        dt: float,
        held: cpt.NDArray[cp.bool_],
    ) -> None:
        """The particles of `grid`'s voxels from `u` and the bits `intact` of `offsets` (`define_force`, its `dx` the voxel edge), steps of `dt`, `held` (2, *voxels) of the components whose velocity is the input's."""
        voxels = grid.voxels
        if grid.ndim != 2 or any(grid.periodic):
            raise ValueError(f"peridynamics needs a 2D grid, no axis periodic: {grid}")
        if intact.shape != voxels:
            raise ValueError(f"intact has shape {intact.shape}, the grid {voxels}")
        if held.shape != (2, *voxels) or held.dtype != cp.bool_:
            raise ValueError(f"held must be bool of shape (2, *{voxels}): {held.shape}")
        for name, value in (("density", density), ("dt", dt)):
            if not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be finite and > 0, got {value}")

        # the ports, the bonds at the start, then the force of u
        self.grid, self._intact = grid, intact
        F = cp.zeros_like(u)
        self._force = define_force(u, F, intact, offsets, grid.h, k, s0)
        self.u, self.force = Output("u", Centres(), u), Output("force", Centres(), F)
        self.v = Output("v", Centres(), cp.zeros_like(u))
        self.damage = Output("damage", Centres(), cp.empty(voxels))
        self.load = Input("load", Centres(), cp.zeros_like(u))
        self.velocity = Input("velocity", Centres(), cp.zeros_like(u))
        self._initial = cp.maximum(bond_counts(intact), 1)
        self._held, self._loaded = cp.ascontiguousarray(held), False
        self._c, self._dt = dt / (2 * density), dt
        self._force()

    def enter(self, port: Input) -> None:
        """A load applied from now on."""
        self._loaded |= port is self.load

    def advance(self) -> None:
        """Half kick, the held velocities, drift, the force of the new `u`, half kick."""
        F, load, v, u = self.force.array, self.load.array, self.v.array, self.u.array
        loaded, c, velocity = self._loaded, self._c, self.velocity.array
        _kick_drift(F, load, loaded, c, self._dt, self._held, velocity, v, u)
        self._force()
        _kick(F, load, loaded, c, v)

    def read(self, output: Output) -> cpt.NDArray:
        """The damage by its kernel, the other outputs as they are."""
        if output is self.damage:
            _damage(self._intact, self._initial, self.damage.array)
        return output.array


# ---------------------------------------- waves --------------------------------------
class Wave(Member):
    """A pressure wave of `sim` (`ScalarWave`, `AcousticWave`, `ElectricWave`, `MagneticWave`) on the design `indicator`, stepped as `simulate` steps it plainly.

    The nodes 1 .. Nx - 2 of every axis are the corners of the voxels of `grid`, Grid(Nx - 3,
    dx): the input `source` there (the signal a point source carries, added at every node by
    the excitation kernel) and the output `u`, the current field, read from the leapfrog
    buffer stepped last. A step: the step kernel, the excitation, the ghost refill.
    `sim.N` is not read; the blocked and folded steps of `simulate` are not taken. Its
    reverse gives the gradient in `source` and in the two fields a run began from (`u` and
    `reverse().previous`), not in the design, which is no input.
    """

    graphed = True

    def __init__(self, sim: PressureWave, indicator: cpt.NDArray) -> None:
        if not isinstance(sim, PressureWave):
            raise ValueError(f"a wave steps a PressureWave, not {type(sim).__name__}")
        if len(set(sim.dx)) != 1:
            raise ValueError(f"a grid has one spacing, not dx = {sim.dx}")
        if sim.masked or sim.devices is not None:
            raise ValueError("a wave sources every node on one GPU: no mask or devices")
        if indicator.shape != sim.Nx_padded or indicator.dtype != sim.dtype:
            raise ValueError(
                f"indicator must be {sim.precision} of shape {sim.Nx_padded}, "
                f"not {indicator.dtype} of {indicator.shape}"
            )

        # the step, the excitation at every interior node and the refill
        self.grid, self.sim = Grid(tuple(n - 3 for n in sim.Nx), sim.dx[0]), sim
        self._mat = mat = sim.build_materials(indicator)
        self._kernels = kernels = compile_kernels(sim)
        fd_step = sim.define_step(kernels, mat)
        axes = [cp.arange(1, n - 1, dtype=cp.int32) for n in sim.Nx]
        nodes = cp.stack([a.ravel() for a in cp.meshgrid(*axes, indexing="ij")])
        self._step = define_driven_step(sim, fd_step, nodes, kernels, mat)
        self._nodes, self._reversed = nodes, None  # the reverse made once

        # the ports; the field of step t over that of step t - 2, in slot t % 2
        points = Corners(1).points(self.grid)
        self.source = Input("source", Corners(1), cp.zeros(points, sim.dtype))
        self.u = Output("u", Corners(1), None)
        U = cp.zeros((2, *sim.field_shape), sim.dtype)
        self._slots, self._parity = (U[0], U[1]), 0
        self._fields = tuple(f[interior(sim.Nx)] for f in self._slots)

    def advance(self) -> None:
        """A step: the field, the source added, the ghosts refilled."""
        p, slots = self._parity, self._slots
        self._step(slots[p], slots[1 - p], slots[p], self.source.array, 0)
        self._parity = 1 - p

    def read(self, output: Output) -> cpt.NDArray:
        """The current field at the corners, a view of the slot stepped last."""
        return self._fields[1 - self._parity]

    def state(self) -> tuple[cpt.NDArray, ...]:
        """Both slots, ghost ring in, and a pml's memory; the parity is the reverse's `phase`."""
        return (*self._slots, *self._step.memory)

    def reverse(self) -> "_WaveReverse":
        """The step transposed by the solver's own adjoint step, made once; ValueError for what it does not reverse."""
        if self._reversed is None:
            self._reversed = _WaveReverse(self)
        return self._reversed


# the cotangent after the step into lambda, the source's and the older field's from it
_wave_enter = cp.ElementwiseKernel(
    "T scale, T weight, T coefficient",
    "T bar, T previous, T lam, T source",
    "const T b = bar; lam = scale * b; source += weight * b; bar = previous; "
    "previous = coefficient * b",
    "wave_reverse_enter",
)
_wave_leave = cp.ElementwiseKernel(
    "T lam, T scale", "T bar", "bar += lam / scale", "wave_reverse_leave"
)  # lambda at the step's start back into the field's cotangent


class _WaveReverse(Reverse):
    """The reverse of a wave's step by `define_adjoint_step`, the exact transpose of the step's operator that `sensitivity` steps back.

    That step marches lambda = C mu, mu the field's cotangent and C per node the excitation
    weight over the adjoint weight (dt^2 / inertia / (1 + beta) over the cell weight and
    the source factor). A reverse takes the cotangent after the step out of `bars[u]` into
    lambda and steps it with the later level 0; `bars[u]` becomes the result over C plus
    `previous`, the older field's cotangent after the step (the field at the step's start),
    `previous` the step's coefficient of the older field times the cotangent after the
    step, and the source's cotangent gains the excitation weight times it. After a run,
    `bars[u]` and `previous` hold the gradient in the current and the older field the run
    began from, inside the ghost ring (the ghosts follow by the refill). A pml's memory
    steps back in the adjoint step's own, held between steps, so the cotangent of the
    forward's memory is not given. ValueError for a face neither Neumann nor Dirichlet and
    excitation weights not finite and > 0.
    """

    def __init__(self, wave: Wave) -> None:
        sim, mat = wave.sim, wave._mat
        faces = {c for pair in sim.boundary for c in pair} - {Neumann, Dirichlet}
        if faces:
            raise ValueError(
                f"no reverse of a wave with faces {faces}: the transposed step folds "
                f"Neumann and Dirichlet ghosts only"
            )
        sens_kernels = compile_kernels(sim, path=sim.sensitivity_path)
        self._step = sim.define_adjoint_step(wave._kernels, sens_kernels, mat)
        self._memory = getattr(self._step, "memory", ())  # a pml's, held between steps

        # per interior node the excitation weight and C, positive where the step is stable
        points = wave.source.array.shape
        flat = flatten_indices(sim, wave._nodes)
        weight = sim.excitation_weights(mat, flat).reshape(points)
        self._scale = weight / sim.adjoint_weights(wave._nodes).reshape(points)
        self._weight = cp.ascontiguousarray(weight)
        if not bool(cp.all(cp.isfinite(self._scale) & (self._scale > 0))):
            raise ValueError("the excitation weights must be finite and > 0")

        # the step's coefficient of the older field, -(1 - beta) / (1 + beta) as the kernels'
        self._coefficient = cp.full(points, -1.0, sim.dtype)
        if sim.damping is not None:
            minv = 1 / mat.stiff if sim.derive_inertia else mat.minv
            beta = (0.5 * minv * mat.damping * sim.dt)[interior(sim.Nx)]
            self._coefficient = (-(1 - beta) / (1 + beta)).astype(sim.dtype)

        # lambda after the step, at its start and the level after (0), ghosts 0
        self._lam = cp.zeros((3, *sim.field_shape), sim.dtype)
        self._inside = [lam[interior(sim.Nx)] for lam in self._lam]
        self.previous = cp.zeros(points, sim.dtype)
        self._wave = weakref.ref(wave)  # the wave owns its reverse: no cycle
        self._u, self._source = wave.u, wave.source

    def advance(self, bars: Bars) -> None:
        """The field's cotangent at the step's start into `bars[u]` from that after it, the older field's into `previous`, the source's added."""
        after, start = self._inside[0], self._inside[1]
        _wave_enter(
            self._scale,
            self._weight,
            self._coefficient,
            bars[self._u],
            self.previous,
            after,
            bars[self._source],
        )
        self._step(self._lam[2], self._lam[0], self._lam[1])
        _wave_leave(start, self._scale, bars[self._u])

    def phase(self) -> int:
        """The wave's parity, whose slot holds the current field."""
        return self._wave()._parity

    def rewind(self, phase: int) -> None:
        self._wave()._parity = phase

    def zero(self) -> None:
        self.previous.fill(0)
        for memory in self._memory:
            memory.fill(0)
