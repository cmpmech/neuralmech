"""Coupled problems on `Grid`s: members advance their fields, couplings carry outputs into inputs.

A `Member` holds its `Output`s and `Input`s as attributes and advances from its inputs (a
`Pointwise` member steps a field by an expression). A
`Coupling` writes an output, or its `Rate`, through a `Map` into an input in one kernel, right
before the receiving member advances; between two grids through a `Placement` (`Sampled`,
`Spread`). Schedules are values that nest; `Coupled` compiles one,
joining the members a package can join (`Member.joiner`), and runs it by `step()`, `sweep()`
or `evolve()`, which replays chunks of steps as CUDA graphs, as a `Subcycle` replays its item.
A member's `Reverse` and a map's `derivative` are what `core.adjoint` reverses the steps by.
"""

import functools
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .backend import cp, cpt
from .graphs import TemporalBlock, define_march
from .grid import Centres, Corners, Grid
from .lattice import raw_module

if TYPE_CHECKING:
    from .adjoint import Bars
    from .placement import Placement

KERNEL_PATH = Path(__file__).parent / "kernels" / "coupling.cu"
BILINEAR_PATH = Path(__file__).parent / "kernels" / "bilinear.cuh"
CHECK_PATH = Path(__file__).parent / "kernels" / "derivatives.cuh"
THREADS = 256
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_CTYPES = {"float32": "float", "float64": "double"}


# --------------------------------------- members -------------------------------------
class Output(NamedTuple):
    """A quantity a member provides at `location`; `Member.read` returns its current values."""

    name: str
    location: Corners | Centres
    array: cpt.NDArray  # (*points), or (k, *points) of k values a point: the buffer

    def _parts(self) -> tuple["Output", bool, float]:
        """(the output, whether a rate, dt) of a coupling's source."""
        return self, False, 1.0


class Input(NamedTuple):
    """A quantity a member takes at `location`: a coupling writes `array`, `Member.enter` applies it."""

    name: str
    location: Corners | Centres
    array: cpt.NDArray  # (*points), or (k, *points) of k values a point: the buffer


class Member:
    """One physical model of a coupled problem on `grid`, its `Output`s and `Input`s as attributes.

    A subclass sets `grid`, its ports (`ports`, overridden where an attribute is another
    member's port) and `advance`, which solves or steps from the inputs; one without `advance`
    steps only in the member its `joiner` makes of a node. An evolution member keeps its state
    at a step's start in `start`; one that derives an output fills its buffer in `read`
    (returning an array of the output's shape and dtype); one that applies an input beyond
    reading it at its advance (an update, a history) does so in `enter`. Members a package
    compiles into one share one `joiner` object, a function (`Simultaneous` or `Staggered`
    node, the couplings into its members) -> `Joined`. A `graphed` member's hooks only launch
    kernels, its buffers rotating with a period that divides `CHUNK`, so `Coupled.evolve` and
    a `Subcycle` may replay them; its `block`, several steps a launch, is taken where it
    advances the whole schedule or cycle. A member an `Adjoint` reverses names its `state` and
    gives its `reverse`.
    """

    grid: Grid
    joiner: Callable | None = None
    graphed: bool = False
    block: TemporalBlock | None = None

    def advance(self) -> None:
        """Solve or step from the inputs."""
        raise NotImplementedError(f"{type(self).__name__} does not advance")

    def ports(self) -> tuple[Output | Input, ...]:
        """Its `Output`s and `Input`s: every attribute that is one, in the order they were set."""
        return tuple(p for p in vars(self).values() if isinstance(p, (Output, Input)))

    def start(self) -> None:
        """A time step begins."""

    def read(self, output: Output) -> cpt.NDArray:
        """The current values of `output`."""
        return output.array

    def enter(self, port: Input) -> None:
        """Apply `port` after a coupling wrote it, before the member advances."""

    def state(self) -> tuple[cpt.NDArray, ...]:
        """The buffers a checkpoint saves and restores: all an advance changes that a later step reads (a warm start too, so a step recomputes bit for bit)."""
        raise NotImplementedError(f"{type(self).__name__} names no state")

    def reverse(self) -> "Reverse":
        """The reverse of the member's `advance` and `start`, made once when an `Adjoint` compiles."""
        raise NotImplementedError(f"{type(self).__name__} has no reverse")

    def _compile(self, coupled: "Coupled") -> "_Runner":
        if type(self).advance is Member.advance:
            raise ValueError(
                f"{type(self).__name__} advances joined only: schedule it in a node "
                f"with the members its joiner joins it with"
            )
        coupled._schedule(self)
        return _Advance(self, coupled._carry(coupled._into(self)))


class Reverse:
    """A member's reverse (`Member.reverse`), its own buffers allocated when it is made.

    `advance(bars)` reverses one advance, reading the member's buffers as that advance left
    them: from the cotangents of its outputs after it (`bars[output]`, which it consumes,
    setting them to 0) it adds those of what the advance read, its inputs (`bars[input]`) and
    its state, the state's at the step's start (kept by the reverse, given back by `start`)
    for a member that steps from it, else its outputs' in place. `start(bars)` reverses
    `Member.start`. A member whose buffers rotate with its steps (an fdm lattice's pair)
    gives their `phase`, which a checkpoint saves and `rewind` sets back. A reverse that
    holds a cotangent between steps (of a state no port carries) sets it to 0 in `zero`.
    """

    def advance(self, bars: "Bars") -> None:
        """The reverse of one `Member.advance`."""
        raise NotImplementedError(f"{type(self).__name__} does not advance")

    def start(self, bars: "Bars") -> None:
        """The reverse of `Member.start`."""

    def phase(self) -> int:
        """The steps the member's rotating buffers have turned by, saved with a checkpoint of its state (0 where none rotate)."""
        return 0

    def rewind(self, phase: int) -> None:
        """Set the phase back to `phase`, the member's state restored from a checkpoint saved at it."""

    def zero(self) -> None:
        """The cotangents it holds between steps 0, as the reverse of a run begins."""


class Joined(NamedTuple):
    """A package's member advancing all of a node's members, and the couplings into them it applies itself."""

    member: Member
    couplings: tuple["Coupling", ...]


class Pointwise(Member):
    """A field stepped point by point: `field` = `step`, CUDA in the field at the step's start and the named inputs.

    The field and its inputs are attributes by name, at `location` of `grid`, in the precision
    of `values` (kept, not copied, where contiguous: the field's buffer is the caller's array);
    the constants are compiled in by name. `start` keeps the field, so a pass of a
    fixed point repeats the step from the same start. Compiled without fast math and with
    `--fmad=false`, so the step rounds as the composed CuPy expression of it. Its reverse
    takes `derivatives`, CUDA of the step's derivative in each of the field and the inputs
    by name, checked against the step's differences when an `Adjoint` compiles.
    """

    def __init__(
        self,
        grid: Grid,
        location: Corners | Centres,
        field: str,
        values: cpt.NDArray,
        step: str,
        *,
        inputs: Sequence[str] = (),
        derivatives: Mapping[str, str] | None = None,
        **constants: float,
    ) -> None:
        names = (field, *inputs, *constants)
        if len(set(names)) != len(names) or not all(_NAME.match(n) for n in names):
            raise ValueError(
                f"the field, inputs and constants need distinct names: {names}"
            )
        if values.dtype not in (cp.float32, cp.float64):
            raise ValueError(f"values must be float32 or float64, got {values.dtype}")
        if not all(math.isfinite(v) for v in constants.values()):
            raise ValueError(f"the constants must be finite: {constants}")
        variables = (field, *inputs)
        if derivatives is not None and (
            sorted(derivatives) != sorted(variables)
            or not all(isinstance(d, str) and d.strip() for d in derivatives.values())
        ):
            raise ValueError(
                f"derivatives must state the step's derivative in each of {variables}, "
                f"got {derivatives}"
            )
        self.derivatives = None if derivatives is None else dict(derivatives)
        self._step, self._constants = step, dict(constants)

        # the ports by name, the field at the step's start
        self.grid, self._field = grid, field
        setattr(self, field, Output(field, location, cp.ascontiguousarray(values)))
        self._inputs = [Input(name, location, cp.zeros_like(values)) for name in inputs]
        for port in self._inputs:
            setattr(self, port.name, port)
        self._start = getattr(self, field).array.copy()

        # the step as one kernel of the field's precision
        dtype = np.dtype(values.dtype).name
        lines = [
            f"const {_CTYPES[dtype]} {k} = {float(v)!r};" for k, v in constants.items()
        ]
        params = ", ".join(f"{dtype} {n}" for n in (field, *inputs))
        self._kernel = cp.ElementwiseKernel(
            params,
            f"{dtype} next_",
            "\n".join(lines) + f"\nnext_ = {step};",
            "pointwise_step",
            options=("--fmad=false",),
        )

    def start(self) -> None:
        """The field at the step's start."""
        cp.copyto(self._start, getattr(self, self._field).array)

    def advance(self) -> None:
        """The field from its start and the inputs."""
        arrays = [port.array for port in self._inputs]
        self._kernel(self._start, *arrays, getattr(self, self._field).array)

    def state(self) -> tuple[cpt.NDArray, ...]:
        """The field."""
        return (getattr(self, self._field).array,)

    def reverse(self) -> Reverse:
        """The step's derivatives transposed, checked against its differences; ValueError without `derivatives`."""
        if self.derivatives is None:
            raise ValueError(f"Pointwise {self._field} states no derivatives")
        return _PointwiseReverse(self)


class _PointwiseReverse(Reverse):
    """The reverse of a `Pointwise` step: each derivative times the field's cotangent, added to its variable's."""

    def __init__(self, member: Pointwise) -> None:
        field, inputs = member._field, member._inputs
        names = (field, *(port.name for port in inputs))
        values = (member._start, *(port.array for port in inputs))
        _check_derivatives(
            member._step,
            member.derivatives,
            dict(zip(names, values)),
            member._constants,
        )
        self.member, self.ports = member, (getattr(member, field), *inputs)
        self._start = cp.zeros_like(member._start)  # the cotangent of the start

        # one kernel: the variables in, the field's cotangent consumed, theirs added
        dtype = np.dtype(member._start.dtype).name
        lines = [
            f"const {_CTYPES[dtype]} {k} = {float(v)!r};"
            for k, v in member._constants.items()
        ]
        lines.append(f"const {_CTYPES[dtype]} bar_ = field_bar_;")
        lines += [
            f"bar_{k}_ += ({member.derivatives[n]}) * bar_;"
            for k, n in enumerate(names)
        ]
        params = ", ".join(f"{dtype} {n}" for n in names)
        bars = ", ".join(f"{dtype} bar_{k}_" for k in range(len(names)))
        self._kernel = cp.ElementwiseKernel(
            params,
            f"{dtype} field_bar_, {bars}",
            "\n".join(lines) + "\nfield_bar_ = 0;",
            "pointwise_reverse",
        )

    def advance(self, bars: "Bars") -> None:
        """The cotangents of the start and the inputs, from the field's."""
        member, field = self.member, self.ports[0]
        arrays = [port.array for port in member._inputs]
        inputs = [bars[port] for port in self.ports[1:]]
        self._kernel(member._start, *arrays, bars[field], self._start, *inputs)

    def start(self, bars: "Bars") -> None:
        """The start's cotangent into the field's."""
        bars[self.ports[0]] += self._start
        self._start.fill(0)


# -------------------------------------- couplings ------------------------------------
class Map:
    """A pointwise map: `expression` in CUDA of the value `x` and the named `constants`, in the source's precision.

    Its reverse takes `derivative`, CUDA of the map's derivative in `x` (stated by hand),
    checked against the map's differences when an `Adjoint` compiles.
    """

    def __init__(
        self, expression: str, *, derivative: str | None = None, **constants: float
    ) -> None:
        for name, value in constants.items():
            if name == "x" or not math.isfinite(value):
                raise ValueError(f"constant {name} = {value} must be finite, not x")
        if not expression.strip():
            raise ValueError("a map needs an expression in x")
        if derivative is not None and not derivative.strip():
            raise ValueError("a map's derivative needs an expression in x")
        self.expression, self.constants = expression, dict(constants)
        self.derivative = derivative

    def _key(self) -> tuple[str, tuple[tuple[str, float], ...]]:
        return (self.expression, tuple(sorted(self.constants.items())))


class Rate(NamedTuple):
    """(x - x at the step's start) / `dt` of `output`, a source of a coupling."""

    output: Output
    dt: float

    def _parts(self) -> tuple[Output, bool, float]:
        """(the output, whether a rate, dt) of a coupling's source."""
        return self.output, True, self.dt


class Sampled(NamedTuple):
    """`source`, an output or its `Rate` at the corners of `placement`'s body, interpolated at the centres the placement covers (zero elsewhere): a source of a coupling between grids."""

    source: Output | Rate
    placement: "Placement"

    def _parts(self) -> tuple[Output, bool, float]:
        """(the output, whether a rate, dt) of a coupling's source."""
        return self.source._parts()


class Spread(NamedTuple):
    """`source`, an output or its `Rate` at the centres of `placement`'s grid, summed onto the corners of the body voxels covering them by their weights (the transpose of `Sampled`)."""

    source: Output | Rate
    placement: "Placement"

    def _parts(self) -> tuple[Output, bool, float]:
        """(the output, whether a rate, dt) of a coupling's source."""
        return self.source._parts()


class Coupling(NamedTuple):
    """`source`, an output, its `Rate`, or either `Sampled` or `Spread` across grids, carried to the location of `target`, through `map`, into `target`."""

    source: Output | Rate | Sampled | Spread
    target: Input
    map: Map | None = None


# -------------------------------------- schedules ------------------------------------
class Simultaneous:
    """Members advanced from the same state: the couplings into all of them run before any advances."""

    def __init__(self, *items: Member) -> None:
        if not (items and all(isinstance(m, Member) for m in items)):
            raise ValueError(f"Simultaneous takes one or more members, got {items}")
        self.items = items

    def _compile(self, coupled: "Coupled") -> "_Runner":
        joined = coupled._join(self)
        if joined is not None:
            return joined
        into = [c for m in self.items for c in coupled._into(m)]
        coupled._refuse_rates(self.items, into)
        return _Together([m._compile(coupled) for m in self.items])


class Staggered:
    """Members or schedules in order, each from the latest values."""

    def __init__(self, *items: "Member | Schedule") -> None:
        if not items:
            raise ValueError("Staggered takes one or more items")
        self.items = items

    def _compile(self, coupled: "Coupled") -> "_Runner":
        joined = coupled._join(self)
        if joined is not None:
            return joined
        # without a fixed point around, an item reads no rate of itself or a later item
        if not coupled._iterating:
            for k, item in enumerate(self.items):
                later = [m for i in self.items[k + 1 :] for m in _members(i)]
                later += [item] if isinstance(item, Member) else []
                into = [c for m in _members(item) for c in coupled._into(m)]
                coupled._refuse_rates(later, into)
        return _InOrder([item._compile(coupled) for item in self.items])


class _Work(NamedTuple):
    """The buffers of a fixed point's criterion."""

    values: cpt.NDArray  # the output's shape and dtype
    red: cpt.NDArray  # (2,) the maxima


class MaxChange(NamedTuple):
    """Converged once max |x - x before the pass| <= `tolerance`, x the values of `output`."""

    output: Output
    tolerance: float

    def _converged(self, new: cpt.NDArray, old: cpt.NDArray, work: _Work) -> bool:
        _max_change(new, old, work)
        return float(work.red[0]) <= self.tolerance

    def _relative(self, values: cpt.NDArray, work: _Work) -> float:
        """The tolerance over max |`values`| (inf for none): that of an adjoint's passes."""
        size = _max_abs(values, work)
        return math.inf if size == 0 else self.tolerance / size


class RelativeChange(NamedTuple):
    """Converged once max |x - x before the pass| <= `tolerance` max |x|, x the values of `output`."""

    output: Output
    tolerance: float

    def _converged(self, new: cpt.NDArray, old: cpt.NDArray, work: _Work) -> bool:
        _max_change(new, old, work)
        cp.amax(cp.abs(new, out=work.values), out=work.red[1, ...])
        change, size = cp.asnumpy(work.red)
        return float(change) <= self.tolerance * float(size)

    def _relative(self, values: cpt.NDArray, work: _Work) -> float:
        """The tolerance, relative already: that of an adjoint's passes."""
        return self.tolerance


class FixedPoint:
    """`item` repeated until `until` holds, at least `min_iterations` times; RuntimeError after `max_iterations`.

    Each pass runs the item again within the step, so every `graphed` member in it, and every
    member joined of them, must step from a `start` it keeps: one that keeps none (an fdm,
    lbm or fvm lattice) would step on each pass, and is refused when `Coupled` compiles. The
    criterion's output needs a buffer of its own (not a view read from a state).
    """

    def __init__(
        self,
        item: "Member | Schedule",
        until: MaxChange | RelativeChange,
        *,
        max_iterations: int,
        min_iterations: int = 1,
    ) -> None:
        if not (1 <= min_iterations <= max_iterations):
            raise ValueError(
                f"need 1 <= min_iterations <= max_iterations, got "
                f"{min_iterations}, {max_iterations}"
            )
        if not until.tolerance >= 0:
            raise ValueError(f"the tolerance must be >= 0, got {until.tolerance}")
        if until.output.array is None:
            raise ValueError(
                f"the criterion's output {until.output.name} has no buffer: its member "
                f"reads it as a view of its state"
            )
        self.item, self.until = item, until
        self.max_iterations, self.min_iterations = max_iterations, min_iterations

    def _compile(self, coupled: "Coupled") -> "_Runner":
        coupled._fixed.append(self)
        coupled._iterating += 1
        marks = len(coupled._order), len(coupled._joined)
        item = self.item._compile(coupled)
        coupled._iterating -= 1

        # each pass within the step: no graphed member stepping on from its last pass
        inside = (*coupled._order[marks[0] :], *coupled._joined[marks[1] :])
        onward = {type(m).__name__ for m in inside if m.graphed and not _starts(m)}
        if onward:
            raise ValueError(
                f"a fixed point repeats its item, but {sorted(onward)} keep no start: "
                f"each pass would step them on"
            )
        return _Repeat(self, item, coupled)


class Subcycle:
    """`item` run `steps` times a pass, replayed as CUDA graphs where a graph holds it.

    Each run steps from the state the last left: the item's members with a `start` start
    before every run (a `Rate` stays the change since the step began). A graph holds the
    item where it launches kernels only and its members' buffers rotate
    with its runs: its members and the members joined of them are `graphed`, it holds no
    `FixedPoint`, no node outside it advances its members, and its couplings read them only.
    """

    def __init__(self, item: "Member | Schedule", steps: int) -> None:
        if not (isinstance(steps, int) and steps >= 1):
            raise ValueError(f"steps must be an integer >= 1, got {steps}")
        self.item, self.steps = item, steps

    def _compile(self, coupled: "Coupled") -> "_Runner":
        # what compiling the item adds: the contents of its graph
        added = (coupled._order, coupled._joined, coupled._carries, coupled._fixed)
        marks = [len(a) for a in added]
        item = self.item._compile(coupled)
        cycle = _Cycle(item, self.steps, *(a[k:] for a, k in zip(added, marks)))
        coupled._cycles.append(cycle)
        return cycle


Schedule = Simultaneous | Staggered | FixedPoint | Subcycle


def _members(item: "Member | Schedule") -> list[Member]:
    """The members `item` advances: itself, or those of its items."""
    if isinstance(item, Member):
        return [item]
    items = item.items if isinstance(item, (Simultaneous, Staggered)) else [item.item]
    return [m for i in items for m in _members(i)]


def _starts(member: Member) -> bool:
    """Whether `member` keeps a `start` (its class overrides `Member.start`)."""
    return type(member).start is not Member.start


# ---------------------------------------- problem ------------------------------------
class Coupled:
    """A coupled problem: `members` on one grid or several, the `couplings` between them and the `schedule` that runs them.

    The schedule is compiled once: a node whose members share a `joiner` becomes the member their
    package joins, every coupling a kernel. `step()` begins a time step (`Member.start`, the
    start of every `Rate`) and runs the schedule; `sweep()` runs one pass of it within the step,
    a top-level `FixedPoint`'s item once, for a driver with its own control; `evolve(stops)`
    takes the steps up to each stop as replayed CUDA graphs.
    """

    def __init__(
        self,
        members: Sequence[Member],
        couplings: Sequence[Coupling],
        schedule: "Member | Schedule",
    ) -> None:
        self._members = tuple(members)
        if not (self._members and all(isinstance(m, Member) for m in self._members)):
            raise ValueError(f"members must be one or more Member, got {members}")
        grids = [getattr(m, "grid", None) for m in self._members]
        if not all(isinstance(g, Grid) for g in grids):
            raise ValueError(f"every member needs a Grid: {grids}")

        # who owns each port; an input written by one coupling at most
        self._owners = {id(port): m for m in self._members for port in m.ports()}
        self._couplings, written = tuple(couplings), set()
        for c in self._couplings:
            if id(c.target) in written:
                raise ValueError(
                    f"input {c.target.name} is the target of two couplings"
                )
            written.add(id(c.target))
            for port in (c.source._parts()[0], c.target):
                self._owner(port)  # ValueError for a port of no member

        # the schedule, with every member in it; the couplings no joiner took over compiled
        self._order, self._joined, self._carries, self._fixed = [], [], [], []
        self._cycles = []  # the subcycles, replayed where a graph holds them
        self._iterating = 0  # fixed points around the node being compiled
        self._program = schedule._compile(self)
        scheduled = Counter(map(id, self._order))
        unscheduled = [m for m in self._members if id(m) not in scheduled]
        if unscheduled:
            raise ValueError(f"members not in the schedule: {unscheduled}")
        for cycle in self._cycles:
            cycle.replay(scheduled)
        self._rates = [c for c in self._carries if c.rate]
        self._steps, self._march = 0, None

    def step(self) -> int:
        """Begin a time step and run the schedule; its passes (a top-level `FixedPoint`'s iterations, else 1)."""
        self._steps += 1
        return self._step()

    def sweep(self) -> None:
        """One pass of the schedule within the current step (a top-level `FixedPoint`'s item once)."""
        self._program.once()

    def evolve(self, stops: Iterable[int]) -> Iterator[int]:
        """Step up to each of the increasing step counts `stops`, yielding each, chunks replayed as CUDA graphs.

        A chunk of `CHUNK` steps is captured once (`core.graphs.define_march`) and replayed, so
        every member must be `graphed` and the schedule hold no `FixedPoint`, whose check reads
        the host; a member with a `block` that advances the whole schedule leaps by it.
        """
        if self._march is None:
            ungraphed = [m for m in (*self._members, *self._joined) if not m.graphed]
            if ungraphed or self._fixed:
                raise ValueError(
                    f"evolve replays launches only: members {ungraphed} are not graphed, "
                    f"{len(self._fixed)} fixed points check on the host"
                )
            block = None if self._rates else _block(self._program)
            self._march = define_march(lambda t: self._step(), block)

        # the steps to each stop, in graphs of CHUNK steps where enough remain
        for stop in stops:
            if not stop >= self._steps:
                raise ValueError(f"stop {stop} is before step {self._steps}")
            self._march(self._steps, stop - self._steps)
            self._steps = stop
            yield stop

    def _step(self) -> int:
        self._begin()
        return self._program.run()

    def _begin(self) -> None:
        """A time step begins: every member's `start`, then the start of every `Rate`."""
        for m in (*self._members, *self._joined):
            m.start()
        for c in self._rates:
            cp.copyto(c.start, c.owner.read(c.output))

    def _owner(self, port: Output | Input) -> Member:
        if id(port) not in self._owners:
            raise ValueError(f"port {port.name} belongs to no member of the problem")
        return self._owners[id(port)]

    def _into(self, member: Member) -> list[Coupling]:
        """The couplings into `member`'s inputs."""
        return [c for c in self._couplings if self._owner(c.target) is member]

    def _carry(self, couplings: list[Coupling]) -> list["_Carry"]:
        """`couplings` compiled to kernels."""
        carries = [_Carry(c, self) for c in couplings]
        self._carries += carries
        return carries

    def _schedule(self, member: Member) -> None:
        if not any(member is m for m in self._members):
            raise ValueError(f"{member} is scheduled but not a member of the problem")
        self._order.append(member)

    def _join(self, node: Simultaneous | Staggered) -> "_Advance | None":
        """The member a package joins of `node`, where its items are members sharing a joiner; else None."""
        joiner = getattr(node.items[0], "joiner", None)
        if joiner is None or any(
            getattr(m, "joiner", None) is not joiner for m in node.items
        ):
            return None
        for m in node.items:
            self._schedule(m)

        # the joined member, the couplings it did not take over before it
        into = [c for m in node.items for c in self._into(m)]
        joined = joiner(node, tuple(into))
        absorbed = {id(c) for c in joined.couplings}
        if not absorbed <= {id(c) for c in into}:
            raise ValueError("a joiner took over a coupling not into its members")
        self._joined.append(joined.member)
        rest = [c for c in into if id(c) not in absorbed]
        self._refuse_rates(node.items, rest)
        return _Advance(joined.member, self._carry(rest))

    def _refuse_rates(self, items: Sequence[Member], couplings: list[Coupling]) -> None:
        """ValueError for a `Rate` of a member of `items` among `couplings`, which run before those advance: it would read 0."""
        for c in couplings:
            output, rate, _ = c.source._parts()
            if rate and any(self._owner(output) is m for m in items):
                raise ValueError(
                    f"Coupling(Rate({output.name}), {c.target.name}) runs before "
                    f"{output.name} advances in the step, so it would read 0"
                )


# --------------------------------------- runners -------------------------------------
class _Runner:
    """A compiled schedule node: `run()` returns its passes, `once()` runs one."""

    def run(self) -> int:
        self.once()
        return 1

    def once(self) -> None:
        raise NotImplementedError


class _Carry:
    """A compiled coupling: one kernel from the source's buffer into the target's."""

    def __init__(self, coupling: Coupling, coupled: Coupled) -> None:
        self.coupling = coupling
        self.output, self.rate, dt = coupling.source._parts()
        self.owner = coupled._owner(self.output)
        self.target_owner = coupled._owner(coupling.target)
        if not (dt > 0 and math.isfinite(dt)):
            raise ValueError(f"a rate needs a finite dt > 0, got {dt}")

        # the source's buffer, else the coupling's own, filled by the read (an fdm field)
        values, self.copy = self.output.array, self.output.array is None
        if self.copy:
            read = self.owner.read(self.output)
            values = cp.empty(read.shape, read.dtype)

        # shapes, layouts and dtypes of both buffers, each on its member's grid
        target, components = coupling.target, []
        grids = (self.owner.grid, self.target_owner.grid)
        for port, a, grid in zip((self.output, target), (values, target.array), grids):
            if a is None:
                raise ValueError(
                    f"{target.name} is read inside its member's kernel only"
                )
            points = port.location.points(grid)
            components.append(a.size // math.prod(points))
            shapes = (points, (components[-1], *points))
            if a.shape not in shapes or not a.flags.c_contiguous:
                raise ValueError(
                    f"{port.name} must be contiguous of shape {points} or (k, *{points}) "
                    f"at {port.location}, got {a.shape}"
                )
            if a.dtype not in (cp.float32, cp.float64):
                raise ValueError(f"{port.name} is {a.dtype}, not float32 or float64")
        if components[0] != components[1]:
            raise ValueError(
                f"{self.output.name} has {components[0]} values a point, "
                f"{target.name} {components[1]}"
            )

        # the location change on one grid, a placement's transfer between two
        placement = getattr(coupling.source, "placement", None)
        if placement is None and grids[0] != grids[1]:
            raise ValueError(
                f"{self.output.name} and {target.name} are on two grids: a coupling "
                f"between grids takes Sampled or Spread through a Placement"
            )
        if placement is None:
            change = _change(self.output.location, target.location)
        else:
            change = _transfer(coupling.source, self.output, target, grids)

        # the kernel and its arguments; the start of a rate, set by `Coupled.step`
        x, self.target, self.values = values, target.array, values
        self.start = cp.empty_like(x) if self.rate else x
        key = None if coupling.map is None else coupling.map._key()
        chars = (x.dtype.char, self.target.dtype.char)
        ndim = grids[1].ndim
        self.kernel = _kernel(*chars, change, self.rate, components[0], ndim, key)
        self.blocks = ((self.target.size + THREADS - 1) // THREADS,)
        self.dt = x.dtype.type(dt)

        # after the target's size, its grid's voxels or the placement's tables
        self.tail = (np.int64(self.target.size),)
        if placement is None:
            voxels = (*grids[1].voxels, 1)[1:3]
            self.tail += tuple(np.int32(v) for v in voxels)
        else:
            self.tail += placement._tables()

    def run(self) -> None:
        x = self.owner.read(self.output)
        if self.copy:
            cp.copyto(self.values, x)
            x = self.values
        args = (x, self.start if self.rate else x, self.target, self.dt, *self.tail)
        self.kernel(self.blocks, (THREADS,), args)


class _Advance(_Runner):
    """A member advanced after the couplings into it, written and then entered."""

    def __init__(self, member: Member, into: list[_Carry]) -> None:
        self.member, self.into = member, into

    def couple(self) -> None:
        for c in self.into:
            c.run()

    def advance(self) -> None:
        for c in self.into:
            c.target_owner.enter(c.coupling.target)
        self.member.advance()

    def once(self) -> None:
        self.couple()
        self.advance()


class _Together(_Runner):
    """Members advanced from the same state: every coupling into them first."""

    def __init__(self, items: list[_Advance]) -> None:
        self.items = items

    def once(self) -> None:
        for item in self.items:
            item.couple()
        for item in self.items:
            item.advance()


class _InOrder(_Runner):
    def __init__(self, items: list[_Runner]) -> None:
        self.items = items

    def once(self) -> None:
        for item in self.items:
            item.run()


class _Cycle(_Runner):
    """A subcycle: the item's runs, replayed after `replay` found a graph holds them."""

    def __init__(
        self,
        item: _Runner,
        steps: int,
        members: list[Member],
        joined: list[Member],
        carries: list[_Carry],
        fixed: list[FixedPoint],
    ) -> None:
        self.item, self.steps, self.march = item, steps, None
        self.t = 0  # the item's runs, the phase of a graph and of the members' buffers
        self._contents = (members, joined, carries, fixed)

        # the members that keep a start, started before every run
        unique = {id(m): m for m in (*members, *joined)}.values()
        self.starts = [m for m in unique if _starts(m)]
        self.item_run = self._started if self.starts else item.run

    def _started(self) -> int:
        """A run of the item from the state the last left."""
        self.begin()
        return self.item.run()

    def begin(self) -> None:
        """A run begins: the members that keep a start started."""
        for m in self.starts:
            m.start()

    def replay(self, scheduled: Counter) -> None:
        """Replay the item where a graph holds it, `scheduled` counting each member's nodes."""
        members, joined, carries, fixed = self._contents
        inside = Counter(map(id, members))
        alone = all(scheduled[k] == n for k, n in inside.items())
        reads = all(id(c.owner) in inside for c in carries)
        graphed = all(m.graphed for m in (*members, *joined)) and not fixed
        if alone and reads and graphed:
            run, block = self.item_run, None if self.starts else _block(self.item)
            self.march = define_march(lambda t: run(), block)

    def once(self) -> None:
        # a graph is not captured within a capture: evolve's, an enclosing cycle's
        if self.march is None or cp.cuda.get_current_stream().is_capturing():
            for _ in range(self.steps):
                self.item_run()
        else:
            self.march(self.t, self.steps)
        self.t += self.steps


class _Repeat(_Runner):
    """A fixed point: the item until its criterion holds."""

    def __init__(self, node: FixedPoint, item: _Runner, coupled: Coupled) -> None:
        self.node, self.item = node, item
        self.output = node.until.output
        self.owner = coupled._owner(self.output)
        self.old = cp.empty_like(self.output.array)
        values = cp.empty_like(self.output.array)
        self.work = _Work(values, cp.empty(2, values.dtype))

    def run(self) -> int:
        return self.iterate(self.item.run)

    def iterate(self, run: Callable[[], object]) -> int:
        """`run` (a pass of the item) until the criterion holds, the passes returned; RuntimeError after `max_iterations`."""
        node = self.node
        for k in range(1, node.max_iterations + 1):
            cp.copyto(self.old, self.owner.read(self.output))
            run()
            new = self.owner.read(self.output)
            if k >= node.min_iterations and node.until._converged(
                new, self.old, self.work
            ):
                return k
        raise RuntimeError(
            f"the fixed point of {self.output.name} did not converge in "
            f"{node.max_iterations} iterations"
        )

    def once(self) -> None:
        self.item.run()


def _block(runner: _Runner) -> TemporalBlock | None:
    """The `block` of the member `runner` advances alone, no coupling into it; else None."""
    lone = isinstance(runner, _Advance) and not runner.into
    return runner.member.block if lone else None


# --------------------------------------- kernels -------------------------------------
def _max_abs(values: cpt.NDArray, work: _Work) -> float:
    """max |`values`| on the host, through `work` (CuPy's maximum, a NaN kept)."""
    cp.amax(cp.abs(values, out=work.values), out=work.red[1, ...])
    return float(work.red[1])


def _check_derivatives(
    expression: str,
    derivatives: Mapping[str, str],
    values: Mapping[str, cpt.NDArray],
    constants: Mapping[str, float],
) -> None:
    """ValueError where a stated derivative of `expression` differs from its differences, in fp64.

    Checked at up to 4096 points of `values` (arrays of one size by variable name) and at
    them shifted by +0.37 (1 + |v|) and by -0.29 (1 + |v|), each variable alone by a step of
    1e-4 (1 + |v|), so that a map in float functions passes too (derivatives.cuh);
    ValueError too where no point is finite.
    """
    names = tuple(values)
    stride = max(1, next(iter(values.values())).size // 4096)
    base = [cp.ravel(v)[::stride].astype(cp.float64) for v in values.values()]
    points = [
        cp.concatenate([b, b + 0.37 * (1 + abs(b)), b - 0.29 * (1 + abs(b))])
        for b in base
    ]
    key = (expression, tuple(derivatives[n] for n in names), names)
    kernel = _derivative_check(*key, tuple(constants.items()))
    status = cp.empty((len(names), points[0].size), cp.int32)
    stated, differenced = cp.empty(status.shape), cp.empty(status.shape)
    kernel(*points, *status, *stated, *differenced)

    # the first point that fails, else a point checked at all
    for k, name in enumerate(names):
        bad = cp.flatnonzero(status[k] == 1)
        if bad.size:
            i = int(bad[0])
            at = ", ".join(f"{n} = {float(p[i])!r}" for n, p in zip(names, points))
            raise ValueError(
                f"the derivative in {name} of {expression} is {float(stated[k, i])!r} "
                f"at {at}, its difference {float(differenced[k, i])!r}"
            )
    if not bool((status != 2).any()):
        raise ValueError(f"{expression} or its derivatives are finite at no point")


@functools.cache
def _derivative_check(
    expression: str,
    derivatives: tuple[str, ...],
    names: tuple[str, ...],
    constants: tuple[tuple[str, float], ...],
) -> cp.ElementwiseKernel:
    """The fp64 kernel of `_check_derivatives`: per variable its status, the stated derivative and the central difference."""
    lines = [f"const double {k} = {float(v)!r};" for k, v in constants]
    args = ", ".join(f"const double {n}" for n in names)
    preamble = [CHECK_PATH.read_text(), f"__device__ double f_({args}) {{", *lines]
    preamble += [f"return {expression};", "}"]
    for k, derivative in enumerate(derivatives):
        preamble += [f"__device__ double d{k}_({args}) {{", *lines]
        preamble += [f"return {derivative};", "}"]

    # per variable, the function a step h_ either side in it alone
    body = [f"const double at_ = f_({', '.join(names)});"]
    for k, name in enumerate(names):
        up = ", ".join(f"{n} + h_" if n == name else n for n in names)
        down = ", ".join(f"{n} - h_" if n == name else n for n in names)
        body += [
            f"{{ const double h_ = 1e-4 * (1 + fabs({name}));",
            f"const double up_ = f_({up}), down_ = f_({down});",
            f"stated{k}_ = d{k}_({', '.join(names)});",
            f"differenced{k}_ = (up_ - down_) / (2 * h_);",
            f"status{k}_ = derivative_status(at_, up_, down_, stated{k}_, h_, {name}); }}",
        ]
    outputs = [f"int32 status{k}_" for k in range(len(names))]
    outputs += [f"float64 stated{k}_" for k in range(len(names))]
    outputs += [f"float64 differenced{k}_" for k in range(len(names))]
    return cp.ElementwiseKernel(
        ", ".join(f"float64 {n}" for n in names),
        ", ".join(outputs),
        "\n".join(body),
        "derivative_check",
        preamble="\n".join(preamble),
    )


def _max_change(new: cpt.NDArray, old: cpt.NDArray, work: _Work) -> None:
    """max |`new` - `old`| into `work.red[0]`, a NaN kept (CuPy's maximum, by CUB)."""
    cp.subtract(new, old, out=work.values)
    cp.amax(cp.abs(work.values, out=work.values), out=work.red[0, ...])


def _transfer(
    source: Sampled | Spread,
    output: Output,
    target: Input,
    grids: tuple[Grid, Grid],
) -> str:
    """The -D flag of the transfer of `source` from `output` on `grids[0]` to `target` on `grids[1]`; ValueError where its placement does not join them."""
    placement, sampled = source.placement, isinstance(source, Sampled)
    corners, centres = (Corners(1), placement.body), (Centres(), placement.grid)
    expected = (corners, centres) if sampled else (centres, corners)
    found = ((output.location, grids[0]), (target.location, grids[1]))
    if found != expected:
        raise ValueError(
            f"{type(source).__name__} carries {expected[0][0]} of {expected[0][1]} to "
            f"{expected[1][0]} of {expected[1][1]}, not {output.name} at {found[0][0]} "
            f"of {found[0][1]} to {target.name} at {found[1][0]} of {found[1][1]}"
        )
    return "-DSAMPLED" if sampled else "-DSPREAD"


def _change(source: Corners | Centres, target: Corners | Centres) -> str:
    """The -D flag of the location change from `source` to `target`; ValueError where there is none."""
    if source == target:
        return ""
    if source == Corners(1) and target == Centres():
        return "-DCORNERS_TO_CENTRES"
    if source == Centres() and target == Corners(1):
        return "-DCENTRES_TO_CORNERS"
    raise ValueError(f"no location change from {source} to {target}")


@functools.cache
def _kernel(
    source: str,
    target: str,
    change: str,
    rate: bool,
    components: int,
    ndim: int,
    map: tuple[str, tuple[tuple[str, float], ...]] | None,
) -> Callable:
    """The coupling kernel of the dtype chars `source`, `target`, the location `change`, a `rate`, the `components` a point and the `map` key.

    Compiled without fast math and with `--fmad=false`, so that a map rounds as the composed
    CuPy expression of it.
    """
    types = {"f": "float", "d": "double"}
    expression, constants = ("x", ()) if map is None else map
    for name, _ in constants:
        if not _NAME.match(name):
            raise ValueError(f"constant {name} is not a name")
    lines = [f"typedef {types[source]} source_t;", f"typedef {types[target]} target_t;"]
    lines += [f"constexpr source_t {k} = {float(v)!r};" for k, v in constants]
    lines += [
        "__device__ __forceinline__ source_t map_(const source_t x) {",
        f"  return {expression};",
        "}",
    ]

    # the flags of the location change, a rate and the components a point
    options = ("--fmad=false", f"-DNDIM={ndim}", *([change] if change else []))
    options += ("-DRATE",) if rate else ()
    options += (f"-DCOMPONENTS={components}",) if components > 1 else ()
    if change in ("-DSAMPLED", "-DSPREAD"):
        lines.append(BILINEAR_PATH.read_text())
    code = "\n".join(lines) + "\n" + KERNEL_PATH.read_text()
    return raw_module(code, options).get_function("coupling_kernel")
