"""The lattice Boltzmann members of a coupled problem (`cuvox.core.coupling`): a flow and the scalar it carries.

A `Scalar` lives on the lattice of its `Flow`, its populations after the flow's in one
buffer: `join` compiles a `Simultaneous` node of the two into the Boussinesq kernel,
taking over the coupling of the scalar into the flow's `density`. A flow alone steps in
its own kernel; a scalar never steps alone. Ports at the voxel centres are the interior
nodes. A step depends on its parity alone, so `Coupled.evolve` and a `Subcycle` replay the
steps as graphs; a read that allocates (the scalar, the populations in place) is refused
there. A flow on two buffers reverses its step (`core.adjoint`) by the transient adjoint
of `adjoint.py`, joined with its scalar by the transposed Boussinesq step.
"""

from __future__ import annotations

import dataclasses
import math
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..core.backend import cp, cpt
from ..core.coupling import Input, Joined, Map, Member, Output, Reverse, Simultaneous
from ..core.grid import Centres, Grid
from ..core.lattice import interior
from .adjoint import (
    define_adjoint_step,
    define_buoyant_adjoint_step,
    define_wall_force_adjoint,
)
from .boundary import Periodic, define_fill_adjoint, refilled_once
from .boussinesq import Boussinesq, CumulantBoussinesq, scalar
from .cumulant import Cumulant
from .simulation import (
    FLUID,
    LatticeBoltzmann,
    Moments,
    compile_lbm,
    define_cover,
    define_inplace,
    define_simulation,
    define_wall_force,
    moments,
    swap,
)
from .velocities import D2Q5

if TYPE_CHECKING:
    from ..core.adjoint import Bars
    from ..core.coupling import Coupled, Coupling, Staggered, _Runner

LINEAR = "SCALE * (x - REFERENCE)"  # the one map `join` compiles, built by `linear`
# the class carrying a scalar on the collision of each flow class
_CARRYING = {LatticeBoltzmann: Boussinesq, Cumulant: CumulantBoussinesq}


# -------------------------------------- helpers --------------------------------------
def linear(scale: float, reference: float = 0.0) -> Map:
    """The map `scale * (x - reference)`, a linear equation of state, which `join` compiles."""
    return Map(LINEAR, SCALE=scale, REFERENCE=reference)


def join(node: Simultaneous | Staggered, couplings: tuple[Coupling, ...]) -> Joined:
    """A flow and the scalar it carries as one member stepping in the Boussinesq kernel, a flow alone in its own.

    The node is `Simultaneous`, as the kernel collides both from the same state. The coupling
    of the scalar's `T` into the flow's `density`, through no map or a `linear` one, becomes
    the kernel's buoyancy `scale * gravity` and its reference; the kernel takes no other.
    The kernel keeps the flow's collision: two rates, or the cumulant's of a `Cumulant`.
    """
    flows = [m for m in node.items if isinstance(m, Flow)]
    scalars = [m for m in node.items if isinstance(m, Scalar)]
    if not (isinstance(node, Simultaneous) and len(flows) == 1 and len(scalars) <= 1):
        raise ValueError(
            f"a flow joins its scalar in Simultaneous(flow, scalar), not "
            f"{type(node).__name__} of {len(flows)} flows and {len(scalars)} scalars"
        )

    # a flow alone may move its solid, a flow with its scalar not
    (flow,) = flows
    if not scalars:
        flow._move(couplings)
        return Joined(flow._alone(), ())
    if any(c.target is getattr(flow, "covered", None) for c in couplings):
        raise ValueError("a flow joined with a scalar moves no solid: no covered")
    (carried,) = scalars
    if carried.flow is not flow:
        raise ValueError("the scalar is carried by another flow than the node's")

    # the buoyancy (T into density, a linear map or none); the core carries the others
    taken = [c for c in couplings if c.target is getattr(flow, "density", None)]
    if any(c.source is not carried.T for c in taken):
        raise ValueError(
            "the joined kernel takes the flow's density from its scalar's T"
        )
    if flow.gravity is not None and not taken:
        raise ValueError("gravity pulls on the flow's density, which no coupling sets")
    scale, reference = 1.0, 0.0
    if taken and taken[0].map is not None:
        expression, constants = taken[0].map.expression, taken[0].map.constants
        if expression != LINEAR or set(constants) != {"SCALE", "REFERENCE"}:
            raise ValueError(
                f"the joined kernel compiles linear maps, not {expression}"
            )
        scale, reference = constants["SCALE"], constants["REFERENCE"]
    # a component gravity lacks stays a positive zero, as the kernel's force always took it
    gravity = flow.gravity or (0.0,) * flow.sim.ndim
    buoyancy = tuple(scale * g if g else 0.0 for g in gravity)

    # the flow's configuration and collision with the scalar's, its populations after the flow's
    if type(flow.sim) not in _CARRYING:
        raise ValueError(f"no kernel carries a scalar on a {type(flow.sim).__name__}")
    config = {f.name: getattr(flow.sim, f.name) for f in dataclasses.fields(flow.sim)}
    sim = _CARRYING[type(flow.sim)](
        **config,
        diffusivity=carried.diffusivity,
        buoyancy=buoyancy,
        reference=reference,
        held=carried.held,
    )
    lattice = flow._start(sim, cp.concatenate([flow._f, carried._h]))
    carried._lattice, carried._h = lattice, None
    lattice._scalar = weakref.ref(carried)
    return Joined(lattice, tuple(taken))


def _uncaptured(what: str) -> None:
    """ValueError inside a captured graph, where reading `what` would allocate."""
    if cp.cuda.get_current_stream().is_capturing():
        raise ValueError(f"reading {what} allocates: step by Coupled.step, not evolve")


class _Lattice(Member):
    """Populations stepped by the kernel of `sim` from `f`, the flow's first, the step alternating on its parity alone.

    Two buffers or one in place, so the launches of a captured chunk of an even number of
    steps replay in phase.
    """

    graphed = True

    def __init__(self, flow: Flow, sim: LatticeBoltzmann, f: cpt.NDArray) -> None:
        self.grid, self.sim, self.parity = flow.grid, sim, 0
        self._flow = weakref.ref(flow)  # the flow owns the lattice: no cycle
        self._scalar = None  # a joined scalar, weakly, set by `join`
        self.wall_force = define_wall_force(sim)
        if sim.inplace:
            self._buffers = (f, f)
            self._step = define_inplace(sim, f)
        else:
            F, self._step = define_simulation(sim, f)
            self._buffers = (F[0], F[1])

    def advance(self) -> None:
        self._step(self.parity)
        self.parity ^= 1

    def state(self) -> tuple[cpt.NDArray, ...]:
        """Both buffers (the one in place): a step writes one from the other."""
        return self._buffers

    def reverse(self) -> _FlowReverse:
        """Its flow's reverse (`Flow.reverse`), one object for both."""
        return self._flow().reverse()

    @property
    def populations(self) -> cpt.NDArray:
        """The current populations, in place in the layout of the march."""
        return self._buffers[self.parity]

    @contextmanager
    def unswapped(self) -> Iterator[cpt.NDArray]:
        """The current populations in their own slots: in place swapped for the block, after an even number of steps."""
        f = self.populations
        if not self.sim.inplace:
            yield f
            return
        if self.parity:
            raise ValueError(
                "in place, the populations read after an even number of steps"
            )
        _uncaptured("the populations in place")
        swap(self.sim, f)
        try:
            yield f
        finally:
            swap(self.sim, f)


# ---------------------------------------- members ------------------------------------
class Flow(Member):
    """The lattice Boltzmann flow of `sim` from the populations `f`, on voxels of edge `h`.

    `gravity`, an acceleration in lattice units, pulls on the input `density`:
    the deviation rho - rho_0 that a carried scalar sets through a coupling (Boussinesq), a
    flow under gravity stepping joined with it. A flow without gravity has no `density`
    and steps alone in the kernel of `sim`, or joined with a passive scalar. The output
    `force` is the fluid's force on its solid nodes (`define_wall_force`); with the
    `wall_velocity` of `sim` the input `velocity` moves them and the input `covered`, nonzero
    where a moving solid covers a node, moves the solid itself (`define_cover`). With the
    `resistance` of `sim`, the input `resistance` sets its interior, which it starts from.
    Its reverse (`reverse`) is the transient adjoint of a flow on two buffers, alone or
    joined with its scalar.
    """

    joiner = staticmethod(join)
    graphed = True

    def __init__(
        self,
        sim: LatticeBoltzmann,
        f: cpt.NDArray,
        *,
        gravity: tuple[float, ...] | None = None,
        h: float = 1.0,
    ) -> None:
        if sim.carries_scalar:
            raise ValueError("a flow carries a Scalar member, not a Boussinesq scalar")
        if f.shape != (sim.q, *sim.Nx_padded) or f.dtype != sim.storage_dtype:
            raise ValueError(
                f"f must be {sim.storage_dtype.__name__} on {(sim.q, *sim.Nx_padded)}, "
                f"not {f.dtype} on {f.shape}"
            )
        if gravity is not None and not (
            len(gravity) == sim.ndim and all(math.isfinite(g) for g in gravity)
        ):
            raise ValueError(f"gravity needs {sim.ndim} finite components: {gravity}")

        # the interior's grid, the ports
        periodic = tuple(isinstance(low, Periodic) for low, _ in sim.boundary)
        self.grid = Grid(tuple(n - 2 for n in sim.Nx), h, periodic)
        self.sim, self.gravity, self._f, self._lattice = sim, gravity, f, None
        vectors = (sim.ndim, *self.grid.voxels)
        self.force = Output("force", Centres(), cp.zeros(vectors, sim.dtype))
        if gravity is not None:
            self.density = Input(
                "density", Centres(), cp.zeros(self.grid.voxels, sim.dtype)
            )
        if sim.wall_velocity is not None:
            self.velocity = Input("velocity", Centres(), cp.zeros(vectors, sim.dtype))
            covered = cp.zeros(self.grid.voxels, sim.dtype)
            self.covered = Input("covered", Centres(), covered)

        # the resistance from that of sim until a coupling writes it
        if sim.resistance is not None:
            inner = cp.ascontiguousarray(sim.resistance[interior(sim.Nx)])
            self.resistance = Input("resistance", Centres(), inner)
        self._cover = None  # compiled where a coupling writes covered
        self._reversed = None  # made once, its lattice's too

    @property
    def populations(self) -> cpt.NDArray:
        """The flow's current (q, *Nx_padded) populations in the stored form, in place in the layout of the march."""
        return self._stepping().populations[: self.sim.q]

    def moments(self) -> Moments:
        """Density and velocity on the interior, NaN off the fluid, a carried scalar's force taken off (`moments`)."""
        lattice = self._stepping()
        with lattice.unswapped() as f:
            return moments(lattice.sim, f)

    def read(self, output: Output) -> cpt.NDArray:
        """The force on the solid nodes of the current populations into `force`."""
        lattice = self._stepping()
        with lattice.unswapped() as f:
            lattice.wall_force(f, self.force.array)
        return self.force.array

    def enter(self, port: Input) -> None:
        """The interior resistance into that of `sim`; the velocity of the interior solid nodes into the wall velocity of `sim`; the moving solid's nodes, those it uncovers refilled."""
        if port is getattr(self, "resistance", None):
            cp.copyto(self.sim.resistance[interior(self.sim.Nx)], port.array)
            return
        if port is self.velocity:
            inside = (slice(None), *interior(self.sim.Nx))
            cp.copyto(self.sim.wall_velocity[inside], self.velocity.array)
        if port is self.covered:
            lattice = self._stepping()
            with lattice.unswapped() as f:
                self._cover(f, self.covered.array)

    def advance(self) -> None:
        self._lattice.advance()

    def state(self) -> tuple[cpt.NDArray, ...]:
        """Its lattice's buffers."""
        return self._stepping().state()

    def reverse(self) -> _FlowReverse:
        """The reverse of its steps, made once and shared with its lattice; ValueError for what it does not reverse."""
        if self._reversed is None:
            self._reversed = _FlowReverse(self)
        return self._reversed

    def _compile(self, coupled: Coupled) -> _Runner:
        self._alone()  # scheduled on its own, in no node joined with a scalar
        self._move(coupled._into(self))
        return super()._compile(coupled)

    def _move(self, couplings: Sequence[Coupling]) -> None:
        """The refill and flags of a moving solid, compiled where one of `couplings` writes `covered`."""
        if any(c.target is getattr(self, "covered", None) for c in couplings):
            self._cover = define_cover(self.sim)

    def _alone(self) -> _Lattice:
        """The flow's lattice stepped by its own kernel."""
        if self.gravity is not None:
            raise ValueError("a flow under gravity steps in Simultaneous(flow, scalar)")
        return self._start(self.sim, self._f)

    def _start(self, sim: LatticeBoltzmann, f: cpt.NDArray) -> _Lattice:
        """The lattice stepping the flow by the kernel of `sim` from `f`, once."""
        if self._lattice is not None:
            raise ValueError("a flow steps in one coupled problem")
        self._lattice, self._f = _Lattice(self, sim, f), None
        return self._lattice

    def _stepping(self) -> _Lattice:
        if self._lattice is None:
            raise ValueError("the flow steps once a Coupled problem compiled it")
        return self._lattice


class Scalar(Member):
    """A scalar T carried by `flow`, from its D2Q5 populations `h`, diffusing at `diffusivity`.

    It steps joined with its flow (`join`), held on faces as `held` gives (`Boussinesq`);
    the output `T` is the scalar on the interior, NaN off the fluid. Its flow's reverse
    reverses the joined step.
    """

    joiner = staticmethod(join)
    graphed = True

    def __init__(
        self,
        flow: Flow,
        h: cpt.NDArray,
        *,
        diffusivity: float,
        held: tuple[tuple[float | None, float | None] | None, ...] | None = None,
    ) -> None:
        if not isinstance(flow, Flow):
            raise ValueError(f"a scalar is carried by a Flow, not {flow}")
        sim = flow.sim
        if h.shape != (len(D2Q5.w), *sim.Nx_padded) or h.dtype != sim.dtype:
            raise ValueError(
                f"h must be {sim.precision} on {(len(D2Q5.w), *sim.Nx_padded)}, not "
                f"{h.dtype} on {h.shape}"
            )
        self.grid, self.flow, self._h, self._lattice = flow.grid, flow, h, None
        self.diffusivity, self.held = diffusivity, held
        self.T = Output("T", Centres(), cp.empty(flow.grid.voxels, sim.dtype))
        self._reversed = None  # made once

    @property
    def populations(self) -> cpt.NDArray:
        """The scalar's current (5, *Nx_padded) populations, in place in the layout of the march."""
        return self._stepping().populations[self.flow.sim.q :]

    def read(self, output: Output) -> cpt.NDArray:
        """The scalar on the interior into `T`, NaN off the fluid (`scalar`)."""
        _uncaptured("the scalar")
        lattice = self._stepping()
        with lattice.unswapped() as f:
            cp.copyto(self.T.array, scalar(lattice.sim, f))
        return self.T.array

    def state(self) -> tuple[cpt.NDArray, ...]:
        """Its lattice's buffers, the flow's too."""
        return self._stepping().state()

    def reverse(self) -> _ScalarReverse:
        """The cotangent of its populations, held by its flow's reverse, made once; ValueError as `Flow.reverse`."""
        if self._reversed is None:
            self._reversed = _ScalarReverse(self.flow.reverse())
        return self._reversed

    def _stepping(self) -> _Lattice:
        if self._lattice is None:
            raise ValueError(
                "the scalar steps once a Coupled problem joined it with its flow"
            )
        return self._lattice


# -------------------------------------- reverse --------------------------------------
class _FlowReverse(Reverse):
    """The reverse of a flow's step on two buffers: the transient adjoint step of `adjoint.py` about the step's start and end, joined with its scalar the transposed Boussinesq step about the start.

    The cotangent of the populations is its own, the flow's (`populations`) then a joined
    scalar's (`_ScalarReverse`), held between steps; the force's and the scalar's `T`'s are
    folded into it (`define_wall_force_adjoint`; `T` sums the scalar's populations at a
    fluid node) before a step's reverse and at the step's start, and consumed; the
    resistance's gains the step's gradient. The slots of the nodes not fluid, which no step
    reads, and of the periodic ghosts keep a cotangent of 0; the kernel zeros those toward
    a refilled ghost, which no node writes, or a launch clears them first where launches
    transpose the refills (joined with a scalar there are none: the kernels pull across a
    periodic face from the image). It holds the flow's lattice and ports, not the flow.
    ValueError, naming them, for a flow in place or in half storage, and for what its
    transposed step does not take (`define_adjoint_step`, `define_buoyant_adjoint_step`):
    a slip face, a moving solid (`wall_velocity`), a collision not `transposed`.
    """

    def __init__(self, flow: Flow) -> None:
        lattice = flow._stepping()
        sim = lattice.sim
        refused = {"in place": sim.inplace, "in half storage": sim.half_storage}
        if any(refused.values()):
            names = [name for name, on in refused.items() if on]
            raise ValueError(f"no reverse of a flow {', '.join(names)}")
        self.lattice, self._force = lattice, flow.force
        self._resistance = getattr(flow, "resistance", None)
        self._T = None if lattice._scalar is None else lattice._scalar().T

        # the cotangent pair, current in L[k], the flow's slots then a scalar's
        kernels = compile_lbm(sim)
        shape = (sim.populations, *sim.Nx_padded)
        self._L, self._k = cp.zeros((2, *shape), sim.dtype), 0
        self._flows = tuple(lam[: sim.q] for lam in self._L)  # views made once
        self._scalars = tuple(lam[sim.q :] for lam in self._L)
        self._dalpha = cp.zeros(sim.Nx_padded, sim.dtype)  # the step's gradient
        self._wall_force = define_wall_force_adjoint(sim)
        self._inner = interior(sim.Nx)
        self._fills = None

        # joined with a scalar: no refill, T's cotangent 0 off the fluid
        if self._T is not None:
            dalpha = None if self._resistance is None else self._dalpha
            self._step = define_buoyant_adjoint_step(sim, kernels, dalpha)
            self._fluid = sim.flags[self._inner] == FLUID
            self._T_bar = cp.zeros(self._fluid.shape, sim.dtype)
            self._inside = tuple(h[(slice(None), *self._inner)] for h in self._scalars)
            return

        # the step writes zero dJdf plus its own to each live slot, its gradient onto zero
        zero = cp.zeros_like(self._dalpha)
        dJdf = cp.zeros(shape, sim.dtype)
        self._step = define_adjoint_step(sim, kernels, dJdf, self._dalpha, start=zero)

        # the refills transposed by launches where the kernel does not, per cotangent and state
        if not refilled_once(sim):
            self._fills = [
                [define_fill_adjoint(sim, lam, kernels, f) for f in lattice._buffers]
                for lam in self._L
            ]

    @property
    def populations(self) -> cpt.NDArray:
        """The cotangent of the flow's populations after the step reversed next, (q, *Nx_padded): a seed adds to it at the fluid nodes but the periodic ghosts; after a run, that of those it began from."""
        return self._flows[self._k]

    def advance(self, bars: Bars) -> None:
        """The populations' cotangent at the step's start from that after it, the force's and T's folded in first; the resistance's gradient added."""
        lattice, L, k = self.lattice, self._L, self._k
        p = lattice.parity ^ 1  # the step read buffer p and wrote 1 - p
        self._fold(bars)
        if self._fills is not None:
            self._fills[k][1 - p]()
            L[1 - k].fill(0)  # a slot toward a ghost no node writes, as the kernel does

        # the step transposed, a flow alone's refills about the step's end
        f, f_next = lattice._buffers[p], lattice._buffers[1 - p]
        if self._T is None:
            self._step(f, L[k], L[1 - k], f_next=f_next)
        else:
            self._step(f, L[k], L[1 - k])
        self._k = 1 - k
        if self._resistance is not None:
            bars[self._resistance] += self._dalpha[self._inner]

    def start(self, bars: Bars) -> None:
        """The force's and T's cotangents at the step's start folded in."""
        self._fold(bars)

    def phase(self) -> int:
        """The lattice's parity, whose buffer holds the current populations."""
        return self.lattice.parity

    def rewind(self, phase: int) -> None:
        self.lattice.parity = phase

    def zero(self) -> None:
        self._L.fill(0)

    def _fold(self, bars: Bars) -> None:
        """The force's and a joined scalar's T's cotangents into the populations', consumed."""
        force = bars[self._force]
        self._wall_force(force, self._flows[self._k])
        force.fill(0)
        if self._T is None:
            return

        # each of the scalar's populations at a fluid node gains T's
        T = bars[self._T]
        cp.copyto(self._T_bar, T, where=self._fluid)
        inside = self._inside[self._k]
        inside += self._T_bar
        T.fill(0)


class _ScalarReverse(Reverse):
    """The reverse of a scalar joined with its flow: the flow's reverse `flow` reverses the joined step and folds `T`'s cotangent in, this one gives the scalar's slots."""

    def __init__(self, flow: _FlowReverse) -> None:
        self._flow = flow

    @property
    def populations(self) -> cpt.NDArray:
        """The cotangent of the scalar's populations after the step reversed next, (5, *Nx_padded): a seed adds to it at the fluid nodes but the periodic ghosts; after a run, that of those it began from."""
        return self._flow._scalars[self._flow._k]
