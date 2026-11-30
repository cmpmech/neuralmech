"""Box boundary conditions, one per (axis, side).

A condition is a declarative marker. `Wall` enters the node flags once, as a bounce-back
face the kernel reads, and `Slip` as a solid ghost layer the kernel reflects off; `Periodic`
and `Outflow` leave the ghost layer fluid and name the interior layer it is refilled from
after every step, which `define_fill` turns into a copy or, for a condition naming a
`kernel`, a launch. `define_fill_adjoint` is its transpose.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..core.backend import cp, cpt

if TYPE_CHECKING:
    from ..core.lattice import Simulation


# ------------------------------------- conditions ------------------------------------
@dataclass(frozen=True)
class BoundaryCondition:
    """Base marker: the ghost layer is refilled from `image`, or not at all."""

    kernel: ClassVar[str | None] = None  # refills the ghost in place of a plain copy
    adjoint_kernel: ClassVar[str | None] = None  # the transpose of `kernel`

    def image(self, side: int, n: int) -> int | None:
        """The node the ghost of `side` copies on an axis of `n` nodes, None for none."""
        return None


@dataclass(frozen=True)
class Wall(BoundaryCondition):
    """Halfway bounce-back, moving tangentially (a lid) or normally (an inlet) at `velocity`."""

    velocity: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Slip(BoundaryCondition):
    """Free slip: halfway specular reflection, no flow through the face and no shear along it."""


@dataclass(frozen=True)
class Periodic(BoundaryCondition):
    """The ghost copies the interior layer on the opposite side."""

    def image(self, side: int, n: int) -> int:
        """The last interior node for the low ghost, the first for the high one."""
        return n - 2 if side == 0 else 1


@dataclass(frozen=True)
class Outflow(BoundaryCondition):
    """Pressure outlet: the ghost takes the adjacent layer with its density reset to 1."""

    kernel = "outflow_kernel"
    adjoint_kernel = "outflow_adjoint_kernel"

    def image(self, side: int, n: int) -> int:
        """The adjacent interior node."""
        return 1 if side == 0 else n - 2


def canonical_boundary(
    boundary: BoundaryCondition | Sequence | None, ndim: int
) -> tuple[tuple[BoundaryCondition, BoundaryCondition], ...]:
    """makes the boundary canonical ((low, high),) * ndim, `None` a stationary wall everywhere"""
    if boundary is None:
        boundary = Wall()
    if isinstance(boundary, BoundaryCondition):
        boundary = (boundary,) * ndim
    if len(boundary) != ndim:
        raise ValueError(f"boundary needs one (low, high) pair per axis: {ndim}")

    # a (low, high) pair per axis, periodic on both sides or on neither
    pairs = []
    for pair in boundary:
        if isinstance(pair, BoundaryCondition):
            pair = (pair, pair)
        if len(pair) != 2:
            raise ValueError("a boundary axis is a (low, high) pair of conditions")
        if isinstance(pair[0], Periodic) != isinstance(pair[1], Periodic):
            raise ValueError(f"periodic needs both sides of the axis: {pair}")
        # a moving wall's velocity has a component per axis
        for bc in pair:
            if (
                isinstance(bc, Wall)
                and bc.velocity is not None
                and len(bc.velocity) != ndim
            ):
                raise ValueError(
                    f"wall velocity needs {ndim} components: {bc.velocity}"
                )
        pairs.append(tuple(pair))
    return tuple(pairs)


# ----------------------------------- ghost refills -----------------------------------
def _refills(sim):
    for d, pair in enumerate(sim.boundary):
        for side, bc in enumerate(pair):
            source = bc.image(side, sim.Nx[d])
            if source is not None:
                yield d, (0 if side == 0 else sim.Nx[d] - 1), source, bc


def slips(sim: Simulation) -> bool:
    """Whether a face of `sim` is a `Slip`, which only the plain step reflects off."""
    return any(isinstance(bc, Slip) for pair in sim.boundary for bc in pair)


def refilled_once(sim: Simulation) -> bool:
    """Whether the refilled faces share one axis, so the adjoint kernel transposes each refill at its image."""
    return len({d for d, *_ in _refills(sim)}) <= 1


def _views(sim, field, d, ghost, source):
    dst = [slice(None)] * sim.ndim
    src = [slice(None)] * sim.ndim
    dst[d], src[d] = ghost, source
    return field[(Ellipsis, *dst)], field[(Ellipsis, *src)]


def define_fill(
    sim: Simulation,
    field: cpt.NDArray,
    kernels: cp.RawModule | None = None,
    *,
    periodic: bool = True,
) -> Callable[[], None]:
    """Closure refilling the ghost layers of `field` from their images, axis by axis.

    Each refill spans the other axes' ghosts too, so in sequence the edges and corners
    come out right. Without `kernels` every refill is a plain copy, which is what the
    node flags want. Views and arguments are built once, so the closure allocates nothing.

    Args:
        sim: the simulation fixing the grid and the boundary.
        field: (..., *Nx_padded) array refilled in place.
        kernels: the compiled module launching kernel refills, None for plain copies.
        periodic: also copy the periodic ghosts, which the step never reads since its
            kernels pull from the image directly.
    """
    refills = []
    for d, ghost, source, bc in _refills(sim):
        if not periodic and isinstance(bc, Periodic):
            continue
        if kernels is not None and bc.kernel is not None:
            refills.append(
                _define_launch(sim, [field], kernels, bc.kernel, d, ghost, source)
            )
            continue
        views = _views(sim, field, d, ghost, source)
        refills.append(lambda views=views: cp.copyto(*views))

    def fill():
        for refill in refills:
            refill()

    return fill


def define_fill_adjoint(
    sim: Simulation, lam: cpt.NDArray, kernels: cp.RawModule, f: cpt.NDArray
) -> Callable[[], None]:
    """Closure applying the transpose of `define_fill` to the adjoint `lam`, in place.

    The refills run in reverse, each moving its ghost's adjoint onto the image and
    zeroing the ghost; a kernel refill is linearised about the populations `f`.
    """
    refills = []
    for d, ghost, source, bc in reversed(list(_refills(sim))):
        if bc.adjoint_kernel is not None:
            refills.append(
                _define_launch(
                    sim, [lam, f], kernels, bc.adjoint_kernel, d, ghost, source
                )
            )
            continue
        ghosts, images = _views(sim, lam, d, ghost, source)

        def refill(ghosts=ghosts, images=images):
            images += ghosts
            ghosts.fill(0)

        refills.append(refill)

    def fill():
        for refill in refills:
            refill()

    return fill


def _define_launch(sim, fields, kernels, name, d, ghost, source):
    kernel = kernels.get_function(name)
    others = [e for e in range(sim.ndim) if e != d]
    # one thread per node of the ghost layer, spanning the other axes' ghosts
    extents = [sim.Nx[e] for e in others] + [1]
    strides = [sim.strides[e] for e in others] + [0]
    num = extents[0] * extents[1]
    threads = 256
    blocks = ((num + threads - 1) // threads,)
    args = [*fields, np.int64(sim.size)]
    args += [np.int32(ghost * sim.strides[d]), np.int32(source * sim.strides[d])]
    args += [np.int32(v) for v in (extents[0], strides[0], extents[1], strides[1])]
    return lambda: kernel(blocks, (threads,), args)
