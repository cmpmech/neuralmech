"""Bond-based peridynamics on a 2D lattice: a particle on every node, the bonds of a
horizon of m spacings a fixed stencil of lattice offsets, the intact ones a bit per bond
of each particle. `define_force` evaluates the intact bonds and breaks the overstretched
ones in one pass, the bonds in float32 from the float64 displacements."""

import functools
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core.backend import cp, cpt
from ..core.lattice import compile_module

KERNEL_PATH = Path(__file__).parent / "kernels" / "peridynamics.cu"
THREADS = 256

bond_counts = cp.ElementwiseKernel(
    "uint32 bits", "int32 count", "count = __popc(bits)", "bond_counts"
)  # the intact bonds of every particle


# -------------------------------------- helpers --------------------------------------
def _views(p: int, q: int, shape: tuple[int, ...]) -> tuple[tuple[slice, ...], ...]:
    """The slices of the particles whose partner at offset (p, q) lies on the lattice, and of those partners."""
    span = [
        (slice(max(0, -d), n - max(0, d)), slice(max(0, d), n - max(0, -d)))
        for d, n in zip((p, q), shape)
    ]
    return tuple(zip(*span))


@functools.cache
def _kernel() -> cp.RawKernel:
    module = compile_module(KERNEL_PATH.read_text(), 2, "float64")
    return module.get_function("bond_force_kernel")


# -------------------------------- discretization setup -------------------------------
def horizon(m: int) -> list[tuple[int, int]]:
    """The lattice offsets (p, q) of a particle's bonds, 0 < p^2 + q^2 <= `m`^2, p the slower index."""
    if not (isinstance(m, int) and 1 <= m <= 3):
        raise ValueError(f"m is an integer from 1 to 3 (at most 32 bonds), not {m}")
    return [
        (p, q)
        for p in range(-m, m + 1)
        for q in range(-m, m + 1)
        if 0 < p * p + q * q <= m * m
    ]


def intact_bonds(
    solid: cpt.NDArray[cp.bool_], offsets: list[tuple[int, int]]
) -> cpt.NDArray[cp.uint32]:
    """(nx, ny) bits, bit o set where a particle of `solid` has its partner at `offsets[o]` on the lattice and in `solid`."""
    solid = cp.asarray(solid, cp.bool_)
    if solid.ndim != 2:
        raise ValueError(f"solid must be (nx, ny), not {solid.shape}")
    if not 1 <= len(offsets) <= 32:
        raise ValueError(f"1 to 32 bonds fit a particle's bits, not {len(offsets)}")
    bits = cp.zeros(solid.shape, cp.uint32)
    for o, (p, q) in enumerate(offsets):
        a, b = _views(p, q, solid.shape)
        bits[a] |= cp.where(solid[a] & solid[b], cp.uint32(1 << o), cp.uint32(0))
    return bits


# -------------------------------- simulation functions -------------------------------
def define_force(
    u: cpt.NDArray,
    F: cpt.NDArray,
    intact: cpt.NDArray[cp.uint32],
    offsets: list[tuple[int, int]],
    dx: float,
    k: float,
    s0: float,
) -> Callable[[], None]:
    """Closure writing into `F` the bond force density of every particle at the displacements `u`, breaking for good the bonds stretched beyond `s0`.

    Args:
        u: (2, nx, ny) float64 displacements, read at every call.
        F: (2, nx, ny) float64, written at every call: the sum over a particle's intact
            bonds of k s e / |e|, e = xi + eta the deformed bond, s = |e| / |xi| - 1,
            in float32 (s from (|e|^2 - |xi|^2) / ((|e| + |xi|) |xi|), eta rounded from
            the float64 difference of the displacements).
        intact: (nx, ny) bits of `intact_bonds` for `offsets`, cleared in place where a
            bond breaks.
        offsets: the bonds' lattice offsets, as `horizon` returns them.
        dx: lattice spacing.
        k: micromodulus times the volume of a particle.
        s0: critical stretch, `math.inf` for bonds that never break.
    """
    shape = intact.shape
    if intact.dtype != cp.uint32 or intact.ndim != 2 or not intact.flags.c_contiguous:
        raise ValueError(f"intact must be contiguous (nx, ny) uint32, not {shape}")
    for name, a in (("u", u), ("F", F)):
        if a.dtype != cp.float64 or a.shape != (2, *shape) or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be contiguous (2, *{shape}) float64")
    if 2 * intact.size >= 2**31:
        raise ValueError(f"{intact.size} particles overflow the int32 index")
    if not (dx > 0 and math.isfinite(dx) and abs(k) < 3e38 and s0 > 0):
        raise ValueError(f"dx > 0 finite, k float32, s0 > 0, not {dx}, {k}, {s0}")
    # a bit of a partner off the lattice would read past the arrays
    lattice = intact_bonds(cp.ones(shape, cp.bool_), offsets)
    if bool(cp.any(intact & ~lattice)):
        raise ValueError("intact holds bonds to partners off the lattice")

    # per bond the index shift of its partner and xi = (x, y, length), float32
    shift = cp.asarray([p * shape[1] + q for p, q in offsets], cp.int32)
    xi = cp.asarray(
        [
            [p * dx for p, q in offsets],
            [q * dx for p, q in offsets],
            [math.hypot(p, q) * dx for p, q in offsets],
        ],
        cp.float32,
    )
    n, bonds = np.int32(intact.size), np.int32(len(offsets))
    args = (u, intact, F, shift, xi, bonds, n, np.float32(k), np.float32(s0))
    blocks, kernel = (-(-int(n) // THREADS),), _kernel()

    def force_step() -> None:
        kernel(blocks, (THREADS,), args)

    return force_step
