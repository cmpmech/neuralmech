import itertools
import math

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from .elements import corners
from .materials.conduction import isotropic
from .multigrid import (
    BoxMultigrid,
    compile_kernels,
    lattice,
    stencil_entries,
    stencil_level,
)

_scaled = cp.ElementwiseKernel(
    "float64 r, float32 s",
    "float32 b",
    "b = s != 0.f ? (float)(r / s) : 0.f",
    "stencil_scaled",
)  # a load on the Jacobi-scaled level 0, zero off the free nodes

_unscaled = cp.ElementwiseKernel(
    "float32 x, float32 s",
    "float64 z",
    "z = s != 0.f ? x / (double)s : 0.0",
    "stencil_unscaled",
)  # its iterate back


def forward_offsets(ndim: int) -> list[tuple[int, ...]]:
    """The node offsets of the forward stencil entries, the centre first: (3^ndim + 1) / 2 of them, in the row-major order of {-1, 0, 1}^ndim from the centre on (axis 0 the slowest)."""
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")
    count = 3**ndim
    return [
        tuple(int(o) - 1 for o in np.unravel_index(j, (3,) * ndim))
        for j in range(count // 2, count)
    ]


def _wraps(periodic: tuple[bool, ...] | None, ndim: int) -> tuple[bool, ...]:
    """The validated periodic axes, all False for None."""
    wraps = (False,) * ndim if periodic is None else tuple(map(bool, periodic))
    if len(wraps) != ndim:
        raise ValueError(f"periodic needs one entry per axis, got {periodic}")
    return wraps


def element_entries(
    coefficient: npt.ArrayLike,
    K: npt.NDArray[np.float64],
    *,
    periodic: tuple[bool, ...] | None = None,
) -> cpt.NDArray:
    """The forward stencil entries (`StencilOperator`) of one field on the corners of voxels: the element matrix `K` times the coefficient of each voxel, summed.

    Args:
        coefficient: (voxels per axis) the factor of each voxel, 0 for void.
        K: (2^ndim, 2^ndim) symmetric element matrix of one voxel, its corners in the
            order of `elements.corners`.
        periodic: per axis whether the voxels wrap around: n voxels there have n nodes,
            elsewhere n + 1; None for none.

    Returns:
        (len(forward_offsets(ndim)), *nodes per axis) float64 entries.
    """
    coefficient = cp.asarray(coefficient, cp.float64)
    ndim = coefficient.ndim
    wraps, offsets, corner = (
        _wraps(periodic, ndim),
        forward_offsets(ndim),
        corners(ndim),
    )
    if np.shape(K) != (2**ndim, 2**ndim):
        raise ValueError(f"K must be ({2**ndim}, {2**ndim}), got {np.shape(K)}")
    nodes = tuple(n + 1 - w for n, w in zip(coefficient.shape, wraps))
    out = cp.zeros((len(offsets), *nodes))
    # a voxel's corner pair (a, b) onto the node of corner a, the forward pairs only
    for a, b in itertools.product(range(2**ndim), repeat=2):
        o = tuple(int(c) for c in corner[b] - corner[a])
        if o not in offsets:
            continue
        placed = coefficient
        for d, (c, w) in enumerate(zip(corner[a], wraps)):
            pad = [(c, 1 - c) if e == d else (0, 0) for e in range(ndim)]
            placed = cp.roll(placed, int(c), axis=d) if w else cp.pad(placed, pad)
        out[offsets.index(o)] += K[a, b] * placed
    return out


class StencilOperator:
    """A symmetric operator of a radius-one stencil on a node lattice, one float64 field per
    node, preconditioned by a V-cycle of the box multigrid whose finest level it is.

    Entry k of node n couples it with node n + o_k, o_k the k-th of `forward_offsets` (o_0
    the node itself); the backward couplings are the neighbours' forward entries, so A is
    symmetric by construction. Along a periodic axis the lattice wraps around (at least 3
    nodes); elsewhere entries towards nodes beyond the lattice are ignored.
    Nodes with a zero diagonal lie outside the operator (their rows and columns zero, their
    preconditioned values zero); A must be positive definite on the others. The multigrid
    reads an fp32 copy of the entries and cycles in fp32.
    """

    def __init__(
        self,
        entries: npt.ArrayLike,
        *,
        periodic: tuple[bool, ...] | None = None,
        coarsest_dofs: int = 200,
    ) -> None:
        """The operator of `entries`, (len(forward_offsets(ndim)), *nodes per axis) float64, its axes `periodic` (None for none), and its hierarchy."""
        entries = cp.asarray(entries)
        ndim = entries.ndim - 1
        if ndim not in (2, 3) or len(entries) != (3**ndim + 1) // 2:
            raise ValueError(
                f"entries must be ((3^ndim + 1) / 2, *nodes) in 2D or 3D, got {entries.shape}"
            )
        self.shape, self.ndim = entries.shape[1:], ndim
        self.periodic = _wraps(periodic, ndim)
        if any(w and n < 3 for w, n in zip(self.periodic, self.shape)):
            raise ValueError(f"a periodic axis needs 3 nodes, got {self.shape}")

        # the lattice, the kernels of its periodic axes, the entries and the hierarchy
        self.N = math.prod(self.shape)
        self.lattice = lattice(self.shape)
        self.entries = cp.empty(entries.shape, cp.float64)
        mask = sum(w << d for d, w in enumerate(self.periodic))
        self.module = compile_kernels(ndim, isotropic(ndim), periodic=mask)
        # the fp32 copy of the multigrid, its entries of 32 nodes together (`grouped`)
        self.S = cp.empty(stencil_entries(ndim, 1, self.N), cp.float32)
        self._store(entries)
        fine = stencil_level(self.S, self.shape, 1)
        self.multigrid = BoxMultigrid(self.module, fine, coarsest_dofs)
        self.z = cp.empty(self.shape, cp.float64)

    def _store(self, entries: cpt.NDArray) -> None:
        """The validated `entries` and their fp32 copy in the multigrid's layout, in place."""
        if entries.shape != self.entries.shape:
            raise ValueError(
                f"entries have shape {entries.shape}, expected {self.entries.shape}"
            )
        if not bool(cp.isfinite(entries).all()):
            raise ValueError("entries must be finite")
        self.entries[...] = entries
        count, groups = len(entries), -(-self.N // 32)
        grouped = self.S.reshape(groups, count, 32)
        flat = self.entries.reshape(count, self.N)
        whole = self.N // 32 * 32  # the nodes of full groups; the padding is never read
        grouped[: self.N // 32] = (
            flat[:, :whole].reshape(count, -1, 32).transpose(1, 0, 2)
        )
        if whole < self.N:
            grouped[-1, :, : self.N - whole] = flat[:, whole:]

    def update(self, entries: npt.ArrayLike) -> None:
        """New `entries` of the shape of construction, and the hierarchy after them."""
        self._store(cp.asarray(entries))
        self.multigrid.setup()

    def apply(self, x: cpt.NDArray, out: cpt.NDArray) -> float:
        """out = A x for float64 `x` and `out` of the lattice's shape (or flat); returns x . out."""
        for name, v in (("x", x), ("out", out)):
            if v.dtype != cp.float64 or v.size != self.N or not v.flags.c_contiguous:
                raise ValueError(f"{name} must be contiguous float64 of {self.N} nodes")
        args = (self.entries, x, out, *self.lattice)
        self.module.launch("operator_apply", self.N, args)
        return float(cp.vdot(x, out))

    def precondition(self, r: cpt.NDArray) -> cpt.NDArray:
        """One V-cycle for A z = `r` (float64, zero off the operator's nodes): z near A^-1 r in a buffer of the lattice's shape that the next call reuses."""
        if r.dtype != cp.float64 or r.size != self.N:
            raise ValueError(f"r must be float64 of {self.N} nodes")
        fine = self.multigrid.levels[0]
        b = fine.vectors["b"]
        _scaled(r.reshape(-1), fine.scale, b)
        x = self.multigrid.cycle(b)
        _unscaled(x, fine.scale, self.z.reshape(-1))
        return self.z
