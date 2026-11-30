"""The Galerkin multigrid of a nonsymmetric tangent (`TangentMultigrid`), for GMRES.

Every level is a full stencil of nf x nf blocks (kernels/tangent.cu): level 0 the voxel
tangents of a `NonlinearModel` at u on the voxel corners (at degree p their Galerkin product
I^T K_t I of the multilinear interpolation I of the corners), the coarser ones P^T S P of
multilinear P. The smoother is zebra line Gauss-Seidel along both axes in 2D and plane
Gauss-Seidel along all three in 3D, each plane by one V-cycle of its own operator: a hierarchy
of the planes of one orientation, coarsened within them, smoothed by lines. The coarsest level
of each hierarchy is inverted densely (per plane in a plane hierarchy). At degree p the cycle
of the corners is added to damped block Jacobi of the degree-p tangent (additive two-level).
"""

import functools
import itertools
import math

import numpy as np

from ..core.backend import ON_GPU, cp, cpt
from ..core.graphs import capture
from .multigrid import KERNEL_DIR, Kernels, lattice

COARSEST = 500  # dofs of a level that ends the hierarchy
JACOBI = 0.7  # damping of the block Jacobi of a degree-p tangent
PLANE_COARSEST = 64  # dofs of a plane that end a plane hierarchy
DENSE = 4000  # dofs of a dense block at most


@functools.cache
def _compile_tangent(ndim: int, nf: int) -> Kernels:
    """The kernels of tangent.cu for `ndim` and `nf`, once."""
    masks = (3,) if ndim == 2 else (7, 6, 5, 3)
    names = ["tangent_fixed_kernel", "tangent_dense_kernel"]
    names += ["tangent_invert_kernel", "tangent_jacobi_kernel"]
    for mask in masks:
        kinds = ("residual", "restrict", "prolong", "coarse_free", "galerkin")
        names += [f"tangent_{kind}_{mask}_kernel" for kind in kinds]
        names += [f"tangent_lines_{mask}_{a}_kernel" for a in _axes(mask, ndim)]
    names += [f"tangent_extract_{mask}_kernel" for mask in masks[1:]]
    code = (KERNEL_DIR / "common.cuh").read_text() + (
        KERNEL_DIR / "tangent.cu"
    ).read_text()
    options = ("-std=c++17", f"-DNDIM={ndim}", f"-DNF={nf}")
    return Kernels([(code, options, names, {})], nf)


def _axes(mask: int, ndim: int) -> list[int]:
    return [d for d in range(ndim) if mask >> d & 1]


class _Level:
    """A stencil level: its node lattice, coupled axes, stencil, free bits and vectors."""

    def __init__(
        self,
        shape: tuple[int, ...],
        mask: int,
        nf: int,
        free: cpt.NDArray | None = None,
        b: cpt.NDArray | None = None,
    ) -> None:
        # the lattice, and the planes of a plane level (its uncoupled axis)
        self.shape, self.mask, self.N = shape, mask, math.prod(shape)
        self.lattice = lattice(shape)
        uncoupled = [d for d in range(len(shape)) if not mask >> d & 1]
        self.batch = uncoupled[0] if uncoupled else -1  # the normal axis of planes
        self.blocks = shape[self.batch] if uncoupled else 1  # planes, or the level
        self.block = nf * self.N // self.blocks  # dofs of a plane or of the level

        # the stencil, free bits and vectors
        entries = 3 ** len(_axes(mask, len(shape)))
        self.S = cp.empty(entries * nf * nf * self.N, cp.float32)
        self.free = cp.empty(self.N, cp.uint8) if free is None else free
        self.b = cp.empty(nf * self.N, cp.float32) if b is None else b
        self.x, self.r = (cp.empty(nf * self.N, cp.float32) for _ in range(2))
        self.planes = []  # 3D: a plane hierarchy per normal axis
        self.inverse = None  # of the coarsest level, a transposed block per plane
        self.scatter = None  # of its stencil into the blocks (`_scatter`)


def _hierarchy(
    shape: tuple[int, ...], mask: int, nf: int, free: cpt.NDArray, b: cpt.NDArray
) -> list[_Level]:
    """Levels halving the coupled axes while their voxels are even, down to `COARSEST` dofs (`PLANE_COARSEST` per plane); the coarsest with room for its dense inverse.

    Raises:
        ValueError: where a dense block would exceed `DENSE` dofs.
    """
    levels = [_Level(shape, mask, nf, free, b)]
    while True:
        lv = levels[-1]
        voxels = [lv.shape[d] - 1 for d in _axes(mask, len(shape))]
        limit = COARSEST if lv.batch < 0 else PLANE_COARSEST
        if any(v % 2 or v < 2 for v in voxels) or lv.block <= limit:
            break
        coarse = tuple(
            (n - 1) // 2 + 1 if mask >> d & 1 else n for d, n in enumerate(lv.shape)
        )
        levels.append(_Level(coarse, mask, nf))
    if lv.block > DENSE:
        raise ValueError(
            f"the coarsest level of {shape} nodes keeps blocks of {lv.block} dofs: "
            "use voxels that halve more often"
        )
    lv.inverse = cp.empty((lv.blocks, lv.block, lv.block), cp.float32)
    return levels


class TangentMultigrid:
    """V-cycle `M(r) -> z` of the Galerkin hierarchy of the tangent of `model` last set up by `update`, fp32; one CUDA graph per cycle after the first (on the GPU)."""

    def __init__(self, model) -> None:
        ndim, nf, p = model.ndim, model.nf, model.degree
        self.model, self.ndim, self.nf = model, ndim, nf
        self.module = _compile_tangent(ndim, nf)
        full = 2**ndim - 1
        corners = tuple((n - 1) // p + 1 for n in model.nodes)
        self.levels = _hierarchy(
            corners, full, nf, cp.empty(math.prod(corners), cp.uint8), None
        )
        if ndim == 3:  # a plane hierarchy's right-hand side is the level's residual
            for lv in self.levels[:-1]:
                lv.planes = [
                    _hierarchy(lv.shape, full & ~(1 << a), nf, lv.free, lv.r)
                    for a in range(3)
                ]
        self.W = cp.empty((nf * nf + nf) * self.levels[0].N, cp.float32)  # lines
        self.out = cp.empty(nf * model.N, model.dtype)
        # degree p: the inverse diagonal blocks, the residual and iterate of the nodes
        self.inverse = cp.empty(nf * nf * model.N, cp.float32) if p > 1 else None
        self.b, self.x = (
            cp.empty(nf * model.N, cp.float32) if p > 1 else None for _ in range(2)
        )
        self.graph, self.warm = None, False
        self.stream = cp.cuda.Stream(non_blocking=True)

    def launch(self, name: str, threads: int, *args) -> None:
        """tangent_`name`_kernel over `threads` threads (`Kernels.pointwise`)."""
        self.module.pointwise(f"tangent_{name}", threads, args)

    def update(self, u: cpt.NDArray, *, transpose: bool = False) -> None:
        """The hierarchy of the tangent at `u` (of its transpose with `transpose`), in place."""
        model, fine, p = self.model, self.levels[0], self.model.degree
        mask = (1 << self.nf) - 1

        # level 0: the free bits, the stencil, at degree p the inverse diagonal blocks
        if p == 1:
            cp.bitwise_and(model.free, mask, out=fine.free)
        else:  # the corners free where their vertex nodes are, the inverse blocks
            vertices = model.free.reshape(model.nodes)[
                (slice(None, None, p),) * self.ndim
            ]
            cp.bitwise_and(vertices, mask, out=fine.free.reshape(fine.shape))
            model.diagonal(u, self.inverse, transpose=transpose)
            self.launch("invert", model.N, self.inverse, model.free, np.int64(model.N))
        model.stencil(u, fine.S, transpose=transpose)
        self.launch("fixed", fine.N, fine.S, fine.free, np.int64(fine.N))

        # the plane hierarchies and the coarse levels, their dense coarsest inverses
        for k, lv in enumerate(self.levels):
            for planes in lv.planes:
                self.launch(
                    f"extract_{planes[0].mask}", lv.N, lv.S, planes[0].S, *lv.lattice
                )
                self._galerkin(planes)
                self.dense(planes[-1])
            if k + 1 < len(self.levels):
                self._galerkin(self.levels[k : k + 2])
        self.dense(self.levels[-1])

    def _galerkin(self, levels: list[_Level]) -> None:
        """The free bits and Galerkin stencils of levels[1:] from levels[0]."""
        for fine, coarse in zip(levels, levels[1:]):
            m, args = fine.mask, (fine.free, coarse.free, *fine.lattice)
            self.launch(f"coarse_free_{m}", coarse.N, *args)
            entries = 3 ** len(_axes(m, self.ndim))
            self.launch(f"galerkin_{m}", coarse.N * entries, fine.S, coarse.S, *args)

    def dense(self, lv: _Level) -> None:
        """The inverses of the stencil of `lv` per plane (or whole) into `lv.inverse`, transposed, in fp64; dofs (component, node of the plane)."""
        if lv.scatter is None:  # where each stencil value lands in the dense blocks
            lv.scatter = self._scatter(lv)
        source, target = lv.scatter
        A = cp.zeros(lv.blocks * lv.block * lv.block)
        A[target] = lv.S[source]
        A = A.reshape(lv.blocks, lv.block, lv.block)
        # batched LU for many small planes, one LU for the level (10x faster than batched)
        A = cp.linalg.inv(A) if lv.blocks > 1 else cp.linalg.inv(A[0])[None]
        lv.inverse[...] = A.transpose(0, 2, 1)

    def _scatter(self, lv: _Level) -> tuple[cpt.NDArray, cpt.NDArray]:
        """(stencil index, dense index) of every coupling of `lv` within the grid."""
        nf, N, axes = self.nf, lv.N, _axes(lv.mask, self.ndim)
        n = N // lv.blocks  # nodes per plane

        # the plane and the index within it of every node
        idx = np.indices(lv.shape)
        others = [d for d in range(self.ndim) if d != lv.batch]
        plane = idx[lv.batch] if lv.batch >= 0 else np.zeros(lv.shape, int)
        local = np.ravel_multi_index(
            tuple(idx[d] for d in others), [lv.shape[d] for d in others]
        )

        # every entry: its rows and columns within the grid, block by block
        nodes = np.arange(N).reshape(lv.shape)
        source, target = [], []
        for j, shifts in enumerate(itertools.product((-1, 0, 1), repeat=len(axes))):
            offset = [0] * self.ndim
            for d, o in zip(axes, shifts):
                offset[d] = o
            rows = tuple(
                slice(max(0, -o), m - max(0, o)) for o, m in zip(offset, lv.shape)
            )
            cols = tuple(
                slice(max(0, o), m - max(0, -o)) for o, m in zip(offset, lv.shape)
            )

            # the entry's blocks: stencil index, index in the dense block of its plane
            p, r, c = plane[rows].ravel(), local[rows].ravel(), local[cols].ravel()
            for i, k in itertools.product(range(nf), repeat=2):
                source.append(((j * nf + i) * nf + k) * N + nodes[rows].ravel())
                target.append(((p * nf + i) * n + r) * nf * n + k * n + c)
        return cp.asarray(np.concatenate(source)), cp.asarray(np.concatenate(target))

    def residual(self, lv: _Level, axis: int = 0, parity: int = -1) -> None:
        args = (lv.S, lv.x, lv.b, lv.r, lv.free, *lv.lattice, np.int32(axis))
        self.launch(f"residual_{lv.mask}", lv.N, *args, np.int32(parity))

    def smooth(self, lv: _Level, reverse: bool) -> None:
        """One zebra sweep of lines along each coupled axis (two axes) or of planes normal to each axis (three), backwards with `reverse`."""
        axes = _axes(lv.mask, self.ndim)
        if lv.planes:  # planes normal to each axis, colours by its parity
            steps = [(a, p) for a in axes for p in (0, 1)]
            for a, p in steps[::-1] if reverse else steps:
                self.residual(lv, a, p)
                self.cycle(lv.planes[a], 0)
                lv.x += lv.planes[a][0].x
            return

        # lines along one coupled axis, colours by the other
        steps = [(a, q, c) for a, q in (axes, axes[::-1]) for c in (0, 1)]
        for a, q, c in steps[::-1] if reverse else steps:
            self.residual(lv, q, c)
            lines = (lv.S, lv.r, lv.x, self.W, *lv.lattice, np.int32(q), np.int32(c))
            self.launch(f"lines_{lv.mask}_{a}", lv.N // lv.shape[a], *lines)

    def cycle(self, levels: list[_Level], k: int) -> None:
        """A V-cycle of levels[k:] for levels[k].b into levels[k].x."""
        lv = levels[k]
        if k == len(levels) - 1:
            args = (lv.inverse, lv.b, lv.x, *lv.lattice, np.int32(lv.batch))
            self.launch("dense", lv.b.size, *args)
            return

        # smoothing around the coarse correction
        lv.x.fill(0)
        coarse, args = levels[k + 1], (lv.free, levels[k + 1].free, *lv.lattice)
        self.smooth(lv, False)
        self.residual(lv)
        self.launch(f"restrict_{lv.mask}", coarse.N, lv.r, coarse.b, *args)
        self.cycle(levels, k + 1)
        self.launch(f"prolong_{lv.mask}", lv.N, coarse.x, lv.x, lv.free, *lv.lattice)
        self.smooth(lv, True)

    def two_level(self) -> None:
        """x = JACOBI D^-1 b + I of the corners' cycle for I^T b, b and x of the degree-p nodes."""
        model, fine = self.model, self.levels[0]
        args = (self.b, fine.b, fine.free, *model.lattice)
        model.linear.module.launch("high_restrict", fine.N, args)
        self.cycle(self.levels, 0)
        jacobi = (self.inverse, self.b, self.x, model.free, np.int64(model.N))
        self.launch("jacobi", model.N, *jacobi, np.float32(JACOBI))
        args = (fine.x, self.x, model.free, *model.lattice)
        model.linear.module.launch("high_prolong", model.N, args)

    def __call__(self, r: cpt.NDArray) -> cpt.NDArray:
        """z = M r for `r` zero off the free dofs, in a buffer of the multigrid's (of r's dtype)."""
        cp.cuda.get_current_stream().synchronize()
        degree = self.inverse is not None
        b, x = (self.b, self.x) if degree else (self.levels[0].b, self.levels[0].x)
        cycle = (
            self.two_level if degree else functools.partial(self.cycle, self.levels, 0)
        )
        with self.stream:
            b[...] = r

            # the cycle: eager at the first call, captured at the second
            if self.graph is not None:
                self.graph.launch(self.stream)
            elif ON_GPU and self.warm:
                self.graph = capture(cycle)
                self.graph.launch(self.stream)
            else:
                cycle()
                self.warm = True
            self.out[...] = x
        self.stream.synchronize()
        return self.out
