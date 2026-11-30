"""Box multigrid below a voxel discretization or a stencil.

Level 0 is the discretization itself (`voxel`: one bilinear/trilinear element per voxel,
its coefficients applied matrix-free; or a stored `stencil`, `stencil.StencilOperator`).
Every coarser level (`stencil`) stores the Galerkin stencil P^T A P of the box transfers P,
computed per component from the rows of the finer operator. `setup` rebuilds everything
in place, so a CUDA graph captured around `cycle` stays valid across updates. The fp32
stencils of the levels between the first and the coarsest are read by the setup only and
share a workspace with the vectors of the solve.
"""

import contextlib
import functools
import math
import os
import re
import warnings
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import ON_GPU, cp, cpt
from ..core.lattice import compile_parallel
from .elements import (
    Material,
    basis,
    gradient_flux,
    interpolation,
    stiffness,
)
from .elements import mass as unit_mass

KERNEL_DIR = Path(__file__).parent / "kernels"
# CUVOX_FAST_COMPILE: NVRTC's fast-compile mode (12.9 on), for the tests: 5x less compile time
FAST = (
    ("--Ofast-compile=mid",)
    if ON_GPU
    and os.environ.get("CUVOX_FAST_COMPILE")
    and cp.cuda.nvrtc.getVersion() >= (12, 9)
    else ()
)
if ON_GPU and os.environ.get("CUVOX_FAST_COMPILE") and not FAST:
    warnings.warn(
        f"CUVOX_FAST_COMPILE needs NVRTC 12.9 or later, got {cp.cuda.nvrtc.getVersion()}: "
        "the kernels compile at full optimization"
    )
# a transfer.cu program of setup kernels alone: NVRTC's mildest fast-compile mode (12.9 on)
SETUP_FAST = (
    ("--Ofast-compile=min",) if ON_GPU and cp.cuda.nvrtc.getVersion() >= (12, 9) else ()
)
SETUP_KERNELS = ("box_weights_", "galerkin_", "robin_restrict_")  # their name prefixes
# start another program of their file: the heaviest sections compile beside the rest
SPLIT = {
    "galerkin_cells_kernel",
    "galerkin_mass_kernel",
    "galerkin_stencil_kernel",
    "fine_smooth_residual16_kernel",
}
# files compiled behind the helpers of another: the Helmholtz voxel march and elements
BEHIND = {"helmholtz_fine.cu": "fine.cu", "helmholtz_high.cu": "generic.cu"}
THREADS = 256
BOUND_FACTOR = 1.3  # smoother bound over the largest Ritz value of the Lanczos steps
SIDE_BLOCKS = 128  # grid of the Lanczos kernels, beside the Galerkin products
FMG_CYCLE_DOFS = 2**20  # levels with fewer smooth in full multigrid, without a cycle
LABEL_FRONT = 1280  # before labels: a material byte per label, then 256 fp32 values
GALERKIN_ROWS = 1024  # rows per multiprocessor below which a product goes by entry
POINTWISE_BLOCKS = (
    2048  # grid of the pointwise and reducing stencil kernels, which loop over it
)
RED_COUNTER, RED_PARTIAL = 15, 16  # layout of a reduction buffer, as in common.cuh
NULL = np.uint64(0)
# level-1 H over its S (`BoxMultigrid`): None when its own H would not fit, or forced
INPLACE = None
CUTOFF = 1e-6  # relative eigenvalue of the coarsest level below which fp32 data carries no information
MARCH_Y = {2: 8, 3: 16}  # warps per block (2D), rows per block (3D)
DEGREES = (2, 1, 2)  # Chebyshev degrees on level 0, level 1 and below
HIGH_THREADS = 128  # of a degree-p column march block at most, within warps (2D)
HIGH_THREADS_ACROSS = 800  # across warps; more spill registers or lose to their halo
ELEMENT_ROWS = 8  # warps of a block of the 3D marches at p = 2, 3, an element row each


# ---------------------------------- launch geometry ----------------------------------
def high_threads(ndim: int, nf: int, p: int, tiles: tuple[int, ...]) -> int:
    """Threads of a degree-p march block of `tiles` element columns per lateral axis: in 3D a warp per element row at p = 2, 3, else a thread per node column of an element, whole elements per warp in 2D."""
    if ndim == 3 and p in (2, 3):
        return 32 * (tiles[0] + 1)
    columns, slots = (p + 1) ** (ndim - 1), math.prod(t + 1 for t in tiles)
    if ndim == 2 and columns <= 32:
        return 32 * -(-slots // (32 // columns))
    return 32 * -(-slots * columns // 32)


def high_tiles(ndim: int, nf: int, p: int) -> tuple[int, ...]:
    """Element columns per lateral axis of a degree-p march block (high.cu TILE1, TILE2): a warp along axis 2 at p = 2, 3 in 3D (at p = 3 a thread per scalar element, four per elastic one), 2 x 4 at p = 6 in 3D, else the largest square tile."""
    if ndim == 3 and p in (2, 3):
        return ELEMENT_ROWS - 1, 31 if p == 2 or nf == 1 else 7
    if ndim == 3 and p == 6:
        return 2, 4
    most = HIGH_THREADS if ndim == 2 and p < 32 else HIGH_THREADS_ACROSS
    tile = 1
    while high_threads(ndim, nf, p, (tile + 1,) * (ndim - 1)) <= most:
        tile += 1
    return (tile,) * (ndim - 1)


# ----------------------------------- kernel tables -----------------------------------
def _parity_classes(
    nf: int, p: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """The dofs of a degree-p 3D element of `nf` components sorted by parity class (a displacement flips its own axis), the starts of the 8 classes, and the inverse of the parity transform (per axis the sums and differences of nodes k and p - k)."""
    nq = p + 1
    T1 = np.zeros((nq, nq))
    for k in range(p // 2 + 1):  # rows k (sum) and p - k (difference)
        T1[k, [k, p - k]] = 1.0
        T1[p - k, [k, p - k]] = [1.0, -1.0] if 2 * k < p else 1.0
    Ti = np.linalg.inv(np.kron(np.kron(np.kron(T1, T1), T1), np.eye(nf)))

    # the class of every dof: per axis its parity, flipped for a displacement along it
    dof = np.arange(nq**3 * nf)
    node = dof // nf
    f = dof % nf if nf == 3 else np.full(dof.size, -1)
    axes = (node // nq**2, node // nq % nq, node % nq)
    classes = sum(
        ((2 * axes[d] > p) ^ (f == d)).astype(int) << (2 - d) for d in range(3)
    )
    order = np.argsort(classes, kind="stable")
    return order, np.searchsorted(classes[order], np.arange(9)), Ti


def _class_blocks(
    A: npt.NDArray[np.float64], order: npt.NDArray[np.int64], start: npt.NDArray
) -> list[npt.NDArray[np.float64]]:
    """The diagonal class blocks of `A` in the parity basis (`_parity_classes`); nothing may couple two classes."""
    blocks = [A[np.ix_(order[a:b], order[a:b])] for a, b in zip(start, start[1:])]
    rest = A.copy()
    for a, b in zip(start, start[1:]):
        rest[np.ix_(order[a:b], order[a:b])] = 0
    if np.abs(rest).max() > 1e-12 * np.abs(A).max():
        raise ValueError("the parity classes do not block the element matrix")
    return blocks


def _parity_tables(material: Material, p: int) -> str:
    """The degree-p 3D element stiffness in the parity basis of its nodes (per axis the sums and differences of nodes k and p - k), 8 diagonal blocks: their dofs CLS from CSTART on, the blocks row-major at KOFF in KT."""
    order, start, Ti = _parity_classes(material.nf, p)
    blocks = _class_blocks(Ti.T @ stiffness(3, material, p) @ Ti, order, start)
    offsets = np.cumsum([0] + [b.size for b in blocks])
    return (
        _table("KT", np.concatenate([b.ravel() for b in blocks]), constant=False)
        + _int_table("CLS", order)
        + _int_table("CSTART", start)
        + _int_table("KOFF", offsets[:-1])
    )


def _parity_mass_table(nf: int, p: int) -> str:
    """The degree-p 3D element mass of `nf` components in the parity basis, blocked as the stiffness of `_parity_tables`: MT at KOFF."""
    order, start, Ti = _parity_classes(nf, p)
    M = np.kron(unit_mass(3, p), np.eye(nf))
    blocks = _class_blocks(Ti.T @ M @ Ti, order, start)
    return _table("MT", np.concatenate([b.ravel() for b in blocks]), constant=False)


def _quad_tables(material: Material) -> str:
    """The p = 3 3D element stiffness in the parity basis of nodes k and 3 - k per axis, 8 blocks of 24 dofs: KT[c][(k0 * 4 + t) * 3 + f][m * 6 + k0' * 3 + f'] couples the pairs (k0, t) and (k0', t ^ m) of class c, t = 2 k1 + k2."""
    K = stiffness(3, material, 3)
    # rows 2 k + sign
    T1 = np.array([[1.0, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]])
    Ti = np.linalg.inv(np.kron(np.kron(np.kron(T1, T1), T1), np.eye(3)))
    Kt = Ti.T @ K @ Ti

    def dof(c, k0, t, f):  # of class c at the pairs (k0, t)
        k = (k0, t // 2, t % 2)
        j = [2 * k[d] + (((c >> (2 - d)) & 1) ^ (f == d)) for d in range(3)]
        return ((j[0] * 4 + j[1]) * 4 + j[2]) * 3 + f

    rows = [(k0, t, f) for k0 in range(2) for t in range(4) for f in range(3)]

    def cols(t):  # of a row of pair t
        return [(k0, t ^ m, f) for m in range(4) for k0 in range(2) for f in range(3)]

    KT = np.array(
        [
            [[Kt[dof(c, *r), dof(c, *q)] for q in cols(r[1])] for r in rows]
            for c in range(8)
        ]
    )
    if abs(np.abs(KT).sum() - np.abs(Kt).sum()) > 1e-12 * np.abs(Kt).sum():
        raise ValueError("the parity classes do not block the element stiffness")
    return _table("KT", KT)


def _quad_mass_table() -> str:
    """The degree-3 1D mass in the parity basis of nodes k and 3 - k: MQ[s][k][k'] couples the pairs k and k' of parity s (0 the sums, 1 the differences)."""
    T1 = np.array([[1.0, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]])
    Ti = np.linalg.inv(T1)
    M = Ti.T @ unit_mass(1, 3) @ Ti  # rows 2 k + s
    if np.abs(M[0::2, 1::2]).max() > 1e-12 * np.abs(M).max():
        raise ValueError("the parities do not block the element mass")
    return _table("MQ", [M[s::2, s::2] for s in (0, 1)], constant=False)


def _int_table(name: str, values: npt.ArrayLike) -> str:
    return f"constexpr int {name}[{np.size(values)}] = {{{', '.join(map(str, np.ravel(values)))}}};\n"


def _table(name: str, values: npt.ArrayLike, constant: bool = True) -> str:
    entries = ", ".join(f"{v:.9e}f" for v in np.ravel(values))
    return f"{'__constant__' if constant else 'constexpr'} float {name}[{np.size(values)}] = {{{entries}}};\n"


def _declared(name: str, values: npt.NDArray[np.float32]) -> str:
    """A `__constant__` fp32 table of the size of `values`, which `Kernels` writes."""
    return f"__constant__ float {name}[{values.size}];\n"


def _walsh_fp64(KW: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """`KW` with the entries below 1e-12 of its largest, rounding of zeros, set to zero."""
    return np.where(np.abs(KW) < 1e-12 * np.abs(KW).max(), 0.0, KW)


def _double_table(name: str, values: npt.ArrayLike) -> str:
    entries = ", ".join(f"{v:.17e}" for v in np.ravel(values))
    return f"constexpr double {name}[{np.size(values)}] = {{{entries}}};\n"


def _fp32_above(K: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
    """fp32 values of `K` with K32 - K positive semidefinite: the diagonal rounded up by the rounding of its row (Gershgorin)."""
    K32 = K.astype(np.float32)
    rounding = np.abs(K32 - K)
    np.fill_diagonal(rounding, 0)
    need = K.diagonal() + rounding.sum(axis=1)
    diagonal = need.astype(np.float32)
    up = diagonal < need
    diagonal[up] = np.nextafter(diagonal[up], np.float32(np.inf))
    np.fill_diagonal(K32, diagonal)
    return K32


# --------------------------------- kernel compilation --------------------------------
class Kernels:
    """The kernels of one configuration: the `// ---` sections of a file grouped into a few programs split before `SPLIT`, compiled in parallel at once and shared between configurations."""

    def __init__(
        self,
        programs: list,
        nf: int,
        robin: bool = False,
        pml: bool = False,
        mass: bool = False,
        stiffness: npt.NDArray[np.float64] | None = None,
        periodic: int = 0,
    ) -> None:
        self.nf = nf  # components per node
        self.stiffness = (
            stiffness  # the unit stiffness of generic.cu's KW table, at p = 1
        )
        self.robin = robin  # Robin coefficients behind level 0's free bits
        self.pml = pml  # Helmholtz: the stretch of a PML behind the voxel masses
        self.mass = mass  # the voxel masses behind the voxel coefficients
        self.periodic = periodic  # bit d: axis d wraps around (stencil levels)

        # a program per group of sections, compiled at once and shared between configurations
        self.programs = {}
        self.uploads = {}  # a program's __constant__ tables of this configuration
        for code, options, names, uploads in programs:
            built = compile_parallel(code, options)
            if uploads:
                self.uploads[built] = (code, options, uploads)
            for name in names:
                if name in self.programs:  # a later file would replace it silently
                    raise ValueError(f"{name} is defined in two kernel files")
                self.programs[name] = built
        self.functions = {}  # a launch looks its kernel up here: the setup of small grids is host-bound
        self.modules = {}  # the modules of the programs with uploads, this configuration's own

    def get_function(self, name: str) -> "cp.RawKernel | cp.cuda.function.Function":
        if name not in self.functions:
            module = self._module(self.programs[name])
            self.functions[name] = module.get_function(name)
        return self.functions[name]

    def _module(
        self, built: Future[cp.RawModule]
    ) -> "cp.RawModule | cp.cuda.function.Module":
        """The compiled program `built`; with uploads a copy of its own (from CuPy's disk cache, or the host's library loaded privately), its tables written (one source shares one module)."""
        if built not in self.uploads:
            return built.result()
        if built not in self.modules:
            built.result()  # compiled, so the copy loads from the disk cache
            code, options, uploads = self.uploads[built]
            if ON_GPU:  # CuPy's private loader: no backend name
                from cupy._core.core import compile_with_cache

                module = compile_with_cache(code, options, prepend_cupy_headers=False)
                for table, values in uploads.items():
                    to = module.get_global_var(table)
                    cp.cuda.runtime.memcpy(
                        to,
                        values.ctypes.data,
                        values.nbytes,
                        cp.cuda.runtime.memcpyHostToDevice,
                    )
                cp.cuda.Stream.null.synchronize()  # before a kernel of any stream reads them
            else:  # the tables in the memory of the library's copy
                module = cp.RawModule.private(code, options)
                for table, values in uploads.items():
                    memory = module.get_global(table)  # writable
                    np.frombuffer(memory, np.float32)[...] = values.ravel()
            self.modules[built] = module
        return self.modules[built]

    def launch(
        self,
        name: str,
        threads: int,
        args: tuple[cpt.NDArray | np.generic, ...],
        y: int = 1,
    ) -> None:
        """`name`_kernel on `threads` threads, `y` blocks deep."""
        blocks = (threads + THREADS - 1) // THREADS
        self.get_function(f"{name}_kernel")((blocks, y), (THREADS,), args)

    def pointwise(
        self,
        name: str,
        n: int,
        args: tuple[cpt.NDArray | np.generic, ...],
        *,
        cap: int = POINTWISE_BLOCKS,
    ) -> None:
        """`name`_kernel over `n` entries on at most `cap` blocks, which loop over them."""
        blocks = min(cap, (n + THREADS - 1) // THREADS)
        self.get_function(f"{name}_kernel")((blocks,), (THREADS,), args)

    def march(
        self,
        name: str,
        shape: tuple[int, ...],
        args: tuple[cpt.NDArray | np.generic, ...],
        steps: int = 1,
    ) -> None:
        """A voxel march over a node lattice of `shape`, `steps` per pass, a block over 32 node planes, fewer while a multiprocessor would get less than two blocks."""
        n, y, x = shape, MARCH_Y[len(shape)], 32 - 2 * steps
        columns = (n[-1] + x - 1) // x
        if len(shape) == 3:
            columns *= (n[1] + y - 2 * steps - 1) // (y - 2 * steps)
        else:
            columns = (columns + y - 1) // y
        planes = 32
        while planes > 8 and columns * -(-n[0] // planes) < 2 * multiprocessors():
            planes //= 2
        blocks = columns * -(-n[0] // planes)
        args = (*args, np.int32(planes))
        self.get_function(f"{name}_kernel")((blocks,), (32, y), args)


@functools.cache
def compile_kernels(
    ndim: int,
    material: Material,
    labels: bool = False,
    p: int = 1,
    q: int = 1,
    helmholtz: bool = False,
    robin: bool = False,
    pml: bool = False,
    mass: bool = False,
    periodic: int = 0,
    others: tuple[Material, ...] = (),
) -> Kernels:
    """All kernels of a grid of unit voxels with unit modulus, once per configuration; the cycle reads fp16 coarse stencils in 3D, fp32 in 2D.

    Args:
        ndim: 2 or 3.
        material: the physics of a unit coefficient (`elements.Material`).
        labels: voxel coefficients as uint8 labels behind their table of 256 fp32
            coefficients, else fp32.
        p: element degree; above 1 the degree-p kernels of high.cu join the voxel ones;
            the generic kernels of generic.cu are of this degree.
        q: degree of the coarse level of the degree-p level; above 1 the transfers of
            degree.cu between them join.
        helmholtz: the complex levels of helmholtz_fine.cu and helmholtz_stencil.cu and
            krylov.cu's BiCGStab join (`material.nf` components); with p > 1 the
            degree-p elements of helmholtz_high.cu instead of high.cu.
        robin: the Robin term of the top level and the voxels (`robin_of` in common.cuh).
        pml: Helmholtz of a scalar field: the element stiffness per axis, stretched by a
            perfectly matched layer (`pml_of` in common.cuh).
        mass: the mass term of an SPD model, fp32 masses behind the voxel coefficients
            (`mass_of` in common.cuh): in the voxel march and, at p > 1, in the degree-p
            marches.
        periodic: bit d for an axis d whose nodes wrap around, in the stencil levels and
            their transfers (stencil.cu, transfer.cu); level 0 a stored stencil.
        others: the further materials of labels that name one (`labels_with_table`):
            material k + 1 of the voxels whose label has material k + 1, `material`
            those of 0; one unit stiffness each in the voxel, transfer and generic
            kernels (MATERIALS), at p = 1 only.
    """
    if others and not (labels and p == 1 and not (helmholtz or pml or periodic)):
        raise ValueError(
            "further materials need labels at p = 1, without helmholtz, pml or periodic axes"
        )
    for other in others:
        if other.nf != material.nf or len(other.C) != len(material.C):
            raise ValueError(f"materials must share nf and strains, got {other}")
    K, nf = stiffness(ndim, material, 1), material.nf
    n = 2**ndim
    H = np.kron(
        [[(-1) ** bin(m & c).count("1") for c in range(n)] for m in range(n)],
        np.eye(nf),
    )

    def walsh(K: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        KH = H @ K @ H / n**2
        KH[np.abs(KH) < 1e-9 * np.abs(KH).max()] = 0
        return KH

    # above K: its nearest fp32 values give rigid modes negative energy in every voxel
    uploads = {"KEC": _fp32_above(K)}

    # the tables and defines a file reads, the heaviest file first (the pool keeps the order)
    tables = {
        # its values written by `Kernels`: one program for all materials
        "transfer.cu": _declared("KEC", uploads["KEC"]),
        "fine.cu": _table("KE", K, constant=False)
        + _table("KH", walsh(K), constant=False)
        + f"#define KDIAG {K.diagonal().max():.9e}f\n",
        "stencil.cu": "",
        "krylov.cu": "",
        # K in the Walsh basis in fp64, its zeros to 1e-12 dropped (`voxel_apply64`)
        "generic.cu": _double_table("KW", _walsh_fp64(H @ K @ H / n**2)) * (p == 1),
    }
    if (
        others
    ):  # a unit stiffness per material in turn, the largest diagonal entry overall
        Ks = [K, *(stiffness(ndim, other, 1) for other in others)]
        diagonals = [Ki.diagonal().max() for Ki in Ks]
        uploads["KEC"] = np.ravel([_fp32_above(Ki) for Ki in Ks])
        tables["transfer.cu"] = _declared("KEC", uploads["KEC"])
        tables["fine.cu"] = (
            _table("KE", Ks, constant=False)
            + _table("KH", [walsh(Ki) for Ki in Ks], constant=False)
            + _table("KDIAGS", diagonals, constant=False)
            + f"#define KDIAG {max(diagonals):.9e}f\n"
        )
        tables["generic.cu"] = ""

    # the voxel mass, diagonal in the Walsh basis of the corners
    if mass:
        if helmholtz:
            raise ValueError("a mass term needs an SPD model, got helmholtz")
        M = np.kron(unit_mass(ndim, 1), np.eye(nf))
        MW = H @ M @ H / n**2
        if not np.allclose(MW, np.diag(MW.diagonal())):
            raise ValueError(
                "a mass term needs a voxel mass diagonal in the Walsh basis"
            )
        tables["fine.cu"] += (
            _table("MW", MW.diagonal()[::nf], constant=False)
            + f"#define MDIAG {M[0, 0]:.9e}f\n"
        )
        tables["transfer.cu"] += _table("MEC", M)

    # the -D flags of the optional terms, and the degree-p and degree-q tables
    label = ("-DLABELS",) if labels else ()  # the files that read voxel coefficients
    label += (f"-DMATERIALS={1 + len(others)}",) if others else ()
    rob = ("-DROBIN",) if robin else ()
    mass_term = ("-DMASS",) if mass else ()
    stretch = ("-DPML",) if pml else ()
    wraps = (f"-DPERIODIC={periodic}",) if periodic else ()

    # the degree-p level, the heaviest
    if p > 1 and not helmholtz:
        b = basis(p)
        elements, quads = (
            ndim == 3 and (p == 2 or nf == 1 and p == 3),
            ndim == 3 and nf == 3 and p == 3,
        )
        diagonal = (
            stiffness(ndim, material, p).diagonal().reshape((p + 1,) * ndim + (nf,))
        )
        tables = {
            "high.cu": _table("PHI", b.values, constant=False)
            + _table("DPHI", b.derivatives, constant=False)
            + _table("WQ", b.weights, constant=False)
            + _table("RD", 1 / diagonal[(slice(p),) * ndim], constant=False)
            + _table("GLL", b.nodes, constant=False)
            + _table("WN", b.weights @ b.values, constant=False)
            + _table("CG", gradient_flux(material, ndim), constant=False)
            + (_parity_tables(material, p) if elements else "")
            + (_quad_tables(material) if quads else ""),
            **tables,
        }
        if mass:  # the element mass: its diagonal, the first moments of the basis
            M = unit_mass(ndim, p).diagonal().reshape((p + 1,) * ndim)
            tables["high.cu"] += (
                _table("MD", M[(slice(p),) * ndim], constant=False)
                + _table("XN", unit_mass(1, p) @ b.nodes, constant=False)
                + (_parity_mass_table(nf, p) if elements else "")
                + (_quad_mass_table() if quads else "")
            )
    if q > 1:
        tables["degree.cu"] = _table("IQ", interpolation(p, q), constant=False)

    # the complex levels of Helmholtz
    if helmholtz:  # two uncoupled parts of K, coupled by the complex mass
        M, H2 = unit_mass(ndim, 1), np.kron(H, np.eye(2))
        MW = H[::nf, ::nf] @ M @ H[::nf, ::nf] / n**2
        if not np.allclose(MW, np.diag(MW.diagonal())):
            raise ValueError("helmholtz needs a voxel mass diagonal in the Walsh basis")
        # dof (corner, part, component) of a complex field, as the planes
        corner, part, component = np.indices((n, 2, nf)).reshape(3, -1)
        planes = 2 * (nf * corner + component) + part
        KC = np.kron(K, np.eye(2))[np.ix_(planes, planes)]
        tables["transfer.cu"] += _table("MEC", np.kron(M, np.eye(nf)))
        tables["helmholtz_stencil.cu"] = ""
        tables["helmholtz_fine.cu"] = (
            _table("KE", KC, constant=False)
            + _table("KH", H2 @ KC @ H2 / n**2, constant=False)
            + _table("MW", MW.diagonal(), constant=False)
            + _table("ME", M, constant=False)
            + f"#define KDIAG {K.diagonal().max():.9e}f\n#define MDIAG {M[0, 0]:.9e}f\n"
        )

    # with a PML the stiffness per axis
    if pml:  # the stiffness per axis d, a field gradient along d alone
        C = np.array(material.C)
        if not (helmholtz and nf == 1 and np.allclose(C, np.diag(C.diagonal()))):
            raise ValueError(
                f"pml needs helmholtz of a scalar field, diagonal C, got {material}"
            )
        axes = [
            material._replace(C=tuple(map(tuple, np.diag(np.eye(ndim)[d] * C[d, d]))))
            for d in range(ndim)
        ]
        KD = np.array([stiffness(ndim, axis, 1) for axis in axes])
        HD = H @ KD @ H / n**2
        if not np.allclose(HD, HD.diagonal(axis1=1, axis2=2)[:, :, None] * np.eye(n)):
            raise ValueError(
                "pml needs a voxel stiffness per axis diagonal in the Walsh basis"
            )
        tables["helmholtz_fine.cu"] += (
            _table("KHD", HD.diagonal(axis1=1, axis2=2), constant=False)
            + _table("KDD", KD[:, 0, 0], constant=False)
            + _table("KED", KD, constant=False)
        )
        uploads["KECD"] = KD.astype(np.float32)
        tables["transfer.cu"] += _declared("KECD", uploads["KECD"])

    # degree-p Helmholtz elements
    if helmholtz and p > 1:  # degree-p voxels, an element per thread
        if ndim == 3 and p > (3 if nf == 1 and not pml else 2):
            raise ValueError(
                f"helmholtz in 3D needs p <= 3, p <= 2 of {nf} components or with a pml, got {p}"
            )
        # the element stiffness, with a PML per axis, and the mass per component
        tables["helmholtz_high.cu"] = (
            _table("KPD", [stiffness(ndim, axis, p) for axis in axes])
            if pml
            else _table("KP", stiffness(ndim, material, p))
        ) + (
            _table("MP", unit_mass(ndim, p))
            + _table("IL", interpolation(p, 1), constant=False)
        )

    # the -D flags per file
    defines = {
        "generic.cu": (f"-DPDEG={p}", *label),
        "helmholtz_high.cu": (f"-DPDEG={p}", *label, *stretch),
        "degree.cu": (f"-DPDEG={p}", f"-DQDEG={q}"),
        "high.cu": (
            f"-DPDEG={p}",
            *(f"-DTILE{d + 1}={t}" for d, t in enumerate(high_tiles(ndim, nf, p))),
            *label,
            *rob,
            *mass_term,
        ),
        "transfer.cu": (
            *label,
            *("-DHELMHOLTZ",) * helmholtz,
            *rob,
            *stretch,
            *mass_term,
            *wraps,
        ),
        "fine.cu": (f"-DMARCH_Y={MARCH_Y[ndim]}", *label, *rob, *mass_term),
        "helmholtz_fine.cu": (f"-DMARCH_Y={MARCH_Y[ndim]}", *label, *rob, *stretch),
        "helmholtz_stencil.cu": stretch,
        "krylov.cu": ("-DHELMHOLTZ",) * helmholtz,
        "stencil.cu": (f"-DSTENCIL_T={'__half' if ndim == 3 else 'float'}", *wraps),
    }
    # a program per part of each file, behind common.cuh, its tables and its helpers
    common = (KERNEL_DIR / "common.cuh").read_text()
    programs = []
    for name, table in tables.items():
        helpers, kernels = (KERNEL_DIR / name).read_text().split('extern "C" {')
        if name in BEHIND:  # the helpers of the file it builds on first
            behind = (KERNEL_DIR / BEHIND[name]).read_text()
            helpers = behind.split('extern "C" {')[0] + helpers
        # the planes of a complex field
        fields = 2 * nf if name == "helmholtz_fine.cu" else nf
        options = (
            "-std=c++20",
            f"-DNDIM={ndim}",
            f"-DNF={fields}",
            *defines.get(name, ()),
        )
        kernels = kernels.rstrip().removesuffix("}")  # the end of the extern block
        # its sections in groups, a new one at each SPLIT kernel
        groups, part = {}, 0
        for section in re.split(r"\n(?=// -{10,})", kernels):
            names = re.findall(r"(\w+_kernel)\s*\(", section)
            if names:
                part += bool(SPLIT.intersection(names))
                group = groups.setdefault(part, ([], []))
                group[0].append(section)
                group[1].extend(names)
        for sections, names in groups.values():
            # the headers first: NVRTC precompiles them once for all programs
            code = (
                common + table + helpers + 'extern "C" {' + "".join(sections) + "\n}\n"
            )
            setup = name == "transfer.cu" and all(
                n.startswith(SETUP_KERNELS) for n in names
            )
            fast = FAST or SETUP_FAST * setup
            programs.append(
                (code, options + fast, names, uploads if name == "transfer.cu" else {})
            )
    stored = K if p == 1 and not others else None
    return Kernels(programs, material.nf, robin, pml, mass, stored, periodic)


def view_at(
    a: cpt.NDArray, offset: int, shape: int | tuple[int, ...], dtype: npt.DTypeLike
) -> cpt.NDArray:
    """The `shape` entries of `dtype` at byte `offset` from the first entry of `a`, in the allocation of `a`."""
    if ON_GPU:
        return cp.ndarray(shape, dtype, memptr=a.data + offset)
    base = a if a.base is None else a.base  # numpy's views hold the owner of the memory
    start = a.ctypes.data - base.ctypes.data + offset
    return np.ndarray(shape, dtype, buffer=base, offset=start)


def with_robin(
    bits: cpt.NDArray[cp.uint8], robin: npt.ArrayLike, nf: int
) -> cpt.NDArray[cp.uint8]:
    """The node `bits` at the front of one allocation, the validated fp32 `robin` 16-byte aligned behind them."""
    robin = cp.asarray(robin, cp.float32)
    N = bits.size
    if robin.size != nf * N:
        raise ValueError(
            f"robin has shape {robin.shape}, expected {nf} values per node"
        )
    if not bool((cp.isfinite(robin) & (robin >= 0)).all()):
        raise ValueError("robin must be finite and >= 0")
    behind = -(-N // 16) * 16
    out = cp.empty(behind + 4 * robin.size, cp.uint8)
    out[:N] = bits
    out[behind:].view(cp.float32)[:] = robin.ravel()
    return out[:N]


def robin_behind(bits: cpt.NDArray[cp.uint8], nf: int) -> cpt.NDArray:
    """The (nf * N) fp32 Robin coefficients behind the N node `bits` of `with_robin`."""
    behind = -(-bits.size // 16) * 16
    return view_at(bits, behind, nf * bits.size, cp.float32)


def with_mass(coeff: cpt.NDArray, mass: cpt.NDArray) -> cpt.NDArray:
    """`coeff` (fp32, or labels behind their `LABEL_FRONT` bytes of tables) copied into one allocation, the fp32 `mass` of every voxel 16-byte aligned behind it; returns the copy of `coeff`."""
    if mass.shape != coeff.shape:
        raise ValueError(f"mass has shape {mass.shape}, expected {coeff.shape}")
    front = LABEL_FRONT if coeff.dtype == cp.uint8 else 0  # the label tables
    behind = -(-coeff.nbytes // 16) * 16
    out = cp.empty(front + behind + 4 * mass.size, cp.uint8)
    source = view_at(coeff, -front, front + coeff.nbytes, cp.uint8)
    out[: source.size] = source
    copy = out[front:][: coeff.nbytes].view(coeff.dtype).reshape(coeff.shape)
    mass_behind(copy)[...] = mass
    return copy


def mass_behind(coeff: cpt.NDArray) -> cpt.NDArray:
    """The fp32 voxel masses behind the voxel coefficients `coeff` of `with_mass`, shaped as them."""
    behind = -(-coeff.nbytes // 16) * 16
    return view_at(coeff, behind, coeff.shape, cp.float32)


_lanczos_start = cp.ElementwiseKernel(
    "float32 scale",
    "float32 v",
    "v = scale != 0.f ? (float)((i * 2654435761u) >> 8) / 16777216.f - 0.5f : 0.f",
    "lanczos_start",
)  # a hashed start vector on the free dofs


# ----------------------------------- device memory -----------------------------------
@functools.cache
def multiprocessors() -> int:
    """The GPU's multiprocessors, or the host's cores, among which the blocks of a launch are dealt."""
    return (
        cp.cuda.Device().attributes["MultiProcessorCount"] if ON_GPU else os.cpu_count()
    )


class _Slabs:
    """Bump allocation of the small buffers of a model from slabs of the memory pool, one cudaMalloc for many (the setup of small grids is host-bound); larger buffers from the pool."""

    def __init__(self, size: int = 1 << 26) -> None:
        self.size, self.slab, self.used = size, None, size

    def malloc(self, nbytes: int) -> "cp.cuda.MemoryPointer":
        nbytes = -(-nbytes // 256) * 256
        pool = cp.get_default_memory_pool()
        if nbytes > self.size // 4:
            return pool.malloc(nbytes)
        if self.used + nbytes > self.size:
            self.slab, self.used = pool.malloc(self.size), 0
        offset = self.slab.ptr - self.slab.mem.ptr + self.used
        self.used += nbytes
        return cp.cuda.MemoryPointer(self.slab.mem, offset)

    def allocating(self) -> contextlib.AbstractContextManager:
        """The context in which cupy allocates from the slabs; the host allocates as numpy does."""
        return (
            cp.cuda.using_allocator(self.malloc) if ON_GPU else contextlib.nullcontext()
        )


def _host_array(shape: tuple[int, ...]) -> npt.NDArray[np.float32]:
    """An fp32 host array, page-locked on the GPU so that copies to and from it need not wait (`cupyx.empty_pinned`)."""
    if not ON_GPU:
        return np.empty(shape, np.float32)
    return np.ndarray(
        shape, np.float32, cp.cuda.alloc_pinned_memory(4 * math.prod(shape))
    )


def reduction_buffer(blocks: int, values: int = 1) -> cpt.NDArray:
    """Device buffer of the fused reductions of kernels with up to `blocks` blocks (common.cuh)."""
    return cp.zeros(RED_PARTIAL + values * blocks)


# --------------------------------------- levels --------------------------------------
def chebyshev_coefficients(upper: float, degree: int, ratio: float = 8.0) -> list:
    """(c1, c2) of the steps of a Chebyshev smoother on [upper / ratio, upper].

    Step i maps x_i to x_i + c1 (x_i - x_{i-1}) + c2 D^-1 (b - A x_i); the first has c1 = 0.
    """
    theta, delta = upper * (1 + 1 / ratio) / 2, upper * (1 - 1 / ratio) / 2
    sigma = theta / delta
    rho, steps = 1 / sigma, [(0.0, 1 / theta)]
    for _ in range(degree - 1):
        rho_next = 1 / (2 * sigma - rho)
        steps.append((rho_next * rho, 2 * rho_next / delta))
        rho = rho_next
    return steps


@dataclass(frozen=True)
class Half:
    """An fp16 vector of the voxel level, values v / s, its scale s one float64 at the device address `s` (read by kernels and captured graphs)."""

    v: cpt.NDArray
    s: cpt.NDArray


class Iterates(NamedTuple):
    """Two vectors of a level's dofs that stand in for its iterate vectors in a cycle (`BoxMultigrid.cycle`)."""

    x: cpt.NDArray  # (nf * N) float32, the first iterate
    y: cpt.NDArray  # (nf * N) float32, the second


class Presmoothed(NamedTuple):
    """The buffers `BoxMultigrid.presmooth` leaves its iterate and residual in."""

    x: cpt.NDArray  # (nf * N) float32 iterate
    r: cpt.NDArray  # (nf * N) residual b - A x, bf16 (as uint16) on a 3D voxel level


def unpacked(*vectors: cpt.NDArray | Half) -> tuple[cpt.NDArray, ...]:
    """The kernel arguments of `vectors`: v, s of a `Half`, else the array."""
    return tuple(
        a for x in vectors for a in ((x.v, x.s) if isinstance(x, Half) else (x,))
    )


def lattice(shape: tuple[int, ...]) -> tuple[np.int32, ...]:
    """The kernel arguments of a node lattice of `shape`, padded to three axes."""
    return tuple(np.int32(n) for n in shape + (1,) * (3 - len(shape)))


@dataclass
class Level:
    """One level of the hierarchy, its `kind` voxel (level 0) or stencil."""

    kind: str
    shape: tuple[int, ...]
    free: cpt.NDArray
    coeff: cpt.NDArray | None = None  # voxel coefficients (voxel)
    S: cpt.NDArray | None = None
    H: cpt.NDArray | None = None
    scale: cpt.NDArray | None = None
    diagonal: cpt.NDArray | None = None  # per node (voxel)
    W: cpt.NDArray | None = None
    chebyshev_degree: int = 0
    cheb: cpt.NDArray | None = None
    vectors: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return math.prod(self.shape)

    @property
    def lattice(self) -> tuple[np.int32, ...]:
        return lattice(self.shape)


def voxel_level(coeff: cpt.NDArray, free: cpt.NDArray[cp.uint8], upper: float) -> Level:
    """Level 0 of a voxel model: one element per voxel of `coeff` (updated in place by the caller) on the node bits `free` (the setup writes the free bits), its smoother on [upper / 8, upper] for `upper` a bound of the largest eigenvalue of D^-1 A."""
    cheb = chebyshev_coefficients(upper, DEGREES[0])
    nodes = tuple(n + 1 for n in coeff.shape)
    return Level(
        "voxel",
        nodes,
        free,
        coeff=coeff,
        chebyshev_degree=DEGREES[0],
        cheb=cp.asarray(cheb, cp.float32).ravel(),
    )


def stencil_level(S: cpt.NDArray, shape: tuple[int, ...], nf: int) -> Level:
    """Level 0 of a stored stencil `S` (fp32, `stencil_entries` of a lattice of `shape`, updated in place by the caller), `nf` components per node; the setup derives its free bits, scale and smoother bound as on a coarse level."""
    N = math.prod(shape)
    return Level(
        "stencil",
        shape,
        cp.empty(N, cp.uint8),
        S=S,
        scale=cp.empty(nf * N, cp.float32),
    )


def box_shapes(
    nodes: tuple[int, ...], nf: int, coarsest_dofs: int, periodic: int = 0
) -> list[tuple[int, ...]]:
    """The node shapes of a box hierarchy from `nodes`, halved until a level has at most `coarsest_dofs` dofs or an axis fewer than 2 cells; an axis of bit d in `periodic` (n nodes, n cells) to n / 2 nodes, and only while n is even and n / 2 at least 3."""
    wraps = [(periodic >> d) & 1 for d in range(len(nodes))]
    shapes = [nodes]
    while nf * math.prod(shapes[-1]) > coarsest_dofs and min(shapes[-1]) > 2:
        if any(w and (n % 2 or n < 6) for w, n in zip(wraps, shapes[-1])):
            break
        shapes.append(tuple(n // 2 + 1 - w for w, n in zip(wraps, shapes[-1])))
    return shapes


def stencil_entries(ndim: int, nf: int, N: int) -> int:
    """Stored stencil values of `N` nodes, grouped by 32 (`grouped`, common.cuh)."""
    return (3**ndim + 1) // 2 * nf * nf * -(-N // 32) * 32


def box_weights(ndim: int, nf: int, N: int) -> cpt.NDArray:
    """The box weights to a coarse level of `N` nodes (transfer.cu weight_t)."""
    return cp.empty(nf * (3**ndim - 1) * N, cp.uint8 if ndim == 3 else cp.float16)


def coarsen(
    module: Kernels,
    lv: Level,
    co: Level,
    operator: cpt.NDArray,
    S: cpt.NDArray,
    wmax: float,
) -> None:
    """The box weights of `lv` to `co` from the `operator` of `lv` (its voxel coefficients on a voxel level, else its stencil) on the free bits of `lv`, and its Galerkin product into the stencil `S` of `co`: cell by cell from the voxels, double below (cancellations)."""
    kind = "fine" if lv.kind == "voxel" else "stencil"
    args = (operator, lv.free, lv.W, np.float32(wmax), *lv.lattice, *co.lattice)
    for odd in range(1, len(lv.shape) + 1):
        module.launch(f"box_weights_{kind}{odd}", co.N, args)
    galerkin(module, lv, co, operator, S)


def galerkin(
    module: Kernels, lv: Level, co: Level, operator: cpt.NDArray, S: cpt.NDArray
) -> None:
    """The Galerkin product of the `operator` of `lv` (as in `coarsen`) on its box weights into the stencil `S` of `co`."""
    nf, args = module.nf, (operator, lv.free, lv.W, S, *lv.lattice, *co.lattice)
    if lv.kind == "voxel":
        module.launch("galerkin_cells", co.N, args, y=nf)
    elif nf * co.N < GALERKIN_ROWS * multiprocessors():
        forward = (3 ** len(lv.shape) + 1) // 2  # a thread per entry
        blocks = ((co.N + THREADS - 1) // THREADS, nf, forward)
        module.get_function("galerkin_small_kernel")(blocks, (THREADS,), args)
    else:
        module.launch("galerkin_stencil", co.N, args, y=nf)


def free_and_scale(
    module: Kernels, lv: Level, S: cpt.NDArray, dmax: cpt.NDArray
) -> None:
    """Free bits and scale of a stencil level from the diagonal of `S` (dofs below 1e-9 of the largest removed)."""
    if ON_GPU:
        dmax.data.memset_async(0, 4)
    else:
        dmax.fill(0)
    module.pointwise("stencil_dmax", lv.N, (S, dmax, *lv.lattice))
    module.launch("stencil_diagonal", lv.N, (S, lv.free, lv.scale, dmax, *lv.lattice))


# ----------------------------------- box multigrid -----------------------------------
class BoxMultigrid:
    """V-cycle with Chebyshev smoothing on every level and a dense coarsest inverse."""

    def __init__(
        self,
        module: Kernels,
        fine: Level,
        coarsest_dofs: int = 200,
        wmax: float = 1.5,
        lanczos_steps: int = 6,
        workspace: int = 0,
    ) -> None:
        """Hierarchy below level 0.

        Args:
            module: the kernels of `compile_kernels`.
            fine: level 0, the voxels of a model (`voxel_level`: coefficients fp32 or
                labels, node bits `voxels.node_bits`, uint8 per node, bit f + 4 for a fixed
                component f) or a stored stencil (`stencil_level`).
            coarsest_dofs: coarsen until a level has at most this many dofs.
            wmax: box weights above it fall back to the mean of the parents.
            lanczos_steps: Lanczos steps for the largest eigenvalue of a level.
            workspace: float32 entries for the caller at the front of `self.workspace`,
                free during the cycle. The workspace holds the vectors of the cycle,
                and during the setup the fp32 stencils between the first and the
                coarsest level and the Lanczos vectors instead.
        """
        self.module, self.ndim, self.wmax = module, len(fine.shape), wmax
        self.lanczos_steps = lanczos_steps
        self.nf = nf = module.nf  # components per node
        # buffers that the setup or every sweep writes in full start uninitialized
        ndim = self.ndim
        half = ndim == 3  # fp16 coarse stencils in the cycle (`compile_kernels`)

        def entries(N: int) -> int:  # stored stencil values of N nodes
            return stencil_entries(ndim, nf, N)

        def aligned(n: int) -> int:  # float32 entries, in 256 B
            return -(-n // 64) * 64

        self.slabs = _Slabs()  # the small buffers of the model
        with self.slabs.allocating():
            if module.periodic and fine.kind == "voxel":
                raise ValueError("periodic axes need a stencil level 0")
            self.levels = [fine]
            shapes = box_shapes(fine.shape, nf, coarsest_dofs, module.periodic)
            for shape in shapes[1:]:
                N = math.prod(shape)
                self.levels[-1].W = box_weights(ndim, nf, N)
                self.levels.append(
                    Level(
                        "stencil",
                        shape,
                        cp.empty(N, cp.uint8),
                        scale=cp.empty(nf * N, cp.float32),
                    )
                )
            # the arrays of the solve after the caller's entries, (owner, name, dtype, size)
            vectors = []
            for k, lv in enumerate(self.levels):
                if lv.cheb is None:  # a stencil level's, from its Lanczos steps
                    lv.chebyshev_degree = DEGREES[min(k, 2)]
                    lv.cheb = cp.zeros(2 * lv.chebyshev_degree, cp.float32)
                # voxels: the smoother residual (bf16 in 3D), the iterates the caller's
                names = (
                    "bxy"
                    if lv.kind == "stencil"
                    else "r"
                    if len(self.levels) > 1
                    else "x"
                )
                for name in names:
                    bf16 = ndim == 3 and k == 0 and name == "r"
                    dtype = cp.uint16 if bf16 else cp.float32
                    vectors.append((lv.vectors, name, dtype, nf * lv.N))
            # written at the end of the setup, fine.cu diag_t
            diag_t = cp.uint16 if ndim == 3 else cp.float32
            if fine.kind == "voxel":
                vectors.append((vars(fine), "diagonal", diag_t, fine.N))
            middle = self.levels[1:-1]
            lanczos = max(
                [aligned(nf * lv.N) for lv in self.levels[:-1] if lv.kind == "stencil"],
                default=0,
            )

            def layout(inplace: bool) -> tuple:
                """The workspace (H1 if in place, the caller's entries, the arrays of the solve; for the setup the middle stencils by turns in two slots, S1 in its own, and the Lanczos vectors, in place in the half of S1 its H leaves): (h1, sizes, groups, slots, float32 entries)."""
                h1 = aligned(entries(self.levels[1].N) // 2) if inplace else 0
                sizes = [h1, workspace] + [
                    aligned(-(-n * np.dtype(dtype).itemsize // 4))
                    for *_, dtype, n in vectors
                ]
                groups = (
                    [middle[:1], middle[1::2], middle[2::2]]
                    if inplace
                    else [middle[::2], middle[1::2], []]
                )
                slots = [
                    max([aligned(entries(lv.N)) for lv in g], default=0) for g in groups
                ]
                vectors_after = 0 if inplace else 3 * lanczos
                total = max(sum(sizes), sum(slots) + vectors_after)
                return h1, sizes, groups, slots, total

            # H1 over the first half of S1 (`setup`) where its own H leaves too little memory
            self.inplace = half and len(self.levels) > 2 and fine.kind == "voxel"
            if self.inplace and INPLACE is not None:
                self.inplace = INPLACE
            elif self.inplace and not ON_GPU:  # in the host's memory, H1 of its own
                self.inplace = False
            elif self.inplace:
                pool = cp.get_default_memory_pool()
                available = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
                own = 4 * layout(False)[-1] + 2 * entries(self.levels[1].N)
                rest = sum(2 * entries(lv.N) for lv in self.levels[2:])
                # and room for a solution vector and the small buffers
                self.inplace = own + rest + 4 * nf * fine.N + 2**28 > available
            for k, lv in enumerate(self.levels):
                if lv.kind == "stencil" and not (self.inplace and k == 1):
                    lv.H = cp.empty(entries(lv.N), cp.float16 if half else cp.float32)
            if len(self.levels) > 1:
                self.levels[-1].S = cp.empty(entries(self.levels[-1].N), cp.float32)
            # the workspace, the vectors and stencils in it
            h1, sizes, groups, slots, total = layout(self.inplace)
            self.workspace = cp.empty(total, cp.float32)
            ends = np.cumsum(sizes)
            self.extra = self.workspace[h1 : ends[1]]  # the caller's entries
            for (owner, name, dtype, n), start, end in zip(
                vectors, ends[1:-1], ends[2:]
            ):
                owner[name] = self.workspace[start:end].view(dtype)[:n]
            for start, group in zip(np.cumsum([0] + slots), groups):
                for lv in group:
                    lv.S = self.workspace[start:][: entries(lv.N)]
            if self.inplace:
                level = self.levels[1]
                level.H = self.workspace[:h1].view(cp.float16)[: entries(level.N)]
            # the Lanczos vectors after the stencils, or in the half of S1 that H1 leaves
            start = h1 if self.inplace else sum(slots)
            self.lanczos_vectors = [
                self.workspace[start + i * lanczos :][:lanczos] for i in range(3)
            ]
            self.ainv = cp.zeros((nf * self.levels[-1].N,) * 2, cp.float32)
            self.ainv_host = _host_array(self.ainv.shape)
            # the Lanczos (alpha, beta) per level and step
            self.ab = cp.zeros((len(self.levels), lanczos_steps + 1, 2))
            self.red = reduction_buffer(
                (max(nf * lv.N for lv in self.levels) + THREADS - 1) // THREADS
            )
            # `precondition16`: the scales of its iterate, the mean voxel diagonal and level-1 scale
            self.scales16, self.means = cp.zeros(2), cp.zeros(2, cp.float32)
            self.dmax = cp.zeros(1, cp.float32)  # of a stencil level (`free_and_scale`)
        # Lanczos beside the Galerkin products, ahead of them (CUDA clamps the priority)
        self.side = cp.cuda.Stream(non_blocking=True, priority=-5)
        self.convert = cp.cuda.Stream(non_blocking=True)  # H1 over S1 (`setup`)
        # levels with smoother bounds: a voxel level 0 has its own
        self.bounded = {0} if fine.kind == "voxel" else set()
        coarsest = self.levels[-1]
        self.coarsest_host = (  # the coarsest stencil and scale, for its inverse
            (
                _host_array(coarsest.S.shape),
                _host_array(coarsest.scale.shape),
            )
            if coarsest.S is not None
            else None
        )
        self.copied, self.inverse_pending = None, False
        self.setup()

    def setup(self, bounds: bool = True) -> None:
        """Level 0 data, box weights, Galerkin stencils, smoother bounds and coarsest inverse, in place."""
        fine = self.levels[0]
        main = cp.cuda.get_current_stream()
        if fine.kind == "voxel":  # its diagonal at the end, in the workspace
            self.module.launch(
                "fine_free", fine.N, (fine.coeff, fine.free, NULL, *fine.lattice)
            )
        else:  # free bits, scale, H and bound as on a coarse level
            free_and_scale(self.module, fine, fine.S, self.dmax)
            args = (fine.S, fine.scale, fine.H, *fine.lattice)
            self.module.launch("stencil_scale", fine.N, args)
            self.bound(0, bounds)
        for k, (lv, co) in enumerate(zip(self.levels[:-1], self.levels[1:])):
            operator = lv.coeff if lv.kind == "voxel" else lv.S
            coarsen(self.module, lv, co, operator, co.S, self.wmax)
            # level 0's Robin and mass terms in the product to level 1
            if k == 0 and self.module.robin:
                r = robin_behind(lv.free, self.nf)
                args = (r, lv.free, lv.W, co.S, *lv.lattice, *co.lattice)
                self.module.launch("galerkin_robin", co.N, args)
            if k == 0 and self.module.mass:
                m = mass_behind(lv.coeff)
                args = (m, lv.free, lv.W, co.S, *lv.lattice, *co.lattice)
                self.module.launch("galerkin_mass_add", co.N, args, y=self.nf)
            free_and_scale(self.module, co, co.S, self.dmax)
            if self.inplace and k == 1:  # S1 read by the product to level 2: H1 over
                # it, then the Lanczos steps of every level in the half of S1 it leaves
                self.convert.wait_event(main.record())
                with self.convert:
                    self._scale_in_place(self.levels[1])
                self.side.wait_event(self.convert.record())
                self.bound(1, bounds, blocks=POINTWISE_BLOCKS)  # alone: the whole GPU
            if not (self.inplace and k == 0):  # H1 later
                self.module.launch(
                    "stencil_scale", co.N, (co.S, co.scale, co.H, *co.lattice)
                )
                self.bound(k + 1, bounds)
        # the coarsest level to the host, and the streams joined
        coarsest = self.levels[-1]
        if self.coarsest_host is not None:  # to the host, ahead of the Lanczos steps
            for src, dst in zip((coarsest.S, coarsest.scale), self.coarsest_host):
                if ON_GPU:
                    src.get(stream=main, out=dst, blocking=False)
                else:
                    dst[...] = src
        self.copied, self.inverse_pending = main.record(), True
        main.wait_event(self.side.record())  # no host synchronization
        if self.inplace:
            main.wait_event(self.convert.record())
        if fine.kind == "voxel":
            self.refresh()  # the setup is done with the workspace

    def refresh(self) -> None:
        """A voxel level 0's diagonal and means after new voxel coefficients, the coarse levels of the last setup kept."""
        ndim, fine = self.ndim, self.levels[0]
        self.module.launch(
            "fine_free", fine.N, (fine.coeff, NULL, fine.diagonal, *fine.lattice)
        )
        if self.module.robin:
            args = (fine.free, fine.diagonal, *fine.lattice)
            self.module.launch("fine_robin_diagonal", fine.N, args)
        if len(self.levels) > 1 and ndim == 3:  # for `precondition16`
            for i, (name, x) in enumerate(
                (("diagonal", fine.diagonal), ("scale", self.levels[1].scale))
            ):
                args = (x, np.int64(x.size), self.red, self.means[i:][:1])
                self.module.pointwise(f"{name}_mean", x.size, args)

    def coarsest_ready(self) -> None:
        """The inverse of the coarsest level of the last setup, computed on first use."""
        if not self.inverse_pending:
            return
        self.copied.synchronize()
        coarsest = self.levels[-1]
        self.ainv_host[...] = _coarsest_inverse(
            self.dense(coarsest), scaled=coarsest.kind == "stencil"
        )
        if ON_GPU:  # no wait
            self.ainv.set(self.ainv_host, stream=cp.cuda.get_current_stream())
        else:
            self.ainv[...] = self.ainv_host
        self.inverse_pending = False

    def _scale_in_place(self, lv: Level) -> None:
        """H of a stencil level over the first half of its S, in launches of doubling size (stencil_scale_inplace_kernel)."""
        begin, end, total = 0, THREADS, lv.S.size
        while begin < total:
            end = min(end, total)
            args = (lv.S, lv.scale, *lv.lattice, np.int64(begin), np.int64(end))
            self.module.launch("stencil_scale_inplace", end - begin, args)
            begin, end = end, 2 * end

    def bound(self, k: int, estimate: bool, *, blocks: int = SIDE_BLOCKS) -> None:
        """Lanczos of level k and its Chebyshev coefficients on the side stream once its H is ready (upper = BOUND_FACTOR times the largest Ritz value), on `blocks` blocks."""
        lv = self.levels[k]
        if lv is self.levels[-1] or (not estimate and k in self.bounded):
            return
        self.side.wait_event(cp.cuda.get_current_stream().record())
        with self.side:
            self._lanczos(lv, self.ab[k], blocks)
            args = (
                self.ab[k],
                np.int32(self.lanczos_steps),
                lv.cheb,
                np.int32(lv.chebyshev_degree),
            )
            # level 0 on [upper / 8, upper] as the voxels', the coarse levels on [upper / 20, upper]
            ratio = np.float64(8.0 if k == 0 else 20.0)
            self.module.get_function("lanczos_chebyshev_kernel")(
                (1,), (1,), (*args, np.float64(BOUND_FACTOR), ratio)
            )
        self.bounded.add(k)

    def _lanczos(self, lv: Level, ab: cpt.NDArray, blocks: int) -> None:
        """`lanczos_steps` Lanczos steps on the Jacobi-scaled operator H of a stencil level into ab[1:] = (alpha, beta) per step, on at most `blocks` blocks, without a host sync."""
        n = self.nf * lv.N
        red = self.red
        w, v, previous = (vector[:n] for vector in self.lanczos_vectors)
        _lanczos_start(lv.scale, w)  # the scale is zero where not free
        previous.fill(0)
        ab.fill(0)
        N, cap = np.int64(n), blocks
        self.module.pointwise("dot", n, (w, w, N, red, np.int32(1)), cap=cap)
        self.module.pointwise("lanczos_scale", n, (w, v, N, red, red[2:3]), cap=cap)
        # the steps: w = A v, alpha and beta into ab
        for k in range(self.lanczos_steps):
            self.sweep(lv, "apply", X=v, Y=w, red=red, slot=0, cap=cap)
            alpha = (ab[k, 1:], ab[k + 1, :1], red)
            self.module.pointwise(
                "lanczos_step", n, (w, v, previous, N, *alpha), cap=cap
            )
            beta = (red, ab[k + 1, 1:])
            self.module.pointwise("lanczos_scale", n, (w, previous, N, *beta), cap=cap)
            v, previous = previous, v

    def dense(self, lv: Level) -> npt.NDArray[np.float64]:
        """Dense matrix of a level on all its dofs, constrained rows and columns zero."""
        ndim, nf, N = self.ndim, self.nf, lv.N
        if lv.S is None:  # a matrix-free level small enough to be the coarsest
            columns = cp.eye(nf * N, dtype=cp.float32)
            for column in columns:
                self.sweep(lv, "apply", X=column.copy(), Y=column)
            A = cp.asnumpy(columns).astype(np.float64).T
            return A * (A.diagonal() > 0)[:, None] * (A.diagonal() > 0)
        # the stored stencil on the host: the last setup's copy of the coarsest, else S or H
        scaled = lv.kind == "stencil" and lv is not self.levels[-1]
        if lv is self.levels[-1] and self.coarsest_host is not None:
            self.copied.synchronize()  # the copies of the last setup
            S, scale = self.coarsest_host
        elif scaled:  # S is gone with the setup: H scaled back
            S, scale = cp.asnumpy(lv.H), cp.asnumpy(lv.scale)
        else:
            S, scale = cp.asnumpy(lv.S), cp.asnumpy(lv.scale)
        # its entries per forward neighbour, component pair and node
        G = -(-N // 32)  # grouped by 32 nodes (common.cuh)
        S = S.reshape(G, -1, 32).transpose(1, 0, 2).reshape(-1, G * 32)[:, :N]
        S = S.astype(np.float64).reshape(-1, nf, nf, N)
        # the row and column factors of an entry: the free mask, or the scale (zero if not free)
        free = (scale.astype(np.float64) if scaled else scale != 0).reshape(nf, N)
        forward = S.shape[0]
        o = (
            np.array(np.unravel_index(np.arange(forward) + forward - 1, (3,) * ndim))
            - 1
        )
        h = np.indices(lv.shape).reshape(ndim, 1, -1) + o[:, :, None]  # (ndim, k, n)
        shape = np.array(lv.shape)[:, None, None]
        wraps = ((self.module.periodic >> np.arange(ndim)) & 1)[:, None, None] > 0
        h = np.where(wraps, h % shape, h)
        k, n = np.nonzero(np.all((h >= 0) & (h < shape), axis=0))
        m = np.ravel_multi_index(tuple(h[:, k, n]), lv.shape)
        f, q = np.indices((nf, nf)).reshape(2, -1, 1)
        # (nf^2, entries); a constrained entry may hold anything, NaN too: not multiplied
        fq = free[f, n] * free[q, m]
        block = np.where(fq != 0, S[k, f, q, n] * fq, 0.0)
        A = np.zeros((nf, N, nf, N))
        # the backward blocks; the forward ones overwrite the center
        A[q, m, f, n] = block
        A[f, n, q, m] = block
        return A.reshape(nf * N, nf * N)

    def sweep(
        self,
        lv: Level,
        mode: str,
        X=NULL,
        XP=NULL,
        B=NULL,
        Y=NULL,
        cc=NULL,
        red=NULL,
        slot: int = 0,
        cap: int = POINTWISE_BLOCKS,
    ) -> None:
        """One operator sweep (apply, residual, chebyshev or zero, the last two on a stencil level), red[slot] = X . Y (apply) or B . Y (chebyshev) if red, then on at most `cap` blocks."""
        reduce = (red, np.int32(slot))
        op = (lv.coeff, lv.free) if lv.kind == "voxel" else (lv.H, lv.scale)
        args = {
            "apply": (X, Y, *op, *lv.lattice, *reduce),
            "residual": (X, B, Y, *op, *lv.lattice),
            "chebyshev": (X, XP, B, Y, cc, *op, *lv.lattice, *reduce),
            "zero": (B, Y, cc, *op, *lv.lattice),
        }[mode]
        if lv.kind == "voxel":
            self.module.march(f"fine_{mode}", lv.shape, args)
        else:
            # a node per thread without a reduction (the capped loop streams 1.1, not 1.5 TB/s)
            cap = cap if red is not NULL else lv.N
            self.module.pointwise(f"stencil_{mode}", lv.N, args, cap=cap)

    def apply(self, x: cpt.NDArray, y: cpt.NDArray, red=NULL, slot: int = 0) -> None:
        """y = A x on level 0, red[slot] = x . y if red."""
        self.sweep(self.levels[0], "apply", X=x, Y=y, red=red, slot=slot)

    def residual(self, x: cpt.NDArray, b: cpt.NDArray, y: cpt.NDArray) -> None:
        """y = b - A x on level 0."""
        self.sweep(self.levels[0], "residual", X=x, B=b, Y=y)

    def start(self, u: cpt.NDArray, f: cpt.NDArray, r: cpt.NDArray, red) -> None:
        """r = f - A u on level 0 and red[0..2] = (u . A u over all dofs, f . u, r . r)."""
        fine = self.levels[0]
        args = (u, NULL, f, r, NULL, fine.coeff, fine.free, *fine.lattice, red)
        self.module.march("fine_start", fine.shape, args)

    def direction_apply(self, z, p, p1, red, x, r) -> None:
        """CG direction p1 = z + red[5] p and step x += red[6] p (x the uint64 device address of the iterate), red[7..10] = (p1 . q, r . q, q . q, z . q) of q = A p1; z, p, p1 may be `Half`."""
        fine = self.levels[0]
        args = (*unpacked(z, p, p1), x, r, fine.coeff, fine.free, *fine.lattice, red)
        self.module.march(
            "fine_direction_apply" + "16" * isinstance(p, Half), fine.shape, args
        )

    def residual_update(self, p, r: cpt.NDArray, red) -> None:
        """CG residual step r -= red[6] A p in place, red[11] = r . r; p may be `Half`."""
        fine = self.levels[0]
        args = (*unpacked(p), r, fine.coeff, fine.free, *fine.lattice, red)
        self.module.march(
            "fine_residual_update" + "16" * isinstance(p, Half), fine.shape, args
        )

    def start_correction(self, c, r: cpt.NDArray, u: cpt.NDArray, red) -> None:
        """u += c and r -= A c in place, red[0..2] = (c . A c, r . c, r . r of the new r); c may be `Half`."""
        fine = self.levels[0]
        args = (*unpacked(c), r, u, fine.coeff, fine.free, *fine.lattice, red)
        self.module.march(
            "fine_start_correction" + "16" * isinstance(c, Half), fine.shape, args
        )

    def smooth(
        self,
        lv: Level,
        b: cpt.NDArray,
        x: cpt.NDArray | None,
        red=NULL,
        work: Iterates | None = None,
    ) -> cpt.NDArray:
        """Chebyshev smoothing of A x = b from x (None: zero, a stencil level), red[0] = b . x if red and x given; returns the buffer of the result, `work` replacing the iterate vectors of the level."""
        X, Y = work or (lv.vectors["x"], lv.vectors["y"])
        first, previous = 0, NULL
        if lv.kind == "voxel":
            out = Y if x is X else X
            args = (x, b, NULL, out, lv.cheb, lv.coeff, lv.free, lv.diagonal)
            self.module.march(
                "fine_pair", lv.shape, (*args, *lv.lattice, red, np.int32(0)), steps=2
            )
            return out
        # a stencil level: a pass per step, the first from zero formed on the fly
        if x is None:
            self.sweep(lv, "zero", B=b, Y=X, cc=lv.cheb)
            x, first = X, 1
        for i in range(first, lv.chebyshev_degree):
            out = previous if previous is not NULL else (Y if x is X else X)
            last = red if i == lv.chebyshev_degree - 1 else NULL
            self.sweep(
                lv,
                "chebyshev",
                X=x,
                XP=previous,
                B=b,
                Y=out,
                cc=lv.cheb[2 * i :],
                red=last,
            )
            previous, x = x, out
        return x

    def presmooth(
        self, lv: Level, b: cpt.NDArray, work: Iterates | None = None
    ) -> Presmoothed:
        """Chebyshev smoothing of A x = b from zero and the residual r = b - A x (one pass on a voxel level, x in `work.x`), `work` as in `smooth`."""
        if lv.kind == "voxel":
            x, r = work.x, lv.vectors["r"]
            args = (b, x, r, lv.cheb, lv.coeff, lv.free, lv.diagonal)
            self.module.march(
                "fine_smooth_residual", lv.shape, (*args, *lv.lattice), steps=2
            )
            return Presmoothed(x, r)
        x = self.smooth(lv, b, None, work=work)
        X, Y = work or (lv.vectors["x"], lv.vectors["y"])
        r = lv.vectors.get("r", Y if x is X else X)  # else the iterate not holding x
        self.sweep(lv, "residual", X=x, B=b, Y=r)
        return Presmoothed(x, r)

    def cycle(
        self, b: cpt.NDArray, k: int = 0, red=NULL, work: Iterates | None = None
    ) -> cpt.NDArray:
        """V-cycle for A x = b on level k, red[0] = b . x if red; returns the buffer of x, in `work.y` on a level without iterate vectors (the voxels, written after the first pass)."""
        lv = self.levels[k]
        work = None if "x" in lv.vectors else work
        if k == len(self.levels) - 1:
            self.coarsest_ready()
            X = lv.vectors["x"]
            args = (self.ainv, b, X, np.int32(X.size))
            self.module.launch("coarse_matvec", 32 * X.size, args)
            if red is not NULL:
                self.module.pointwise(
                    "dot", X.size, (b, X, np.int64(X.size), red, np.int32(0))
                )
            return X
        # presmoothing, the coarse cycle and the post-smoothing
        co = self.levels[k + 1]
        x, r = self.presmooth(lv, b, work)
        self.restrict(k, r, co.vectors["b"])
        self.prolong(k, self.cycle(co.vectors["b"], k + 1), x)
        return self.smooth(lv, b, x, red, work)

    def precondition(
        self, b: cpt.NDArray, red, x: cpt.NDArray, z: cpt.NDArray
    ) -> cpt.NDArray:
        """`cycle` on level 0 with the CG's x and z as `work`; returns the buffer of the result."""
        return self.cycle(b, red=red, work=Iterates(x, z))

    def precondition16(
        self, b: cpt.NDArray, red, x: cpt.NDArray, z: cpt.NDArray
    ) -> Half:
        """`cycle` on level 0 with fp16 iterate x and result z (fp16 views of level-0 size), scaled from r . r = red[3]; returns z as `Half`, scaled after the coarse correction."""
        fine, co = self.levels[0], self.levels[1]
        n, m = (np.int64(self.nf * lv.N) for lv in (fine, co))
        s1, s2, r = self.scales16[:1], self.scales16[1:], fine.vectors["r"]
        scale = (red, s1, self.means[:1], n)
        self.module.get_function("scale_iterate_kernel")((1,), (1,), scale)
        args = (b, x, s1, r, fine.cheb, fine.coeff, fine.free, fine.diagonal)
        self.module.march(
            "fine_smooth_residual16", fine.shape, (*args, *fine.lattice), steps=2
        )
        # the coarse cycle and the scale of the iterate after its correction
        self.restrict(0, r, co.vectors["b"])
        xc = self.cycle(co.vectors["b"], 1)
        self.module.pointwise("dot", int(m), (xc, xc, m, self.red, np.int32(1)))
        scale = (self.red[1:2], s1, s2, self.means[1:], m)
        self.module.get_function("scale_correction_kernel")((1,), (1,), scale)
        # the correction, then both post-smoothing steps in one pass
        args = (xc, x, s1, s2, fine.W, fine.free, co.scale, *fine.lattice, *co.lattice)
        self.module.launch("prolong16", co.N, args)
        args = (x, s2, b, z, s2, fine.cheb, fine.coeff, fine.free, fine.diagonal)
        self.module.march(
            "fine_pair16", fine.shape, (*args, *fine.lattice, red, np.int32(0)), steps=2
        )
        return Half(z, s2)

    def _transfer(self, k: int) -> tuple:
        """The level arguments of the transfers between level k and level k + 1."""
        lv, co = self.levels[k], self.levels[k + 1]
        fine_scale = lv.scale if lv.kind == "stencil" else NULL
        return (lv.W, lv.free, fine_scale, co.scale, *lv.lattice, *co.lattice)

    def restrict(self, k: int, r: cpt.NDArray, bc: cpt.NDArray) -> None:
        """bc = P^T r from level k to level k + 1."""
        name = "restrict_bf16" if r.dtype == cp.uint16 else "restrict"
        self.module.launch(name, self.levels[k + 1].N, (r, bc, *self._transfer(k)))

    def prolong(self, k: int, xc: cpt.NDArray, x: cpt.NDArray) -> None:
        """x += P xc from level k + 1 to level k."""
        self.module.launch("prolong", self.levels[k + 1].N, (xc, x, *self._transfer(k)))

    def fmg(self, r: cpt.NDArray, x: cpt.NDArray, buffer: cpt.NDArray) -> None:
        """Coarse part of a full-multigrid start, r = f - A x: the levels solve from the coarsest up, a V-cycle each (smoothing only below FMG_CYCLE_DOFS), x += P of their result, the caller's V-cycle follows; coarse vectors in float32 `buffer`."""
        levels, offset = self.levels, 0

        def carve() -> list:  # a vector per coarse level
            nonlocal offset
            vectors = []
            for lv in levels[1:]:
                n = self.nf * lv.N
                view = buffer[offset : offset + n]  # a tiny grid can overflow it
                vectors.append(view if view.size == n else cp.empty(n, cp.float32))
                offset += -(-n // 64) * 64
            return vectors

        if len(levels) == 1:
            return
        rhs, xs = [r] + carve(), [None] + carve()
        for k in range(len(levels) - 1):
            self.restrict(k, rhs[k], rhs[k + 1])
        xc = xs[-1]
        xc[...] = self.cycle(rhs[-1], len(levels) - 1)
        for k in range(len(levels) - 2, 0, -1):
            lv = levels[k]
            # the residual in the cycle input b of level k, which a cycle from there keeps
            xk, rk = xs[k], lv.vectors["b"]
            xk.fill(0)
            self.prolong(k, xc, xk)
            if self.nf * lv.N >= FMG_CYCLE_DOFS:
                self.sweep(lv, "residual", X=xk, B=rhs[k], Y=rk)
                xk += self.cycle(rk, k)
            else:  # smoothing only: the cycle of a small level waits on latency
                y = self.smooth(lv, rhs[k], xk)
                if y is not xk:
                    xk[...] = y
            xc = xk
        self.prolong(0, xc, x)


def _coarsest_inverse(A: npt.NDArray[np.float64], scaled: bool) -> npt.NDArray:
    """Inverse of the free part of A (pseudo-inverse if singular), zero elsewhere.

    `scaled` returns the inverse of the Jacobi-scaled matrix, for the scaled vectors of
    stencil levels.
    """
    free = np.flatnonzero(A.diagonal() > 0)
    out = np.zeros_like(A)
    if free.size:
        Af = A[np.ix_(free, free)]
        d = 1 / np.sqrt(Af.diagonal())
        As = d[:, None] * Af * d
        # the inverse of the Jacobi-scaled matrix, by Cholesky where it is definite
        try:
            np.linalg.cholesky(As)
            inverse = np.linalg.inv(As)
        except np.linalg.LinAlgError:
            inverse = None
        # removed void leaves near-null modes: inverted on the others only
        if inverse is None or np.abs(inverse).max() > 1 / CUTOFF:
            w, V = np.linalg.eigh(As)
            inverse = (
                V * np.where(w > CUTOFF * w.max(), 1 / np.maximum(w, 1e-300), 0.0)
            ) @ V.T
        out[np.ix_(free, free)] = inverse if scaled else d[:, None] * inverse * d
    return out
