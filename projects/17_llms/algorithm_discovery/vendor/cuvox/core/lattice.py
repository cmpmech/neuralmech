"""The node lattice of the stencil methods: a ghost ring, the fastest axis padded, and its kernels.

Node 0 and node `Nx[d] - 1` of every axis are ghosts, so the interior runs `1 .. Nx[d] - 2`;
the fastest (last) axis is padded to a multiple of 32, so neighbouring threads load
neighbouring words.
"""

import functools
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .backend import ON_GPU, cp, cpt

# NVRTC releases the GIL; on the host each compile is a process, at most 4 at once
_POOL = ThreadPoolExecutor(len(os.sched_getaffinity(0)) if ON_GPU else 4)


# -------------------------------------- helpers --------------------------------------
def padded_shape(Nx: tuple[int, ...]) -> tuple[int, ...]:
    """Pad the fastest (last) axis of `Nx` up to a multiple of 32, for coalesced access."""
    return (*Nx[:-1], ((Nx[-1] + 31) // 32) * 32)


def grid_coords(
    Nx: tuple[int, ...],
    dx: tuple[float, ...] | None = None,
    dtype: npt.DTypeLike = cp.float64,
) -> list[cpt.NDArray]:
    """Padded grid coordinates for shape `Nx` at spacing `dx` (1 if omitted), with node 1 at the origin."""
    dx = (1.0,) * len(Nx) if dx is None else dx
    # indices 0 and -1 are ghost nodes outside the domain
    axes = [(cp.arange(n, dtype=dtype) - 1) * d for n, d in zip(padded_shape(Nx), dx)]
    return cp.meshgrid(*axes, indexing="ij")


def interior(Nx: tuple[int, ...]) -> tuple[slice, ...]:
    """Slices of the interior nodes, ghost ring and padding tail dropped."""
    return tuple(slice(1, n - 1) for n in Nx)


# -------------------------------- discretization setup -------------------------------
def c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """C-contiguous strides of `shape` in elements, the last axis of unit stride."""
    return tuple(math.prod(shape[d + 1 :]) for d in range(len(shape)))


@dataclass
class Simulation:
    """The ghost-ring lattice and the compile-time configuration, which a method subclasses."""

    Nx: tuple[int, ...]  # nodes per axis, the ghost ring included
    N: int  # number of time steps
    threads: tuple[int, ...]  # threads per block, per axis
    precision: str = "float32"  # "float32" or "float64"

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The `-D` flags the method's kernel responds to, beyond `NDIM` and precision."""
        return ()

    def __post_init__(self) -> None:
        """Derive `ndim`, padded shape, strides, node count and dtype."""
        self.ndim = len(self.Nx)
        if len(self.threads) != self.ndim:
            raise ValueError(f"threads needs one entry per axis: {self.threads}")
        if min(self.Nx) < 3:
            raise ValueError(f"every axis needs an interior node: {self.Nx}")
        if self.precision not in ("float32", "float64"):
            raise ValueError(f"precision is float32 or float64, not {self.precision}")

        # the padded layout and the dtype
        self.Nx_padded = padded_shape(self.Nx)
        self.strides = c_strides(self.Nx_padded)
        self.size = math.prod(self.Nx_padded)
        if self.size >= 2**31:
            raise ValueError(f"{self.size} nodes overflow the int32 node index")
        self.dtype = cp.float32 if self.precision == "float32" else cp.float64


# ----------------------------------- kernel helpers ----------------------------------
class Launch(NamedTuple):
    """The CUDA launch shape of a lattice kernel, unpacked as `grid, block`."""

    grid: tuple[int, ...]  # blocks per axis, the fastest axis first (x, y, z)
    block: tuple[int, ...]  # threads per block, the fastest axis first


def grid_block(extent: tuple[int, ...], threads: tuple[int, ...]) -> Launch:
    """CUDA (grid, block) dimensions covering `extent` nodes with blocks of `threads`, fastest axis mapped to x."""
    grid = tuple(-(-n // t) for n, t in zip(extent, threads))
    return Launch(grid[::-1], tuple(threads[::-1]))


def axis_geometry(Nx: tuple[int, ...], strides: tuple[int, ...]) -> list:
    """Axis extents and strides as the int32 tail every lattice kernel ends with: N0, [N1, s0], [N2, s1]."""
    geom = []
    for d in range(len(Nx)):
        geom += [np.int32(Nx[d])] + ([np.int32(strides[d - 1])] if d else [])
    return geom


def raw_module(code: str, options: tuple[str, ...] = ()) -> cp.RawModule:
    """`code` as a module NVRTC compiles with `options` on first use, or CuPy loads from its disk cache; every module of cuvox is built here."""
    return cp.RawModule(code=code, options=options)


@functools.cache
def compile_parallel(code: str, options: tuple[str, ...]) -> Future[cp.RawModule]:
    """`raw_module(code, options)` compiled at once on a thread pool, beside other compiles, once per pair."""

    def build() -> cp.RawModule:
        module = raw_module(code, options)
        module.compile()
        return module

    return _POOL.submit(build)


def compile_module(
    code: str, ndim: int, precision: str, flags: tuple[str, ...] = ()
) -> cp.RawModule:
    """`code` compiled with fast math for `ndim` axes, `-DUSE_FLOAT` in float32, and the `-D` `flags`."""
    options = ["--use_fast_math", f"-DNDIM={ndim}", *flags]
    if precision == "float32":
        options.append("-DUSE_FLOAT")
    return raw_module(code, tuple(options))
