"""What the cell kernels of `cuvox.fvm` share: their block, their compilation, the checks of their arrays."""

import functools

import numpy as np

from ..core.backend import cp, cpt
from ..core.lattice import compile_module

THREADS = (8, 32)  # per block along axes 0 and 1


# -------------------------------------- helpers --------------------------------------
@functools.cache
def compiled(code: str, flags: tuple[str, ...] = ()) -> cp.RawModule:
    """`code` compiled for 2D float64 cells with fast math and the compiler `flags`, once per pair."""
    return compile_module(code, 2, "float64", flags)


def check(name: str, a: cpt.NDArray, shape: tuple[int, ...], dtype: type) -> None:
    """ValueError unless `a`, named `name`, is a C-contiguous `dtype` array of `shape`."""
    if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
        raise ValueError(
            f"{name} must be contiguous {np.dtype(dtype).name} of {shape}, "
            f"not {a.dtype} of {a.shape}"
        )


def check_inner(name: str, mask: cpt.NDArray[cp.bool_]) -> None:
    """ValueError where a cell of the 2D `mask` lies on the edge of its array: each needs four neighbours."""
    if bool(mask[[0, -1]].any() or mask[:, [0, -1]].any()):
        raise ValueError(f"{name} cells need four neighbours: none on the edge")
