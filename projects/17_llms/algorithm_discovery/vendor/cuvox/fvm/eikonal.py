"""The eikonal equation |grad T| h = f on the cells of a grid, by Jacobi sweeps of Godunov's upwind scheme.

A sweep reads the four neighbours of every `update` cell in one buffer and writes the
upwind solution into the other, from buffer t % 2 into buffer (t + 1) % 2, buffer 0 the
caller's `T`; an even number of sweeps ends in `T`. The other cells hold the values `T`
has when the sweep is defined. A sweep allocates nothing, so `core.graphs` replays it.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core.backend import cp, cpt
from ..core.graphs import define_march
from ..core.lattice import grid_block
from .cells import THREADS, check, check_inner, compiled

KERNEL_PATH = Path(__file__).parent / "kernels" / "eikonal.cu"


# -------------------------------------- helpers --------------------------------------
def _define_sweep(
    name: str, T: cpt.NDArray, f: cpt.NDArray, update: cpt.NDArray[cp.bool_]
) -> Callable[[int], None]:
    """The sweep closure of the kernel `name` over the buffers `T` and a copy of it."""
    if T.ndim != 2:
        raise ValueError(f"T must be 2D, not of shape {T.shape}")
    update = cp.ascontiguousarray(update)
    check("T", T, T.shape, cp.float64)
    check("f", f, T.shape, cp.float64)
    check("update", update, T.shape, cp.bool_)
    check_inner("update", update)

    # the buffer pair and an argument list per direction
    kernel = compiled(KERNEL_PATH.read_text()).get_function(name)
    grid, block = grid_block(T.shape, THREADS)
    buffers = (T, T.copy())
    dims = [np.int32(n) for n in T.shape]
    args = [(buffers[k], buffers[1 - k], f, update, *dims) for k in (0, 1)]

    def sweep(t):
        kernel(grid, block, args[t % 2])

    return sweep


# ----------------------------------- sweep closures ----------------------------------
def define_descent(
    T: cpt.NDArray, f: cpt.NDArray, update: cpt.NDArray[cp.bool_]
) -> Callable[[int], None]:
    """`sweep(t)`: T = min(T, upwind solution) at the `update` cells, which never rises.

    Started above the solution (infinite away from the sources), the sweeps descend to the
    steady travel time of |grad T| h = `f`, (nx, ny) of h times the slowness per cell.
    """
    return _define_sweep("descend_kernel", T, f, update)


def define_relaxation(
    T: cpt.NDArray, f: cpt.NDArray, update: cpt.NDArray[cp.bool_]
) -> Callable[[int], None]:
    """`sweep(t)`: T = the upwind solution at the `update` cells, rising where `f` rose.

    Tracks a travel time whose slowness changes between sweeps; `f` is (nx, ny) of h times
    the slowness per cell, infinite in walls.
    """
    return _define_sweep("relax_kernel", T, f, update)


def converge(
    sweep: Callable[[int], None], T: cpt.NDArray, *, batch: int, limit: int
) -> int:
    """Run batches of `batch` sweeps of `T` until one leaves it unchanged; the sweeps run.

    RuntimeError where `T` still changes after `limit` sweeps, naming a NaN in `T`, which
    never compares unchanged (a held NaN, or a NaN slowness).
    """
    if batch < 2 or batch % 2:
        raise ValueError(f"batch must be even and positive, not {batch}")
    if not batch <= limit:
        raise ValueError(f"limit must allow a batch of {batch} sweeps, not {limit}")

    # batches replayed as graphs; a NaN looked for only once they hit the limit
    advance = define_march(sweep)
    previous = cp.empty_like(T)
    for sweeps in range(batch, limit + 1, batch):
        previous[...] = T
        advance(0, batch)
        if bool(cp.array_equal(previous, T)):
            return sweeps
    nan = ", holding a NaN" if bool(cp.isnan(T).any()) else ""
    raise RuntimeError(f"T still changes after {limit} sweeps{nan}")
