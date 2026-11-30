"""The lattice Boltzmann grid: kernel compilation, launch checks and the fluid tiles.

The scheme's `LatticeBoltzmann` subclasses `cuvox.core.lattice.Simulation` (the grid and
the compile-time configuration), names its kernel source and builds the step closure that
`cuvox.core.graphs.march` replays.
"""

from __future__ import annotations

import math
from pathlib import Path

from ..core.backend import ON_GPU, cp, cpt
from ..core.lattice import Simulation, compile_module

COMMON_PATH = Path(__file__).parent / "kernels" / "common.cuh"


# ----------------------------------- kernel helpers ----------------------------------
def compile_kernels(
    sim: Simulation, path: Path, preamble: str = "", flags: tuple[str, ...] = ()
) -> cp.RawModule:
    """Compile `path` for `sim` and the extra `-D` `flags`, with `common.cuh` and the scheme's `preamble` prepended."""
    # injected as source, so the module cache keys on the tables without a -D flag
    code = COMMON_PATH.read_text() + preamble + Path(path).read_text()
    return compile_module(code, sim.ndim, sim.precision, (*sim.compile_flags, *flags))


def block_kernel(sim: Simulation, kernels: cp.RawModule, name: str) -> cp.RawKernel:
    """The kernel `name` of `kernels`, checked to launch blocks of `sim.threads`."""
    kernel = kernels.get_function(name)
    if ON_GPU and math.prod(sim.threads) > kernel.max_threads_per_block:
        raise ValueError(
            f"{name} takes at most {kernel.max_threads_per_block} threads a block, "
            f"its registers allow no {sim.threads}"
        )
    return kernel


def stepped_tiles(
    sim: Simulation, stepped: cpt.NDArray[cp.bool_]
) -> cpt.NDArray[cp.int32]:
    """The tiles (one thread block each) holding any `stepped` node, one packed int each.

    A block index takes 10 bits an axis with the fastest lowest, which the `BLOCK_X`,
    `BLOCK_Y` and `BLOCK_Z` macros of `common.cuh` unpack under `-DUSE_TILES`.
    """
    grid = [-(-n // t) for n, t in zip(sim.Nx_padded, sim.threads)]
    if max(grid) > 1024:
        raise ValueError(f"{grid} blocks per axis overflow the 10-bit tile packing")
    tiled = cp.zeros([g * t for g, t in zip(grid, sim.threads)], dtype=cp.bool_)
    tiled[tuple(slice(0, n) for n in sim.Nx_padded)] = stepped
    tiled = tiled.reshape([s for g, t in zip(grid, sim.threads) for s in (g, t)])
    occupied = tiled.any(axis=tuple(range(1, 2 * sim.ndim, 2)))
    blocks = cp.argwhere(occupied).astype(cp.int32)
    tiles = cp.zeros(blocks.shape[0], dtype=cp.int32)
    for d in range(sim.ndim):
        tiles |= blocks[:, d] << (10 * (sim.ndim - 1 - d))
    return tiles
