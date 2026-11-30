"""A body that moves, the voxels of a grid of its own displaced at their corners, placed on a fixed grid.

A `Placement` is a member on the fixed grid; advancing it finds the centres each body voxel
covers in its displaced shape. Couplings read its tables through `Sampled` and `Spread`
(`cuvox.core.coupling`), the transfers between the body's corners and the centres.
"""

import functools
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .backend import cp, cpt
from .coupling import Coupled, Member, Output, _Runner
from .grid import Centres, Corners, Grid
from .lattice import raw_module

KERNEL_PATH = Path(__file__).parent / "kernels" / "placement.cu"
BILINEAR_PATH = Path(__file__).parent / "kernels" / "bilinear.cuh"
THREADS = 256


# ------------------------------------- placement -------------------------------------
@functools.cache
def _kernels(ctype: str) -> cp.RawModule:
    """The kernels of placement.cu for a displacement of the C type `ctype`, computing in double."""
    code = f"typedef {ctype} u_t;\n" + BILINEAR_PATH.read_text()
    return raw_module(code + KERNEL_PATH.read_text())


class Placement(Member):
    """The voxels of `body`, displaced by the output `u` at their corners, placed on the voxel centres of `grid`.

    A member on `grid`: advancing it finds, for every centre, the body voxel covering it
    (the lowest index where two do, -1 for none, `voxel`) and the local coordinates there
    (`local`, (ndim, *voxels of grid), float64), and for every body voxel the box of
    centres it spans (`boxes`, (2, ndim, *voxels of body): the low, then the high index per
    axis). The body's corner 0 sits at `origin`, in the coordinates of `grid` whose voxel i
    has its centre at (i + 1/2) h. Output `covered`: 1 at the covered centres, else 0, in
    the precision of `u`. A placement covers nothing until it first advances; 2D.
    """

    def __init__(
        self,
        grid: Grid,
        body: Grid,
        u: Output,
        *,
        origin: Sequence[float],
        solid: cpt.NDArray | None = None,
    ) -> None:
        corners = Corners(1).points(body)
        if body.ndim != 2 or grid.ndim != 2:
            raise ValueError(f"a placement is 2D, got {body.ndim}D in {grid.ndim}D")
        if u.location != Corners(1) or u.array is None:
            raise ValueError(f"u must be a buffer at Corners(1), got {u.location}")
        if u.array.shape != (body.ndim, *corners):
            raise ValueError(f"u must be {(body.ndim, *corners)}, got {u.array.shape}")
        if len(origin) != grid.ndim or not all(math.isfinite(o) for o in origin):
            raise ValueError(f"origin needs {grid.ndim} finite coordinates: {origin}")
        if solid is not None and solid.shape != body.voxels:
            raise ValueError(f"solid must be {body.voxels}, got {solid.shape}")

        # the ports and tables; u is its owner's port
        self.grid, self.body, self._u, self._owner = grid, body, u, None
        self.origin = tuple(float(o) for o in origin)
        dtype = u.array.dtype
        self.covered = Output("covered", Centres(), cp.zeros(grid.voxels, dtype))
        self.voxel = cp.full(grid.voxels, -1, cp.int32)
        self.local = cp.zeros((grid.ndim, *grid.voxels), cp.float64)
        self.boxes = cp.zeros((2, body.ndim, *body.voxels), cp.int32)
        self.boxes[1] = -1  # empty
        if solid is None:
            solid = cp.ones(body.voxels, cp.bool_)
        self._solid = cp.asarray(solid, cp.uint8)

        # the three launches and their arguments
        module = _kernels("float" if dtype == cp.float32 else "double")
        self._clear, self._claim, self._locate = (
            module.get_function(f"place_{name}_kernel")
            for name in ("clear", "claim", "locate")
        )
        centres, voxels = math.prod(grid.voxels), math.prod(body.voxels)
        self._blocks = [(-(-n // THREADS),) for n in (centres, voxels)]
        self._centres = np.int64(centres)
        geometry = (np.float64(body.h), *(np.float64(o) for o in self.origin))
        geometry += (np.float64(grid.h), *(np.int32(n) for n in grid.voxels))
        self._args = (self.voxel, self.boxes, self._solid, *geometry)
        self._args += (*(np.int32(n) for n in body.voxels),)

    def ports(self) -> tuple[Output, ...]:
        """`covered` alone: `u` is a port of the body's member."""
        return (self.covered,)

    def _tables(self) -> tuple:
        """The arguments a transfer kernel takes after the target's size (coupling.cu, SAMPLED and SPREAD)."""
        tables = (self.voxel, self.local, self.boxes, self._centres)
        return (
            *tables,
            *(np.int32(n) for n in (self.grid.voxels[1], *self.body.voxels)),
        )

    def advance(self) -> None:
        """Place the body at the current `u`."""
        u = self._owner.read(self._u)
        self._clear(
            self._blocks[0], (THREADS,), (self.voxel, self.covered.array, self._centres)
        )
        self._claim(self._blocks[1], (THREADS,), (u, *self._args))
        args = (u, self.local, self.covered.array, *self._args)
        self._locate(self._blocks[1], (THREADS,), args)

    def _compile(self, coupled: Coupled) -> _Runner:
        self._owner = coupled._owner(self._u)
        if self._owner.grid != self.body:
            raise ValueError(
                f"u is on {self._owner.grid}, the placement's body is {self.body}"
            )
        return super()._compile(coupled)
