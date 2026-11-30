"""The voxel box every method of a coupled problem shares, and the locations of its fields.

A field lives at the `Corners` of elements on the voxels (fem's nodes) or at the `Centres` of
the voxels (fem's coefficients and histories; fdm's and lbm's nodes inside their ghost ring, at
(i + 1/2) h). Its array is (*points) or (1, *points) for one value per point.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

from .backend import cp, cpt


# ---------------------------------------- grid ---------------------------------------
@dataclass(frozen=True)
class Grid:
    """The voxel box: `voxels` per axis of edge length `h`, `periodic` axes (by default none)."""

    voxels: tuple[int, ...]
    h: float = 1.0
    periodic: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        voxels = tuple(int(n) for n in self.voxels)
        if not (len(voxels) in (2, 3) and min(voxels) >= 1):
            raise ValueError(f"voxels must be 2 or 3 counts >= 1, got {self.voxels}")
        if not (self.h > 0 and math.isfinite(self.h)):
            raise ValueError(f"h must be finite and > 0, got {self.h}")
        periodic = tuple(bool(p) for p in self.periodic) or (False,) * len(voxels)
        if len(periodic) != len(voxels):
            raise ValueError(f"periodic needs one flag per axis, got {self.periodic}")
        object.__setattr__(self, "voxels", voxels)
        object.__setattr__(self, "periodic", periodic)

    @property
    def ndim(self) -> int:
        return len(self.voxels)

    def centres(self) -> list[cpt.NDArray]:
        """The voxel centres (i + 1/2) h, one float64 array shaped `voxels` per axis."""
        axes = ((cp.arange(n) + 0.5) * self.h for n in self.voxels)
        return cp.meshgrid(*axes, indexing="ij")


# -------------------------------------- locations ------------------------------------
class Corners(NamedTuple):
    """The nodes of elements of `degree` on the voxels: fem's nodes."""

    degree: int = 1

    def points(self, grid: Grid) -> tuple[int, ...]:
        """Per axis degree * voxels + 1."""
        return tuple(self.degree * n + 1 for n in grid.voxels)


class Centres(NamedTuple):
    """The voxel centres: fem's coefficients and histories, fdm's and lbm's nodes."""

    def points(self, grid: Grid) -> tuple[int, ...]:
        """Per axis the voxels."""
        return grid.voxels
