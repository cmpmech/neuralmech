"""The discrete space of a model and the coefficients of its voxels.

A `Space` is an element of `degree` on every voxel of a `Grid` (`cuvox.core.grid`) with `nf`
components per node; every vector of a model is shaped `space.shape`, (nf, *nodes) with
degree * voxels + 1 nodes per axis. A coefficient is `Values` (fp32 per voxel) or `Labels`
(a byte per voxel into a table of at most 256 values).
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.grid import Grid


# --------------------------------------- spaces --------------------------------------
@dataclass(frozen=True)
class Space:
    """An element of `degree` on every voxel of `grid` (Gauss-Lobatto-Legendre nodes), `nf` components per node."""

    grid: Grid
    degree: int = 1
    nf: int = 1

    def __post_init__(self) -> None:
        if not (isinstance(self.degree, (int, np.integer)) and self.degree >= 1):
            raise ValueError(f"degree must be an integer >= 1, got {self.degree}")
        if not (isinstance(self.nf, (int, np.integer)) and self.nf >= 1):
            raise ValueError(f"nf must be an integer >= 1, got {self.nf}")

    @property
    def nodes(self) -> tuple[int, ...]:
        return tuple(self.degree * n + 1 for n in self.grid.voxels)

    @property
    def shape(self) -> tuple[int, ...]:
        """(nf, *nodes): the shape of every vector of the space."""
        return (self.nf, *self.nodes)


# ------------------------------------ coefficients -----------------------------------
class Values(NamedTuple):
    """A coefficient per voxel, 0 for void."""

    array: npt.ArrayLike  # (voxels per axis) values >= 0


class Labels(NamedTuple):
    """A byte label per voxel into a table of coefficients: a voxel takes 1 byte instead of 4."""

    labels: npt.ArrayLike  # (voxels per axis) integers in [0, len(table))
    table: npt.ArrayLike  # (at most 256,) coefficients >= 0, 0 for void
