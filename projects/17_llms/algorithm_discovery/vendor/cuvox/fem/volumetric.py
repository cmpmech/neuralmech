"""A scalar on the nodes against the divergence of a displacement, at degree 1: the load of a
pressure (-p I in the stress) and its transpose, the dilatation; one kernel per node, which
gathers its solid voxels.
"""

import functools
import itertools
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from ..core.lattice import raw_module
from .elements import basis, corners, shape_functions

KERNEL_PATH = Path(__file__).parent / "kernels" / "volumetric.cu"
THREADS = 256


# -------------------------------------- kernels --------------------------------------
@functools.cache
def _module(ndim: int, dtype: str) -> cp.RawModule:
    """The kernels of `ndim` axes in the precision of the dtype char `dtype`."""
    options = (f"-DNDIM={ndim}", *(("-DUSE_FLOAT",) if dtype == "f" else ()))
    return raw_module(KERNEL_PATH.read_text(), options)


@functools.cache
def _matrix(ndim: int, dtype: str) -> cpt.NDArray:
    """`coupling(ndim)` on the device in the dtype char `dtype`."""
    return cp.asarray(coupling(ndim), np.dtype(dtype))


def _launch(
    name: str, x: cpt.NDArray, out: cpt.NDArray, solid: cpt.NDArray, h: float
) -> None:
    """`name`_kernel from `x` into `out` on the voxels of `solid`, one thread per node."""
    ndim, voxels = solid.ndim, solid.shape
    N = int(np.prod([n + 1 for n in voxels]))
    v = (*voxels, 1)[:3]
    args = (
        x,
        out,
        solid,
        _matrix(ndim, out.dtype.char),
        out.dtype.type(h ** (ndim - 1)),
    )
    args += (np.int64(N), *(np.int32(n) for n in v))
    kernel = _module(ndim, out.dtype.char).get_function(f"{name}_kernel")
    kernel(((N + THREADS - 1) // THREADS,), (THREADS,), args)


def pressure_load(
    pressure: cpt.NDArray, solid: cpt.NDArray[cp.bool_], h: float, out: cpt.NDArray
) -> None:
    """The nodal forces of the stress -`pressure` I into `out` (ndim, nodes per axis): the integral of `pressure` div v over the `solid` voxels of edge `h`, `pressure` (nodes per axis) contiguous in `out`'s dtype."""
    _launch("pressure_load", pressure, out, solid, h)


def dilatation(
    u: cpt.NDArray, solid: cpt.NDArray[cp.bool_], h: float, out: cpt.NDArray
) -> None:
    """The integral of N_n div `u` over the `solid` voxels of edge `h` into `out` (nodes per axis), `u` (ndim, nodes per axis) contiguous in `out`'s dtype: the transpose of `pressure_load`."""
    _launch("dilatation", u, out, solid, h)


# --------------------------------------- matrix --------------------------------------
@functools.cache
def coupling(ndim: int) -> npt.NDArray[np.float64]:
    """The integrals of dN_a/dx_d N_b over a unit voxel of degree 1, (ndim, corner a, corner b)."""
    b, a = basis(1), corners(ndim)
    C = np.zeros((ndim, len(a), len(a)))
    for q in itertools.product(range(2), repeat=ndim):
        shapes = shape_functions(a, b.values[list(q)], b.derivatives[list(q)])
        weight = np.prod(b.weights[list(q)])
        for d in range(ndim):
            C[d] += weight * np.outer(shapes.gradients[:, d], shapes.values)
    return C
