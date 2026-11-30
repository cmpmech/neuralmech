"""Hughes' model of a crowd walking to the exits of a room, on the cells of a grid.

The density rho walks down the walking time phi to the nearest exit at the speed
f(rho) = 1 - rho, where phi solves |grad phi| = 1 / f of the smoothed density
(`cuvox.fvm.eikonal`). The walking direction is the unit descent of phi, upwind per axis,
and the density flux through a face is Godunov's for rho f(rho): the demand of the
upwind cell capped by the supply of the downwind one, none through walls. Exits hold
rho = 0 and phi = 0. The closures allocate nothing, so `core.graphs` replays them.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core.backend import cp, cpt, ndi
from ..core.lattice import grid_block
from .cells import THREADS, check, check_inner, compiled

KERNEL_PATH = Path(__file__).parent / "kernels" / "crowd.cu"


# -------------------------------------- helpers --------------------------------------
def _module() -> cp.RawModule:
    return compiled(KERNEL_PATH.read_text(), ("--fmad=false",))


def _gaussian_taps(sigma: float) -> cpt.NDArray:
    """The taps of `ndi.gaussian_filter` along one axis, truncated at 4 sigma."""
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1)
    taps = np.exp(-0.5 / (sigma * sigma) * x**2)
    return cp.asarray(taps / taps.sum())


def _validate(
    rho: cpt.NDArray,
    d: cpt.NDArray,
    wall: cpt.NDArray[cp.bool_],
    room: cpt.NDArray[cp.bool_],
) -> None:
    if rho.ndim != 2:
        raise ValueError(f"rho must be 2D, not of shape {rho.shape}")
    check("rho", rho, rho.shape, cp.float64)
    check("d", d, (2, *rho.shape), cp.float64)
    check("wall", wall, rho.shape, cp.bool_)
    check("room", room, rho.shape, cp.bool_)
    check_inner("room", room)


# ------------------------------------ the closures -----------------------------------
def define_slowness(
    rho: cpt.NDArray,
    room: cpt.NDArray[cp.bool_],
    f: cpt.NDArray,
    *,
    h: float,
    width: float,
    least: float,
) -> Callable[[], None]:
    """`slowness()`: f = h / max(1 - rho_s, `least`) in the room, infinite elsewhere.

    rho_s is `rho` smoothed by a Gaussian of standard deviation `width`, reflected at the
    edge of the array, over the room smoothed alike, so walls take no part. `f` is h times
    the slowness of the walking time, (nx, ny) as `rho`.
    """
    check("rho", rho, rho.shape, cp.float64)
    check("room", room, rho.shape, cp.bool_)
    check("f", f, rho.shape, cp.float64)
    if not (width > 0 and least > 0):
        raise ValueError(f"width and least must be positive, not {width}, {least}")

    # the taps of the smoothing, the smoothed room, the buffers and the arguments
    sigma = width / h
    taps = _gaussian_taps(sigma)
    weight = ndi.gaussian_filter(room * 1.0, sigma)
    across, smooth = cp.empty_like(rho), cp.empty_like(rho)
    kernel = _module().get_function("slowness_kernel")
    grid, block = grid_block(rho.shape, THREADS)
    dims = [np.int32(n) for n in rho.shape]
    args = (smooth, weight, room, f, np.float64(h), np.float64(least), *dims)

    def slowness():
        ndi.correlate1d(rho, taps, axis=0, output=across)
        ndi.correlate1d(across, taps, axis=1, output=smooth)
        kernel(grid, block, args)

    return slowness


def define_direction(
    phi: cpt.NDArray,
    room: cpt.NDArray[cp.bool_],
    exits: cpt.NDArray[cp.bool_],
    d: cpt.NDArray,
) -> Callable[[], None]:
    """`direction()`: d, (2, nx, ny), the unit descent of `phi` in the room, the outward normal at the exits.

    The descent per axis is phi less its smaller neighbour, towards it, and none where both
    neighbours are larger; the exits lie on the edge of the array, off its corners.
    """
    check("phi", phi, phi.shape, cp.float64)
    check("room", room, phi.shape, cp.bool_)
    check("exits", exits, phi.shape, cp.bool_)
    check("d", d, (2, *phi.shape), cp.float64)
    inner = exits.copy()
    inner[[0, -1]] = inner[:, [0, -1]] = False
    corners = exits[[0, 0, -1, -1], [0, -1, 0, -1]]
    if bool(inner.any() or corners.any()):
        raise ValueError("exits lie on the edge of the array, off its corners")
    kernel = _module().get_function("direction_kernel")
    grid, block = grid_block(phi.shape, THREADS)
    args = (phi, room, exits, d, *[np.int32(n) for n in phi.shape])

    def direction():
        kernel(grid, block, args)

    return direction


def define_density_step(
    rho: cpt.NDArray,
    d: cpt.NDArray,
    wall: cpt.NDArray[cp.bool_],
    room: cpt.NDArray[cp.bool_],
    *,
    h: float,
    dt: float,
) -> Callable[[int], None]:
    """`step(t)`: an SSP-RK2 (Heun) step of the density `rho` in the room by `dt`, in place.

    Args:
        rho: (nx, ny) float64 density, axis 1 contiguous.
        d: (2, nx, ny) walking directions, as `define_direction` writes them.
        wall: (nx, ny) cells no flux enters.
        room: (nx, ny) stepped cells, off the edge of the array.
        h: the cell size.
        dt: the time step.
    """
    _validate(rho, d, wall, room)
    if not dt > 0:
        raise ValueError(f"dt must be positive, not {dt}")
    first, second = (_module().get_function(f"{k}_kernel") for k in ("first", "second"))
    grid, block = grid_block(rho.shape, THREADS)
    rho1 = rho.copy()
    dims = [np.int32(n) for n in rho.shape]
    args = (rho, rho1, d, wall, room, np.float64(dt), np.float64(h), *dims)

    def step(t):
        first(grid, block, args)
        second(grid, block, args)

    return step


def rate(
    rho: cpt.NDArray,
    d: cpt.NDArray,
    wall: cpt.NDArray[cp.bool_],
    room: cpt.NDArray[cp.bool_],
    *,
    h: float,
) -> cpt.NDArray:
    """d rho / dt in the room and zero elsewhere, (nx, ny); the arguments as in `define_density_step`."""
    _validate(rho, d, wall, room)
    out = cp.empty_like(rho)
    grid, block = grid_block(rho.shape, THREADS)
    args = (rho, d, wall, room, out, np.float64(h), *[np.int32(n) for n in rho.shape])
    _module().get_function("rate_kernel")(grid, block, args)
    return out
