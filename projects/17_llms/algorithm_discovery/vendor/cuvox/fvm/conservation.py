"""Hyperbolic conservation laws on the cells of a grid: MUSCL faces, Riemann fluxes, Heun steps.

A law is a CUDA header of its own (`kernels/laws`: flux, wall state, wave speed) compiled
into one skeleton: minmod-limited face states, flat next to walls and at the array's edge,
the law's flux through every face of a stepped cell, and the two stages of SSP-RK2 (Heun).
Every cell is of one kind: a wall, a stepped cell, a held cell, or an outflow cell that
copies its stepped neighbour after each stage. A step allocates nothing, so
`core.graphs` replays it.
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..core.backend import cp, cpt
from ..core.graphs import define_march
from ..core.lattice import grid_block
from .cells import THREADS, check, check_inner, compiled

KERNEL_DIR = Path(__file__).parent / "kernels"
HELD, WALL, STEPPED, OUTFLOW = 0, 1, 2, 4  # the cell kinds
TIME, DT, STOP, SPEED, STEPS = range(5)  # the slots of a clock
LOOK = 4096  # steps at most between two reads of an adaptive clock


# ---------------------------------------- laws ---------------------------------------
class Law(NamedTuple):
    """A conservation law: its header in `kernels/laws` and the constants defined before it."""

    source: str  # .cuh defining NC, flux, wall and speed
    components: int  # conserved components per cell, NC
    constants: tuple[tuple[str, float], ...]  # (name, value)


def burgers(direction: tuple[float, float]) -> Law:
    """Burgers' equation u_t + div(e u^2 / 2) = 0 along `direction` e, both components >= 0; walls hold their u."""
    if len(direction) != 2 or not all(e >= 0 for e in direction):
        raise ValueError(f"direction needs two components >= 0, not {direction}")
    return Law("burgers.cuh", 1, (("EX", direction[0]), ("EY", direction[1])))


def shallow_water(gravity: float) -> Law:
    """The shallow water equations of (h, hu, hv) on a flat bed, HLLC; walls mirror the water."""
    if not gravity > 0:
        raise ValueError(f"gravity must be positive, not {gravity}")
    return Law("shallow_water.cuh", 3, (("GRAVITY", gravity),))


def euler(gamma: float) -> Law:
    """The Euler equations of an ideal gas, (rho, rho u, rho v, E), HLLC; walls mirror the gas."""
    if not gamma > 1:
        raise ValueError(f"gamma must exceed 1, not {gamma}")
    return Law("euler.cuh", 4, (("GAMMA", gamma),))


# -------------------------------------- helpers --------------------------------------
def _module(law: Law) -> cp.RawModule:
    """The skeleton with the law's header, without fused multiply-adds."""
    defines = "".join(f"#define {k} ({float(v)!r})\n" for k, v in law.constants)
    code = (
        defines
        + (KERNEL_DIR / "laws" / law.source).read_text()
        + (KERNEL_DIR / "conservation.cu").read_text()
    )
    kinds = {"WALL": WALL, "STEPPED": STEPPED, "OUTFLOW": OUTFLOW}
    slots = {"TIME": TIME, "DT": DT, "STOP": STOP, "SPEED": SPEED, "STEPS": STEPS}
    flags = [f"-D{k}={v}" for k, v in {**kinds, **slots}.items()]
    return compiled(code, ("--fmad=false", *flags))


def _validate(law: Law, U: cpt.NDArray, cells: cpt.NDArray[cp.uint8]) -> None:
    if cells.ndim != 2:
        raise ValueError(f"cells must be 2D, not of shape {cells.shape}")
    check("cells", cells, cells.shape, cp.uint8)
    check("U", U, (law.components, *cells.shape), cp.float64)
    if not bool(cp.isin(cells, cp.asarray([HELD, WALL, STEPPED, OUTFLOW])).all()):
        raise ValueError("cells holds a kind other than HELD, WALL, STEPPED, OUTFLOW")

    # the neighbours a stepped and an outflow cell need
    stepped = cells == STEPPED
    check_inner("stepped", stepped)
    p = cp.pad(stepped, 1).astype(cp.int32)
    count = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    if bool(((cells == OUTFLOW) & (count != 1)).any()):
        raise ValueError("every outflow cell needs exactly one stepped neighbour")


def _define_stages(
    law: Law, U: cpt.NDArray, cells: cpt.NDArray[cp.uint8], h: float, clock: cpt.NDArray
) -> tuple[cp.RawModule, Callable[[], None]]:
    """The module of `law` and the four launches of a Heun step of `U` by the clock's dt."""
    _validate(law, U, cells)
    module = _module(law)
    faces, first, second = (
        module.get_function(f"{k}_kernel") for k in ("faces", "first", "second")
    )
    grid, block = grid_block(cells.shape, THREADS)

    # the stage state, the face fluxes per axis, and the argument lists
    U1 = U.copy()
    F = cp.zeros((2, *U.shape))
    dims = [np.int32(n) for n in cells.shape]
    h = np.float64(h)
    args = (
        (U, cells, F, clock, *dims),
        (U, U1, F, cells, clock, h, *dims),
        (U1, cells, F, clock, *dims),
        (U, U1, F, cells, clock, h, *dims),
    )

    def stages():
        for kernel, a in zip((faces, first, faces, second), args):
            kernel(grid, block, a)

    return module, stages


# ----------------------------------- time marching -----------------------------------
class Clocked(NamedTuple):
    """A step whose time step comes from the states, and its clock."""

    step: Callable[[int], None]  # one step, t ignored
    clock: cpt.NDArray  # (5,) float64: TIME, DT of the last step, STOP, SPEED, STEPS


def define_heun(
    law: Law, U: cpt.NDArray, cells: cpt.NDArray[cp.uint8], *, h: float, dt: float
) -> Callable[[int], None]:
    """`step(t)`: an SSP-RK2 (Heun) step of the cell states `U` by `dt`, in place.

    Args:
        law: the conservation law.
        U: (components, nx, ny) float64 cell states, axis 1 contiguous.
        cells: (nx, ny) uint8 kinds, HELD, WALL, STEPPED or OUTFLOW.
        h: the cell size.
        dt: the time step.
    """
    if not dt > 0:
        raise ValueError(f"dt must be positive, not {dt}")
    clock = cp.asarray([0.0, dt, math.inf, 0.0, 0.0])
    _, stages = _define_stages(law, U, cells, h, clock)

    def step(t):
        stages()

    return step


def define_adaptive_heun(
    law: Law, U: cpt.NDArray, cells: cpt.NDArray[cp.uint8], *, h: float, cfl: float
) -> Clocked:
    """An SSP-RK2 step of `U` in place by dt = min(`cfl` h / s, stop - t), s the largest speed.

    The speed is the law's over all cells, walls and held cells included. `U`, `cells` and
    `h` as in `define_heun`; `evolve_until` sets the stop, and the steps past it are empty.
    """
    if not cfl > 0:
        raise ValueError(f"cfl must be positive, not {cfl}")
    clock = cp.zeros(5)
    module, stages = _define_stages(law, U, cells, h, clock)
    speed, tick = (module.get_function(f"{k}_kernel") for k in ("speed", "clock"))
    grid, block = grid_block(cells.shape, THREADS)
    speed_args = (U, clock, *[np.int32(n) for n in cells.shape])
    tick_args = (clock, np.float64(cfl * h))

    def step(t):
        speed(grid, block, speed_args)
        tick((1,), (1,), tick_args)
        stages()

    return Clocked(step, clock)


def evolve_until(run: Clocked, stop: float) -> int:
    """Step `run` until its clock reaches `stop`; the steps taken since its start.

    The clock is read every `LOOK` steps at most, or after the steps the last dt leaves.
    Raises RuntimeError where the time step vanishes (a speed of NaN or infinity).
    """
    if not stop >= float(run.clock[TIME]):
        raise ValueError(f"stop {stop} is before t = {float(run.clock[TIME])}")
    run.clock[STOP] = stop
    advance = define_march(run.step)

    # batches of the steps the last dt leaves, a first one of a single step
    steps = 1
    while True:
        advance(0, steps)
        clock = cp.asnumpy(run.clock)
        if clock[TIME] >= stop:
            return int(clock[STEPS])
        if not (math.isfinite(clock[TIME]) and clock[DT] > 0):
            raise RuntimeError(f"the time step vanished at t = {clock[TIME]}")
        steps = min(math.ceil((stop - clock[TIME]) / clock[DT]), LOOK)
