import itertools
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from .wave import Simulation, Source

TOL = 1e-6  # for `distribute`, so exact-boundary coordinates survive rounding


# -------------------------------------- general --------------------------------------
def threshold(
    field: cpt.NDArray,
    *,
    eta: float = 0.5,
    low: float = 0.0,
    high: float = 1.0,
    dtype: npt.DTypeLike | None = None,
) -> cpt.NDArray:
    """Snap a grey design to `low` below the threshold `eta` and `high` above it.

    `dtype` defaults to the dtype of `field`, since `cp.where` against python floats
    otherwise promotes a float32 design to float64 and the kernels read it as garbage.
    """
    snapped = cp.where(field < eta, low, high)
    if dtype is None:
        dtype = field.dtype if field.dtype.kind == "f" else snapped.dtype
    return snapped.astype(dtype)


def resample(
    signal: cpt.NDArray | npt.NDArray,
    dt: float,
    dt_new: float,
    *,
    N_new: int | None = None,
) -> cpt.NDArray | npt.NDArray:
    """Linearly resample `signal` from timestep `dt` to `dt_new`.

    Args:
        signal: samples along the leading axis, on either array module.
        dt: the timestep `signal` is sampled at.
        dt_new: the timestep to resample onto.
        N_new: number of output samples, defaulting to the original span. Pass it
            explicitly to force a common length across separately resampled signals.

    Returns:
        the resampled signal, zero past the end of the original span.
    """
    xp = cp.get_array_module(signal)
    values = xp.asarray(signal)
    steps = values.shape[0]
    if steps < 2:
        raise ValueError(f"resampling needs at least two samples, got {steps}")
    if N_new is None:
        span = (steps - 1) * dt / dt_new
        N_new = int(span + 1e-9 * max(1.0, span)) + 1

    dtype = xp.dtype(values.dtype if values.dtype.kind == "f" else xp.float64)
    t = xp.arange(N_new, dtype=dtype) * dtype.type(dt_new / dt)  # in input samples
    left = xp.clip(xp.floor(t), 0, steps - 2)
    weight = t - left
    index = left.astype(xp.int32)
    if values.ndim > 1:
        weight = weight.reshape(N_new, *(1,) * (values.ndim - 1))
    interpolated = (1 - weight) * values[index] + weight * values[index + 1]
    return interpolated * (t.reshape(weight.shape) <= steps - 1)


def _corner_weights(
    sim: Simulation, coords: npt.NDArray, shift: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Cell corners and multilinear weights of `coords` on the grid shifted by `shift`.

    Returns:
        (nodes, weights) shaped (ndim, num, 2**ndim) and (num, 2**ndim), the nodes
        array indices on the component's own grid, whose unknowns end half a cell
        short of a wall along a shifted axis.
    """
    index = np.empty_like(coords)
    for d in range(sim.ndim):
        nodal = coords[:, d] / sim.dx[d] + 1.0
        # checked in index units, where the interior runs from node 1 to Nx[d] - 2
        if nodal.min() < 1.0 - TOL or nodal.max() > sim.Nx[d] - 2.0 + TOL:
            length = (sim.Nx[d] - 3) * sim.dx[d]  # spanned by the interior nodes
            raise ValueError(
                f"axis {d} coordinate outside the domain [0, {length:g}]: "
                f"[{float(coords[:, d].min()):g}, {float(coords[:, d].max()):g}]"
            )
        # a wall coordinate on a shifted axis lands on the unknown half a cell inside
        high = sim.Nx[d] - 2.0 - (shift[d] > 0.0)
        index[:, d] = np.clip(nodal - shift[d], 1.0, high)
    base = np.stack(
        [
            np.clip(np.floor(index[:, d]), 1, sim.Nx[d] - 3 - (shift[d] > 0.0)).astype(
                np.int32
            )
            for d in range(sim.ndim)
        ]
    )
    offset = index.T - base  # (ndim, num) position inside that cell, in [0, 1]
    corners = np.array(list(itertools.product((0, 1), repeat=sim.ndim)))  # (K, ndim)
    nodes = base[:, :, None] + corners.T[:, None, :]  # (ndim, num, K)
    weights = np.ones((len(coords), len(corners)))
    for d in range(sim.ndim):
        w = offset[d][:, None]
        weights *= np.where(corners[None, :, d] == 1, w, 1.0 - w)
    return nodes, weights


class Distribution(NamedTuple):
    """Points spread onto the grid nodes around them, as `distribute` weights them."""

    nodes: cpt.NDArray[cp.int32]  # (node_rows, num * 2**ndim * ncomp) grid indices
    weights: cpt.NDArray  # (num, 2**ndim * ncomp) sim.dtype, the component fastest


def distribute(
    sim: Simulation, coords: npt.ArrayLike, *, direction: npt.ArrayLike | None = None
) -> Distribution:
    """Multilinear interpolation of `coords` onto the grid, along `direction`.

    A vector unknown drives and reads along a direction, which enters as a factor on
    the weights, so `traces` and `scatter` stay exact transposes of one another. A
    staggered unknown declares `sim.component_offsets`, and each component is then
    interpolated on its own shifted grid.

    Args:
        sim: the simulation whose grid the coordinates land on.
        coords: (num, ndim) physical coordinates, inside the domain.
        direction: (ncomp,) or (num, ncomp) components to act along, required where the
            unknown has more than one.

    Returns:
        the surrounding 2**ndim cell corners of each point and their weights.
    """
    coords = np.atleast_2d(np.asarray(coords, dtype=float))
    if coords.shape[1] != sim.ndim:
        raise ValueError(
            f"coordinates need {sim.ndim} components, not {coords.shape[1]}"
        )
    shifts = sim.component_offsets
    if shifts is None:
        shifts = np.zeros((sim.ncomp, sim.ndim))

    # a scalar unknown takes the weights as they are
    if direction is None:
        if sim.ncomp > 1:
            raise ValueError(f"a {sim.ncomp}-component unknown needs a direction")
        nodes, weights = _corner_weights(sim, coords, shifts[0])
        return Distribution(
            cp.asarray(nodes.reshape(sim.ndim, -1), dtype=cp.int32),
            cp.asarray(weights, dtype=sim.dtype),
        )

    # a direction per coordinate, one component each
    n = np.atleast_2d(np.asarray(direction, dtype=float))
    if n.shape[1] != sim.ncomp:
        raise ValueError(f"direction needs {sim.ncomp} components, not {n.shape[1]}")
    if len(n) == 1:
        n = np.repeat(n, len(coords), axis=0)
    if len(n) != len(coords):
        raise ValueError(f"{len(n)} directions for {len(coords)} coordinates")

    # each component on its own shifted grid, its weights scaled by the direction
    per = [_corner_weights(sim, coords, shifts[c]) for c in range(sim.ncomp)]
    weights = np.stack([w for _, w in per], axis=2) * n[:, None, :]
    weights = weights.reshape(len(coords), -1)
    nodes = np.stack([nodes for nodes, _ in per], axis=3)  # (ndim, num, K, ncomp)
    if sim.node_rows == sim.ndim:
        # a single component needs no row of its own, so the direction is a scale
        return Distribution(
            cp.asarray(nodes.reshape(sim.ndim, -1), dtype=cp.int32),
            cp.asarray(weights, dtype=sim.dtype),
        )
    # the component runs fastest, so one column per (coordinate, corner, component)
    component = np.broadcast_to(
        np.arange(sim.ncomp)[None, None, None, :], (1, *nodes.shape[1:])
    )
    rows = np.concatenate((component, nodes), axis=0)
    return Distribution(
        cp.asarray(rows.reshape(sim.node_rows, -1), dtype=cp.int32),
        cp.asarray(weights, dtype=sim.dtype),
    )


def point_source(
    sim: Simulation,
    coords: npt.ArrayLike,
    signal: cpt.NDArray | npt.NDArray,
    *,
    direction: npt.ArrayLike | None = None,
) -> Source:
    """Build a `Source` injecting `signal` at `coords`, distributed by `distribute`.

    Args:
        sim: the simulation the source fires into.
        coords: (num, ndim) physical coordinates of the point sources.
        signal: one (N,) trace broadcast to every coordinate, or (N, num) one each.

    Returns:
        the `Source`, its signal divided by the cell volume so the amplitude is
        independent of the grid spacing.
    """
    nodes, weights = distribute(sim, coords, direction=direction)
    count = weights.shape[0]
    signal = cp.asarray(signal, dtype=sim.dtype)
    if signal.ndim == 1:
        signal = cp.broadcast_to(signal[:, None], (signal.shape[0], count))
    if signal.shape[1] != count:
        raise ValueError(f"{signal.shape[1]} signal columns for {count} sources")
    columns = (signal[:, :, None] * weights).reshape(signal.shape[0], -1)
    return Source(
        nodes, cp.ascontiguousarray(columns / np.prod(sim.dx), dtype=sim.dtype)
    )


def collect_source(
    sim: Simulation,
    coords: npt.ArrayLike,
    columns: cpt.NDArray,
    *,
    direction: npt.ArrayLike | None = None,
) -> cpt.NDArray:
    """Transpose of `point_source`: an (N, num * 2**ndim) node gradient onto `coords`.

    Args:
        sim: the simulation the columns were injected into.
        coords: (num, ndim) physical coordinates the source was built from.
        columns: the derivative with respect to the node columns `point_source` made.

    Returns:
        the (N, num) derivative with respect to the signal of each coordinate.
    """
    _, weights = distribute(sim, coords, direction=direction)
    columns = columns.reshape(columns.shape[0], len(weights), -1)
    # cast, since dividing a float32 record by a float64 cell volume would promote it
    return (columns * weights).sum(2) / sim.dtype(np.prod(sim.dx))


def shots(
    sim: Simulation,
    coords: npt.ArrayLike,
    signal: cpt.NDArray | npt.NDArray,
    *,
    direction: npt.ArrayLike | None = None,
) -> list[Source]:
    """One single-coordinate `Source` per coordinate: the shot list of an inversion"""
    return [
        point_source(sim, c, signal, direction=direction) for c in np.atleast_2d(coords)
    ]
