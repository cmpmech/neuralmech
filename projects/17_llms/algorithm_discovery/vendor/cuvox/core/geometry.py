"""Boolean region masks on a grid, and random porous solids

Every mask helper takes the `coords` returned by `grid_coords` or `Grid.centres` and an
optional `out` mask to accumulate into: it is created when omitted
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .backend import cp, cpt, ndi


# -------------------------------------- helpers --------------------------------------
def _accumulate(
    mask: cpt.NDArray[cp.bool_], out: cpt.NDArray[cp.bool_] | None
) -> cpt.NDArray[cp.bool_]:
    if out is None:
        return mask
    out |= mask
    return out


def _empty(
    coords: Sequence[cpt.NDArray], out: cpt.NDArray[cp.bool_] | None
) -> cpt.NDArray[cp.bool_]:
    return cp.zeros(coords[0].shape, dtype=bool) if out is None else out


def ellipse(
    coords: Sequence[cpt.NDArray],
    center: Sequence[float],
    radii: Sequence[float],
    angle: float = 0.0,
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """Interior of the ellipse with semi-axes `radii`, rotated by `angle` radians"""
    if len(coords) != 2:
        raise ValueError(f"coords needs 2 axes, not {len(coords)}")
    dx = coords[0] - center[0]
    dy = coords[1] - center[1]
    if angle:
        cos, sin = math.cos(angle), math.sin(angle)
        dx, dy = cos * dx + sin * dy, cos * dy - sin * dx
    return _accumulate((dx / radii[0]) ** 2 + (dy / radii[1]) ** 2 < 1.0, out)


def circle(
    coords: Sequence[cpt.NDArray],
    center: Sequence[float],
    radius: float,
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """Interior of the circle of radius `radius`"""
    return ellipse(coords, center, (radius, radius), out=out)


def circles(
    coords: Sequence[cpt.NDArray],
    centers: npt.ArrayLike,
    radius: float,
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """Union of equal-radius circles, one per row of `centers`, in any dimension.

    Args:
        coords: the grid the mask is built on.
        centers: (num, ndim) physical centers, as `line` returns them.
        radius: the radius shared by all of them.
        out: mask to accumulate into, created when omitted.

    Returns:
        the accumulated mask, true within `radius` of any center.
    """
    pairs = [(center, radius) for center in np.atleast_2d(centers)]
    return circles_and_squares(coords, pairs, (), out)


def box(
    coords: Sequence[cpt.NDArray],
    center: Sequence[float],
    sizes: Sequence[float],
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """Interior of the axis-aligned box with side lengths `sizes`, boundary included"""
    inside = None
    for x, c, size in zip(coords, center, sizes):
        slab = cp.abs(x - c) <= 0.5 * size
        inside = slab if inside is None else inside & slab
    return _accumulate(inside, out)


def circles_and_squares(
    coords: Sequence[cpt.NDArray],
    circles: Sequence[tuple[Sequence[float], float]],
    squares: Sequence[tuple[Sequence[float], float]],
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """Union of circles (center, radius) and squares (center, half side), in any dimension"""
    for center, _ in (*circles, *squares):
        if len(center) != len(coords):
            raise ValueError(f"a center needs {len(coords)} coordinates, not {center}")
    out = _empty(coords, out)
    for center, radius in circles:
        out |= sum((x - c) ** 2 for x, c in zip(coords, center)) < radius**2
    for center, half in squares:
        box(coords, center, (2 * half,) * len(coords), out)
    return out


def rectangle(
    coords: Sequence[cpt.NDArray],
    center: Sequence[float],
    sizes: Sequence[float],
    angle: float = 0.0,
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """Interior of the rectangle with side lengths `sizes`, rotated by `angle` radians"""
    if len(coords) != 2:
        raise ValueError(f"coords needs 2 axes, not {len(coords)}")
    dx = coords[0] - center[0]
    dy = coords[1] - center[1]
    if angle:
        cos, sin = math.cos(angle), math.sin(angle)
        dx, dy = cos * dx + sin * dy, cos * dy - sin * dx
    inside = (cp.abs(dx) <= 0.5 * sizes[0]) & (cp.abs(dy) <= 0.5 * sizes[1])
    return _accumulate(inside, out)


def stacked_circles(
    coords: Sequence[cpt.NDArray],
    count: int,
    radius: float,
    span: tuple[float, float],
    center: float | Sequence[float],
    axis: int = 0,
    ratio: float = 0.5,
    order: str | None = "descending",
    out: cpt.NDArray[cp.bool_] | None = None,
) -> cpt.NDArray[cp.bool_]:
    """A row of geometrically shrinking circles, evenly gapped along one axis.

    Args:
        coords: the grid the mask is built on.
        count: how many circles to place.
        radius: the largest radius, which `ratio` shrinks from.
        span: (start, end) along `axis` the row is fitted into, tangent to both ends.
        center: the coordinate on each of the other axes.
        axis: the axis the circles are stacked along.
        ratio: factor between consecutive radii.
        order: `descending` or `ascending` along the axis, or None for equal radii.
        out: mask to accumulate into, created when omitted.

    Returns:
        the accumulated mask, true inside the circles.
    """
    if order not in (None, "ascending", "descending"):
        raise ValueError("order must be 'descending', 'ascending' or None")
    if order is None:
        radii = [radius] * count
    else:
        radii = [radius * ratio**i for i in range(count)]
    if order == "ascending":
        radii.reverse()

    length = span[1] - span[0]
    gap = (length - 2.0 * sum(radii)) / (count - 1) if count > 1 else 0.0
    if gap < 0.0:
        raise ValueError(
            f"{count} circles of radius {radius} and ratio {ratio} do not fit "
            f"into a span of {length}"
        )

    others = np.atleast_1d(center).tolist()  # the nonstacking axes, in order
    if len(others) != len(coords) - 1:
        raise ValueError(f"center needs {len(coords) - 1} coordinate(s), not {others}")

    out = _empty(coords, out)
    position = span[0] + radii[0]
    for i, r in enumerate(radii):
        if i:
            position += radii[i - 1] + gap + r
        origin = others.copy()
        origin.insert(axis % len(coords), position)
        circle(coords, origin, r, out)
    return out


def nodes(mask: cpt.NDArray[cp.bool_]) -> cpt.NDArray[cp.int32]:
    """The (ndim, count) grid indices `mask` selects, as the kernels take them"""
    return cp.stack(cp.nonzero(mask)).astype(cp.int32)


# ------------------------------------ porous media -----------------------------------
def random_pores(
    ndim: int, resolution: int, porosity: float, radii: tuple[float, float], seed: int
) -> cpt.NDArray[cp.bool_]:
    """The solid voxels of the unit square or cube around random pores, placed without overlap.

    Args:
        ndim: 2 (circles) or 3 (spheres).
        resolution: voxels per axis.
        porosity: the pore fraction aimed at, overlaps with the domain edges included.
        radii: (smallest, largest) radius; radii are uniform in between, placed largest first.
        seed: of the random sequential addition.

    Returns:
        (resolution,) * ndim booleans, True in the solid.
    """
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")
    if not (porosity >= 0 and porosity < 1):
        raise ValueError(f"porosity must lie in [0, 1), got {porosity}")
    if not (radii[0] > 0 and radii[0] <= radii[1]):
        raise ValueError(f"radii must be 0 < smallest <= largest, got {radii}")

    # the pore count from the mean pore size of uniform radii
    rng = np.random.default_rng(seed)
    r0, r1 = radii
    moment = sum(r0**k * r1 ** (ndim - k) for k in range(ndim + 1)) / (ndim + 1)
    size = math.pi ** (ndim / 2) / math.gamma(ndim / 2 + 1) * moment
    radii = -np.sort(-rng.uniform(r0, r1, round(porosity / size)))

    # random sequential addition, no overlaps
    centers = np.empty((radii.size, ndim))
    for i, radius in enumerate(radii):
        for _ in range(10_000):  # tries, then give up (no room left)
            centers[i] = rng.random(ndim)
            distance = np.sqrt(((centers[:i] - centers[i]) ** 2).sum(axis=1))
            if np.all(distance >= radii[:i] + radius):
                break
        else:
            raise ValueError(f"no room for pore {i + 1} of {radii.size}")

    # the voxel centres outside every pore, a pore tested in its bounding box only
    h = 1 / resolution
    axis = (cp.arange(resolution, dtype=cp.float32) + 0.5) * h
    solid = cp.ones((resolution,) * ndim, cp.bool_)
    for center, radius in zip(centers, radii):
        lo = np.clip(np.floor((center - radius) / h).astype(int), 0, resolution)
        hi = np.clip(np.ceil((center + radius) / h).astype(int), 0, resolution)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        square = 0
        for d, (s, c) in enumerate(zip(box, center)):
            square = square + ((axis[s] - c) ** 2).reshape(
                (-1,) + (1,) * (ndim - d - 1)
            )
        solid[box] &= square > radius**2
    return solid


class Balls(NamedTuple):
    """Balls in a box (`random_balls`)."""

    centers: npt.NDArray[np.float64]  # (count, ndim)
    radii: npt.NDArray[np.float64]  # (count,)


def random_balls(
    extent: Sequence[float],
    count: int,
    radii: tuple[float, float],
    gap: float,
    rng: np.random.Generator,
) -> Balls:
    """`count` balls in the periodic box `extent`, placed by random sequential addition at least `gap` apart.

    Each try draws a centre uniform in the box, then a radius uniform in `radii`, from
    `rng`, and keeps the ball if more than `gap` separates it from every ball kept, across
    the periodic faces too. Raises ValueError where 10000 tries in a row find no room.
    """
    if not (radii[0] > 0 and radii[0] <= radii[1]):
        raise ValueError(f"radii must be 0 < smallest <= largest, got {radii}")
    if not gap >= 0:
        raise ValueError(f"gap must be >= 0, got {gap}")
    half = np.asarray(extent) / 2
    centers, radius = np.empty((count, len(extent))), np.empty(count)
    for i in range(count):
        for _ in range(10_000):  # tries, then give up (no room left)
            centers[i], radius[i] = rng.uniform(0, extent), rng.uniform(*radii)
            # the nearest image of each ball kept
            offset = (centers[:i] - centers[i] + half) % extent - half
            if np.all(np.linalg.norm(offset, axis=1) > radius[:i] + radius[i] + gap):
                break
        else:
            raise ValueError(f"no room for ball {i + 1} of {count}")
    return Balls(centers, radius)


def spanning(solid: cpt.NDArray[cp.bool_], axis: int = -1) -> cpt.NDArray[cp.bool_]:
    """The parts of `solid` that touch both faces normal to `axis`, the rest removed."""
    parts, _ = ndi.label(solid)
    low, high = parts.take(0, axis=axis), parts.take(-1, axis=axis)
    both = cp.intersect1d(cp.unique(low), cp.unique(high))
    return cp.isin(parts, both[both > 0])
