from collections.abc import Callable

from ..core.backend import cp, cpt


def flat_cells(solid: cpt.NDArray[cp.bool_]) -> cpt.NDArray[cp.bool_]:
    """Solid cells and their axis-0 neighbours, held at zero slope, one ghost padded."""
    padded = cp.pad(solid, ((1, 1), (0, 0)))
    return padded | cp.roll(padded, 1, axis=0) | cp.roll(padded, -1, axis=0)


def muscl_rate(
    c_padded: cpt.NDArray,
    a: cpt.NDArray,
    flat: cpt.NDArray[cp.bool_],
    h: float,
) -> cpt.NDArray:
    """The rate -a dc/dx along axis 0, upwind from MUSCL faces with superbee slopes.

    Args:
        c_padded: (n + 4, m) cell values, two ghost cells on either side.
        a: (n + 1, m) face velocities, zero on closed faces.
        flat: (n + 2, m) cells, one ghost on either side, held at zero slope.
        h: the cell size.

    Returns:
        the (n, m) rate in the advective form, which keeps a constant constant.
    """
    d = cp.diff(c_padded, axis=0)
    dl, dr = d[:-1], d[1:]
    s = cp.maximum(cp.minimum(2 * abs(dl), abs(dr)), cp.minimum(abs(dl), 2 * abs(dr)))
    s = cp.where((dl * dr > 0) & ~flat, cp.sign(dl) * s, 0)
    c = c_padded[1:-1]
    face = cp.where(a >= 0, c[:-1] + s[:-1] / 2, c[1:] - s[1:] / 2)
    return -(a[1:] * (face[1:] - c[1:-1]) - a[:-1] * (face[:-1] - c[1:-1])) / h


def define_transport(
    ax: cpt.NDArray,
    ay: cpt.NDArray,
    solid: cpt.NDArray[cp.bool_],
    h: float,
    *,
    inflow: float = 0.0,
) -> Callable[[cpt.NDArray], cpt.NDArray]:
    """The transport rate of a cell field in the face velocities `ax` and `ay`.

    Args:
        ax: (n + 1, m) velocities on the axis-0 faces, zero on closed ones.
        ay: (n, m + 1) velocities on the axis-1 faces, zero on closed ones.
        solid: (n, m) cells outside the flow, where the slopes are held flat.
        h: the cell size.
        inflow: the value beyond the axis-0 low face; the other faces copy their edge cells.

    Returns:
        `rate(c)`, the (n, m) rate of an (n, m) cell field.
    """
    flat_x, flat_y = flat_cells(solid), flat_cells(solid.T)

    def rate(c: cpt.NDArray) -> cpt.NDArray:
        cx = cp.pad(c, ((2, 2), (0, 0)), mode="edge")
        cx[:2] = inflow
        cy = cp.pad(c, ((0, 0), (2, 2)), mode="edge").T
        return muscl_rate(cx, ax, flat_x, h) + muscl_rate(cy, ay.T, flat_y, h).T

    return rate


def heun(
    rate: Callable[[cpt.NDArray], cpt.NDArray], c: cpt.NDArray, dt: float
) -> cpt.NDArray:
    """One step of Heun's method, which keeps the superbee scheme bounded."""
    c1 = c + dt * rate(c)
    return (c + c1 + dt * rate(c1)) / 2
