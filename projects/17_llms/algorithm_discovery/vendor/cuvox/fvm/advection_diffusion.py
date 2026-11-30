import math

from ..core.backend import cp, cpt, cspla


def neighbour_coefficients(
    gx: cpt.NDArray,
    gy: cpt.NDArray,
    ax: cpt.NDArray,
    ay: cpt.NDArray,
    diffusivity: float,
    h: float,
) -> cpt.NDArray:
    """Coefficients of the four neighbours of every cell, central faces in the advective form.

    Args:
        gx: (n + 1, m) conductances of the axis-0 faces, 1 open and 0 closed.
        gy: (n, m + 1) conductances of the axis-1 faces.
        ax: (n + 1, m) velocities on the axis-0 faces.
        ay: (n, m + 1) velocities on the axis-1 faces.
        diffusivity: the diffusion coefficient.
        h: the cell size.

    Returns:
        (4, n, m) coefficients of the neighbours up and down axis 0, then up and down
        axis 1, all non-negative while the cell Peclet number stays below 2.
    """
    D = diffusivity
    return cp.stack(
        [
            D * gx[1:] / h**2 - ax[1:] / (2 * h),
            D * gx[:-1] / h**2 + ax[:-1] / (2 * h),
            D * gy[:, 1:] / h**2 - ay[:, 1:] / (2 * h),
            D * gy[:, :-1] / h**2 + ay[:, :-1] / (2 * h),
        ]
    )


def scaled_operator(weights: cpt.NDArray) -> cspla.LinearOperator:
    """The rows over their diagonal: a cell less its four neighbours weighted by `weights`.

    Args:
        weights: (4, n, m) neighbour weights in the order of `neighbour_coefficients`,
            zero in the rows of held cells; the neighbours beyond the edges are zero.

    Returns:
        the operator on raveled (n * m,) cell fields.
    """
    shape = weights.shape[1:]
    size = math.prod(shape)

    def matvec(c: cpt.NDArray) -> cpt.NDArray:
        p = cp.pad(c.reshape(shape), 1)
        nb = (
            weights[0] * p[2:, 1:-1]
            + weights[1] * p[:-2, 1:-1]
            + weights[2] * p[1:-1, 2:]
            + weights[3] * p[1:-1, :-2]
        )
        return c - nb.ravel()

    return cspla.LinearOperator((size, size), matvec=matvec, dtype=weights.dtype)
