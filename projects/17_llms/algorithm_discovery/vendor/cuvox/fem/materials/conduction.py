import numpy as np

from ..elements import Law, Material, gradient_matrix


def isotropic(ndim: int) -> Material:
    """Isotropic conduction of a unit conductivity in `ndim` dimensions (Poisson's equation)."""
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")
    return Material(1, gradient_matrix, tuple(map(tuple, np.eye(ndim).tolist())))


def p_laplace(ndim: int, p: float, eps: float) -> Law:
    """Nonlinear conduction of the energy (eps^2 + |grad u|^2)^(p / 2) / p of a unit coefficient (the regularized p-Laplacian)."""
    if not (p > 1 and eps > 0):
        raise ValueError(f"p must be > 1 and eps > 0, got {p}, {eps}")
    linear = isotropic(ndim)
    C = eps ** (p - 2) * np.eye(ndim)
    return Law(
        ndim,
        "p_laplace.cuh",
        (("P_EXP", p), ("EPS", eps)),
        linear._replace(C=tuple(map(tuple, C.tolist()))),
    )
