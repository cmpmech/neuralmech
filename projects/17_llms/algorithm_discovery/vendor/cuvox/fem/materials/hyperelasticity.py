from ..elements import Law
from .elasticity import at_rest, lame


def neo_hooke(ndim: int, nu: float) -> Law:
    """Compressible neo-Hooke of a unit Young's modulus and Poisson's ratio `nu`, plane strain in 2D."""
    linear = at_rest(ndim, nu)
    lam, mu = lame(nu)
    return Law(ndim, "neo_hooke.cuh", (("LAMBDA", lam), ("MU", mu)), linear)


def saint_venant_kirchhoff(ndim: int, nu: float) -> Law:
    """St. Venant-Kirchhoff of a unit Young's modulus and Poisson's ratio `nu`, plane strain in 2D."""
    linear = at_rest(ndim, nu)
    lam, mu = lame(nu)
    return Law(
        ndim, "saint_venant_kirchhoff.cuh", (("LAMBDA", lam), ("MU", mu)), linear
    )
