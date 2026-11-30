from ..elements import Law
from .elasticity import at_rest, lame


def j2(ndim: int, nu: float, yield_stress: float, hardening: float) -> Law:
    """J2 plasticity with linear isotropic hardening at small strain, of a unit Young's modulus, plane strain in 2D.

    The yield stress and the hardening modulus are relative to Young's modulus. Its history
    per Gauss point is the plastic strain (11, 22, 33, then 12 in 2D; 23, 13, 12 in 3D,
    tensor components) and the accumulated plastic strain alpha, last.
    """
    linear = at_rest(ndim, nu)
    if not (yield_stress > 0 and hardening >= 0):
        raise ValueError(
            f"yield_stress must be > 0 and hardening >= 0, got {yield_stress}, {hardening}"
        )
    constants = (
        ("MU", lame(nu)[1]),
        ("BULK", 1 / (3 * (1 - 2 * nu))),
        ("YIELD", yield_stress),
        ("HARDENING", hardening),
    )
    return Law(ndim, "j2.cuh", constants, linear, state=5 if ndim == 2 else 7)
