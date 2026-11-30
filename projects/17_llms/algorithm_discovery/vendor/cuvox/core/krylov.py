from collections.abc import Callable
from typing import NamedTuple

from .backend import cp, cpt


class Linear(NamedTuple):
    """The result of a linear solver."""

    x: cpt.NDArray  # the solution, shaped as the load; a buffer of the solver's
    iterations: int  # Krylov iterations, 0 for a direct solve
    negative: bool  # stopped at a direction of negative curvature


class NoConvergence(RuntimeError):
    """A Krylov solver did not reach its tolerance in its iterations."""


# ----------------------------------- linear solvers ----------------------------------
def pcg(
    apply: Callable[[cpt.NDArray, cpt.NDArray], float],
    precondition: Callable[[cpt.NDArray], cpt.NDArray],
    b: cpt.NDArray,
    eta: float,
    *,
    maxiter: int = 2000,
) -> Linear:
    """Flexible preconditioned CG from 0 to |r| <= `eta` |b|, truncated at negative curvature (Steihaug): the iterate so far, or M b at the first direction, both descent directions.

    Args:
        apply: `apply(x, out)` writes A x into `out` and returns x . out (a fused kernel
            may sum it on the way).
        precondition: `precondition(r)` returns M r, M symmetric positive definite near
            A^-1, in a buffer the next call may reuse.
        b: the load, a contiguous device array of the vectors' dtype.
        eta: the relative residual stop.
        maxiter: iterations at most, NoConvergence beyond.
    """
    if not (eta >= 0 and maxiter >= 1):
        raise ValueError(f"eta must be >= 0 and maxiter >= 1, got {eta}, {maxiter}")
    x, r, p, q = (cp.empty_like(b) for _ in range(4))

    # x = 0, r = b, the first direction M b
    x.fill(0)
    cp.copyto(r, b)
    stop = eta * float(cp.linalg.norm(b))
    z = precondition(r)
    cp.copyto(p, z)
    rz = float(cp.vdot(r, z))
    for k in range(1, maxiter + 1):
        # the step along p, none at negative curvature
        pq = apply(p, q)
        if not pq > 0:
            if k == 1:
                cp.copyto(x, p)
            return Linear(x, k, True)

        # the step, and the stop on |r|
        alpha = rz / pq
        x += alpha * p
        r -= alpha * q
        if float(cp.linalg.norm(r)) <= stop:
            return Linear(x, k, False)

        # beta = z . (r - r_old) / rz_old, r - r_old = -alpha q
        z = precondition(r)
        rz_next, qz = float(cp.vdot(r, z)), float(cp.vdot(q, z))
        p *= -alpha * qz / rz
        p += z
        rz = rz_next
    raise NoConvergence(f"pcg did not reach eta {eta} in {maxiter} iterations")
