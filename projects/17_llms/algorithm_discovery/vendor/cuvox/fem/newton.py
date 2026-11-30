"""Newton-Krylov for nonlinear problems R(u) = lambda f, and path following in lambda.

A problem is any object with `residual(u, out)` (R(u) at the free dofs into `out`; returns
a `Balance`: the energy, inf where u is inadmissible, nan for a problem without one, and
the |R| that rounding leaves), `apply(u, x, out, red, slot)` (out = dR/du x at the free
dofs, red[slot] = x . out), `precondition(r)` and, for `direct` and `LaggedLU`,
`assemble(u)` and `free_dofs`. Vectors are contiguous device arrays (fp32 or fp64), flat
or (nf, *nodes), zero off the free dofs, except u, which holds the prescribed values
there. A linear solver is a value `solve(problem, u, b, eta) -> Linear` that solves
dR/du x = b (`generic_pcg`, `direct`, `LaggedLU`, `nonlinear.TangentCG`).
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse.linalg as spla

from ..core.backend import ON_GPU, cp, cpt
from ..core import krylov
from ..core.krylov import Linear
from .multigrid import POINTWISE_BLOCKS, reduction_buffer

ARMIJO = 1e-4  # sufficient decrease of the merit along a step
SHORTEST = 2**-20  # the shortest step of a line search
STALL = 1e-5  # |R| / |R_0| below which a full step that does not halve |R| ends Newton
FLOOR = 10.0  # Newton stops at |R| <= FLOOR times the floor of the residual pass
FORCING = 1e-2  # the loosest Krylov tolerance of a Newton step, min(FORCING, sqrt(|R| / |R_0|))
GROWTH = 1.5  # of a load step after one of at most 4 Newton iterations


class Balance(NamedTuple):
    """What a problem's residual pass returns beside R."""

    energy: float  # inf where u is inadmissible, nan for a problem without an energy
    floor: float  # |R| that the rounding of the pass leaves, 0 if unknown


class Step(NamedTuple):
    """The result of `newton`."""

    iterations: int  # Newton iterations
    krylov: list[int]  # Krylov iterations per Newton iteration
    residual: float  # |R - lambda f| at the free dofs at the end
    energy: float  # at the end, less the work of lambda f; nan without an energy


class NoEquilibrium(RuntimeError):
    """Newton found no equilibrium: too many iterations, or no admissible step."""


# ----------------------------------- linear solvers ----------------------------------
def _flat(v: cpt.NDArray | None) -> cpt.NDArray | None:
    """A flat view of the contiguous `v` (a model's (nf, *nodes) or flat vector), None stays None."""
    if v is None:
        return None
    if not v.flags.c_contiguous:
        raise ValueError(f"vectors must be contiguous, got strides {v.strides}")
    return v.reshape(-1)


def generic_pcg(*, maxiter: int = 2000) -> Callable[..., Linear]:
    """`cuvox.core.krylov.pcg` on the tangent at u, NoEquilibrium where it does not converge."""
    red = reduction_buffer(POINTWISE_BLOCKS)

    def solve(problem, u: cpt.NDArray, b: cpt.NDArray, eta: float) -> Linear:
        def apply(x: cpt.NDArray, out: cpt.NDArray) -> float:
            problem.apply(u, x, out, red, 0)
            return float(red[0])

        try:
            return krylov.pcg(apply, problem.precondition, b, eta, maxiter=maxiter)
        except krylov.NoConvergence as error:
            raise NoEquilibrium(str(error)) from error

    return solve


def direct(*, transpose: bool = False) -> Callable[..., Linear]:
    """A sparse LU of the assembled tangent on the host, exact whatever eta (small problems, nonsymmetric tangents); with `transpose` of its transpose (adjoints)."""

    def solve(problem, u: cpt.NDArray, b: cpt.NDArray, eta: float) -> Linear:
        K, free = problem.assemble(u), problem.free_dofs
        K = K.T if transpose else K
        K = (K.get() if ON_GPU else K).tocsc()  # cupyx's sparse matrix to scipy's
        x = cp.zeros_like(b)
        x[free] = cp.asarray(spla.spsolve(K, cp.asnumpy(b[free]).astype(np.float64)))
        return Linear(x, 0, False)

    return solve


def fgmres(
    apply: Callable[[cpt.NDArray, cpt.NDArray], None],
    precondition: Callable[[cpt.NDArray], cpt.NDArray],
    b: cpt.NDArray,
    eta: float,
    *,
    restart: int = 40,
    maxiter: int = 1000,
) -> Linear:
    """Flexible right-preconditioned GMRES from 0 to |b - A x| <= `eta` |b|: `apply(x, out)` writes A x, `precondition(r)` returns M r (any buffer); the Arnoldi vectors orthogonalized twice by classical Gram-Schmidt, the residual recomputed at every restart.

    Raises:
        NoEquilibrium: after `maxiter` iterations.
    """
    n = b.size
    V, Z = cp.empty((restart + 1, n), b.dtype), cp.empty((restart, n), b.dtype)
    x, r, w = cp.zeros_like(b), b.copy(), cp.empty_like(b)
    stop = eta * float(cp.linalg.norm(b))
    total = 0
    while True:
        beta = float(cp.linalg.norm(r))
        if beta <= stop:
            return Linear(x, total, False)
        if total >= maxiter:
            raise NoEquilibrium(
                f"fgmres did not reach eta {eta} in {maxiter} iterations"
            )

        # Arnoldi on A M, the least squares by Givens rotations
        cp.multiply(r, 1 / beta, out=V[0])
        H = np.zeros((restart + 1, restart))
        g, cs, sn = np.zeros(restart + 1), np.zeros(restart), np.zeros(restart)
        g[0] = beta
        for j in range(restart):
            # the next direction, orthogonalized twice
            Z[j] = precondition(V[j])
            apply(Z[j], w)
            for _ in range(2):
                h = V[: j + 1] @ w
                w -= h @ V[: j + 1]
                H[: j + 1, j] += cp.asnumpy(h)
            H[j + 1, j] = last = float(cp.linalg.norm(w))
            if last > 0:
                cp.multiply(w, 1 / last, out=V[j + 1])

            # the column rotated, the residual estimate
            for i in range(j):
                H[i, j], H[i + 1, j] = (
                    cs[i] * H[i, j] + sn[i] * H[i + 1, j],
                    -sn[i] * H[i, j] + cs[i] * H[i + 1, j],
                )
            radius = math.hypot(H[j, j], H[j + 1, j])
            cs[j], sn[j] = H[j, j] / radius, H[j + 1, j] / radius
            H[j, j], H[j + 1, j] = radius, 0.0
            g[j + 1], g[j] = -sn[j] * g[j], cs[j] * g[j]
            total += 1
            if abs(g[j + 1]) <= stop or total >= maxiter or last == 0:
                break

        # x += Z y, and the true residual
        k = j + 1
        y = np.linalg.solve(np.triu(H[:k, :k]), g[:k])
        x += cp.asarray(y, b.dtype) @ Z[:k]
        apply(x, w)
        cp.subtract(b, w, out=r)


@dataclass
class _Factorization:
    """The LU a `LaggedLU` and its `transposed` share."""

    lu: spla.SuperLU | None = None  # of the last tangent factored
    stale: bool = True  # refactor before the next solve


class LaggedLU:
    """GMRES on the assembled tangent, preconditioned by the LU of an earlier tangent, on the host: a linear solver for small problems whose tangent changes slowly over Newton and design iterations. The LU is refactored before the next solve once GMRES needed more than `refresh` iterations, and at once where it did not converge in 3 cycles of `restart`. `transposed` solves the transpose with the same factorization (adjoints)."""

    def __init__(
        self,
        *,
        refresh: int = 10,
        restart: int = 40,
        transpose: bool = False,
        _factor: _Factorization | None = None,
    ) -> None:
        self.refresh, self.restart, self.transpose = refresh, restart, transpose
        self.factor = _Factorization() if _factor is None else _factor

    @property
    def transposed(self) -> "LaggedLU":
        return LaggedLU(
            refresh=self.refresh,
            restart=self.restart,
            transpose=not self.transpose,
            _factor=self.factor,
        )

    def __call__(self, problem, u: cpt.NDArray, b: cpt.NDArray, eta: float) -> Linear:
        K, free = problem.assemble(u), problem.free_dofs
        K = K.get() if ON_GPU else K  # cupyx's sparse matrix to scipy's
        factor, trans = self.factor, "T" if self.transpose else "N"
        M = spla.LinearOperator(
            K.shape, lambda r: factor.lu.solve(r, trans=trans), dtype=np.float64
        )
        A, bf = K.T if self.transpose else K, cp.asnumpy(b[free]).astype(np.float64)

        # GMRES with the LU kept, then with a fresh one where it fails
        iterations = 0
        fresh = factor.stale or factor.lu.shape != K.shape
        while True:
            if fresh:
                factor.lu = spla.splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A")
            count = [0]

            def callback(_):
                count[0] += 1

            y, info = spla.gmres(
                A,
                bf,
                rtol=eta,
                restart=self.restart,
                maxiter=3,
                M=M,
                callback=callback,
                callback_type="pr_norm",
            )
            iterations += count[0]
            factor.stale = count[0] > self.refresh
            if fresh or info == 0:
                break
            fresh = True
        x = cp.zeros_like(b)
        x[free] = cp.asarray(y)
        return Linear(x, iterations, False)


# --------------------------------------- newton --------------------------------------
class _Trial(NamedTuple):
    """The point a line search accepts."""

    t: float  # the step length
    u: cpt.NDArray  # the point, a new array
    balance: Balance  # of R(u) - lam f, its forces in the line search's `out`


def _forces(problem, u, lam: float, f, out: cpt.NDArray) -> Balance:
    """R(u) - `lam` `f` into `out`, the energy less the work of lam f."""
    energy, floor = problem.residual(u, out)
    if f is None:
        return Balance(energy, floor)
    out -= lam * f
    return Balance(energy - lam * float(cp.vdot(f, u)), floor)


def _line_search(problem, u, du, lam: float, f, out, merit, slope, norm) -> _Trial:
    """The first of u + t du, t = 1, 1/2, ..., that is admissible and lowers the energy below `merit` - ARMIJO t `slope`, or |R| below (1 - ARMIJO t) `norm` (`merit` None), or else only admissible (both None)."""
    t = 1.0
    while t >= SHORTEST:
        trial = u + t * du
        balance = _forces(problem, trial, lam, f, out)

        # the energy decreases, or |R|, or neither is asked
        if merit is not None:
            ok = balance.energy <= merit - ARMIJO * t * slope
        elif norm is not None:
            ok = float(cp.linalg.norm(out)) <= (1 - ARMIJO * t) * norm
        else:
            ok = True
        if ok and balance.energy != math.inf:
            return _Trial(t, trial, balance)
        t /= 2
    raise NoEquilibrium("no admissible step")


def newton(
    problem,
    u: cpt.NDArray,
    *,
    lam: float = 1.0,
    f: cpt.NDArray | None = None,
    lift: cpt.NDArray | None = None,
    solve: Callable[..., Linear],
    rtol: float = 1e-6,
    atol: float = 0.0,
    maxiter: int = 30,
) -> Step:
    """The equilibrium R(u) = `lam` `f` at the free dofs from `u`, in place.

    The first iteration takes the prescribed increment `lift` (zero at the free dofs)
    through the tangent; a step is halved while u is inadmissible and, the increment
    taken, until the energy decreases (Armijo; |R| without an energy, or where the
    decrease is below the rounding of the energy). At negative curvature the Krylov
    solver returns a descent direction. It stops at |R - lam f| <= max(`rtol` |R -
    lam f + K lift| of the first iteration, `atol`, `FLOOR` times the rounding of the
    residual pass), or below `STALL` times it where a full step no longer halves |R|, or
    where the step is below the rounding of u; a Krylov solve to the forcing min(`FORCING`,
    sqrt(|R| / |R_0|)) per iteration.

    Raises:
        NoEquilibrium: after `maxiter` iterations, without an admissible step, or from an
            inadmissible `u`.
    """
    u, f, lift = _flat(u), _flat(f), _flat(lift)  # views: u updates in place
    R, Kx = cp.empty_like(u), cp.empty_like(u)
    remaining = None if lift is None else lift.copy()
    energy, floor = _forces(problem, u, lam, f, R)
    if energy == math.inf:
        raise NoEquilibrium("an inadmissible start")
    krylov, previous, reference, t = [], math.inf, 0.0, 0.0
    for it in range(maxiter + 1):
        # the out-of-balance forces with the remaining increment
        b = -R
        if remaining is not None:
            problem.apply(u, remaining, Kx)
            b -= Kx
        norm = float(cp.linalg.norm(b))
        if it == 0:
            reference = max(norm, atol / rtol)

        # converged, at the rounding floor, or stalled there
        stalled = t == 1 and norm > previous / 2 and norm <= STALL * reference
        tight = norm <= max(rtol * reference, FLOOR * floor)
        if remaining is None and (tight or stalled):
            return Step(it, krylov, norm, energy)
        if it == maxiter:
            raise NoEquilibrium(f"no equilibrium in {maxiter} iterations")
        previous = norm

        # the Newton step, the end where it is below the rounding of u (the floor)
        step = solve(problem, u, b, min(FORCING, math.sqrt(norm / reference)))
        krylov.append(step.iterations)
        resolution = 4 * np.finfo(u.dtype).eps * float(cp.abs(u).max())
        if remaining is None and float(cp.abs(step.x).max()) <= resolution:
            return Step(it, krylov, norm, energy)

        # the energy merit where its decrease outgrows rounding
        slope = float(cp.vdot(b, step.x))
        resolved = slope > 100 * np.finfo(u.dtype).eps * abs(energy)
        if remaining is None:
            merit = energy if resolved else None
            args = (step.x, lam, f, Kx, merit, slope, None if resolved else norm)
        else:  # admissible only, the boundary moving
            args = (step.x + remaining, lam, f, Kx, None, slope, None)
        trial = _line_search(problem, u, *args)

        t = trial.t
        cp.copyto(u, trial.u)
        R, Kx, (energy, floor) = Kx, R, trial.balance
        if remaining is not None:
            remaining = None if t == 1 else remaining * (1 - t)
    raise AssertionError


# ----------------------------------- path following ----------------------------------
def load_steps(
    problem,
    u: cpt.NDArray,
    ud: cpt.NDArray,
    f: cpt.NDArray | None = None,
    *,
    steps: int = 10,
    solve: Callable[..., Linear],
    rtol: float = 1e-6,
    maxiter: int = 20,
    cuts: int = 8,
) -> Iterator[tuple[float, Step]]:
    """Equilibria from lambda = 0 to 1 under the prescribed values lambda `ud` (zero at the free dofs) and loads lambda `f`, `u` in place (its prescribed values those of lambda = 0); yields (lambda, `Step`) per step.

    The first step lifts the prescribed increment through the tangent (`newton`'s
    `lift`), the later ones start from the secant through the last two equilibria (exact
    at the prescribed values, linear in lambda). Steps start at 1 / `steps`, are halved
    after a failed step (at most `cuts` times in a row) and grow by `GROWTH` after one of
    at most 4 Newton iterations. Newton stops at `rtol` times the larger of a step's first
    residual and |K ud - f| at u (the whole load), so that small steps do not chase the
    fp32 floor.
    """
    u, ud, f = _flat(u), _flat(ud), _flat(f)  # views: u updates in place

    # the forces of the whole load at rest, the scale of the stop
    whole = cp.empty_like(u)
    problem.apply(u, ud, whole)
    if f is not None:
        whole -= f
    atol = rtol * float(cp.linalg.norm(whole))

    # a step from the last equilibrium, halved after a failure
    lam, dlam, last, failures = 0.0, 1.0 / steps, u.copy(), 0
    before, dlast = None, 0.0  # the equilibrium before the last, and the last step

    while lam < 1.0:
        # Newton from the secant through the last two equilibria, or the lift
        dlam = 1.0 - lam if lam + dlam > 1.0 - 1e-12 else dlam
        lift = dlam * ud if before is None else None
        if before is not None:
            cp.copyto(u, last + (dlam / dlast) * (last - before))
        args = dict(lam=lam + dlam, f=f, lift=lift, solve=solve, rtol=rtol, atol=atol)

        try:
            step = newton(problem, u, **args, maxiter=maxiter)
        except NoEquilibrium:  # back, with half the step
            failures += 1
            if failures > cuts:
                raise
            cp.copyto(u, last)
            dlam /= 2
            continue

        # the equilibrium, and the next step longer after an easy one
        lam, failures = (1.0 if lam + dlam > 1.0 - 1e-12 else lam + dlam), 0
        before, dlast = last.copy(), dlam
        cp.copyto(last, u)
        yield lam, step
        if step.iterations <= 4:
            dlam *= GROWTH


def arc_length(
    problem,
    u: cpt.NDArray,
    ud: cpt.NDArray,
    f: cpt.NDArray | None = None,
    *,
    steps: int = 10,
    end: float = 1.0,
    solve: Callable[..., Linear],
    rtol: float = 1e-6,
    maxiter: int = 20,
    cuts: int = 8,
    most: int = 1000,
) -> Iterator[tuple[float, Step]]:
    """Equilibria along the path of R(u) = lambda f, u = lambda `ud` at the fixed dofs, through limit points: pseudo-arclength continuation (Riks), `u` in place; yields (lambda, `Step`) per step until lambda >= `end` or `most` steps.

    The load factor is an unknown beside u, and each step a fixed distance ds from the
    last equilibrium along its tangent (du / dlambda, 1), oriented as the one before (so
    that it turns at limit points), in the coordinates (u / s, lambda), s = |du / dlambda|
    at the start. Every Newton iteration solves the tangent twice, for the residual (a)
    and for the load derivative (v = du / dlambda), and moves along a + dlambda v with
    dlambda from the linearized distance; its step is halved only while u is
    inadmissible. ds starts at a lambda step of 1 / `steps`, is halved after a failed step
    and scaled by sqrt(4 / iterations) within [0.5, 2] after a converged one.
    """
    u, ud, f = _flat(u), _flat(ud), _flat(f)  # views: u updates in place
    R, w = cp.empty_like(u), cp.empty_like(u)

    def derivative(u):  # v = du / dlambda through the tangent
        problem.apply(u, ud, w)
        if f is not None:
            cp.subtract(w, f, out=w)
        step = solve(problem, u, -w, 1e-6)
        return step.x + ud, step.iterations

    def tangent(v, previous=None):  # the unit (du / dlambda, 1) along the previous one
        tu, tl = v / scale, 1.0
        length = math.sqrt(float(cp.vdot(tu, tu)) + 1)
        if previous is not None and float(cp.vdot(tu, previous[0])) + previous[1] < 0:
            length = -length
        return tu / length, tl / length

    def corrector(u, lam, u0, lam0):  # Newton on (u, lambda) at distance ds, or None
        krylov, previous, reference, t, v = [], math.inf, 0.0, 0.0, None
        for it in range(maxiter + 1):
            energy, floor = _forces(problem, u, lam, f, R)
            norm = float(cp.linalg.norm(R))
            if it == 0:
                reference = max(norm, whole)
            stalled = t == 1 and norm > previous / 2 and norm <= STALL * reference
            if norm <= max(rtol * reference, FLOOR * floor) or stalled:
                return lam, Step(it, krylov, norm, energy), v
            if energy == math.inf or it == maxiter:
                return None
            previous = norm

            # both solves (a failed one fails the step), dlambda from the distance
            try:
                step = solve(problem, u, -R, min(FORCING, math.sqrt(norm / reference)))
                a = step.x.copy()  # the solver's buffer serves the derivative next
                v, iterations = derivative(u)
            except NoEquilibrium:
                return None
            krylov += [step.iterations, iterations]
            gap = float(cp.vdot(tu, u - u0)) / scale + tl * (lam - lam0) - ds
            dot = float(cp.vdot(tu, v)) / scale + tl
            dlam = -(gap + float(cp.vdot(tu, a)) / scale) / dot

            # halved while inadmissible: u and lambda move together
            du, t = a + dlam * v, 1.0
            while t >= SHORTEST:
                if (
                    _forces(problem, u + t * du, lam + t * dlam, f, R).energy
                    != math.inf
                ):
                    break
                t /= 2
            u += t * du
            lam += t * dlam

    # the scale of u and the first tangent
    v, _ = derivative(u)
    scale = float(cp.linalg.norm(v))
    tu, tl = tangent(v)
    whole = float(cp.linalg.norm(w))  # |K ud - f| at rest, the load's forces
    ds, lam, failures = math.sqrt(2) / steps, 0.0, 0
    for _ in range(most):
        if lam >= end:
            return

        # the predictor along the tangent, then the corrector
        u0, lam0 = u.copy(), lam
        u += ds * scale * tu
        point = corrector(u, lam + ds * tl, u0, lam0)
        if point is None:  # back, with half the distance
            failures += 1
            if failures > cuts:
                raise NoEquilibrium(
                    f"no equilibrium at lambda {lam0} after {cuts} cuts"
                )
            cp.copyto(u, u0)
            ds /= 2
            continue

        # the tangent at the equilibrium (of the last iterate, if any)
        lam, step, v = point
        failures = 0
        tu, tl = tangent(derivative(u)[0] if v is None else v, (tu, tl))
        yield lam, step
        ds *= min(max(math.sqrt(4 / max(step.iterations, 1)), 0.5), 2.0)
