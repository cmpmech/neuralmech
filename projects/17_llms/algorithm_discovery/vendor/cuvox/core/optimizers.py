"""Optimizers of a design: `step` returns the next design and leaves its inputs.

An instance holds the state of one optimization run. `OptimalityCriterion` and `MMA`
at one constraint bracket their multiplier on the device: `ROUNDS` rounds of 32 trial
values over log(lambda) (`bracket_kernel`), no host round trip.
"""

import functools
import math
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .backend import ON_GPU, cp, cpt
from .lattice import raw_module

KERNEL_DIR = Path(__file__).parent / "kernels"
BLOCKS = 256 if ON_GPU else 4  # on the host each thread switches at every barrier
ROUNDS = 4  # each shrinks the bracket of log(lambda) 31 times

# Svanberg's asymptotes, move limits and approximation
ASYINIT, ASYINCR, ASYDECR, ASYMIN, ASYMAX = 0.5, 1.2, 0.7, 0.01, 10.0
RAA0, ALBEFA = 1e-5, 0.1
EPSIMIN = 1e-7  # last barrier parameter of the primal-dual iteration
DUAL_RANGE = 1e-18  # MMA's bracket of lambda at one constraint: [DUAL_RANGE c, c]

_oc_base = cp.ElementwiseKernel(
    "float32 x, float32 dc, float32 dv, float32 damping",
    "float32 base",
    "base = x * pow(max(0.f, -dc) / dv, damping)",
    "oc_base",
)


@functools.cache
def _bracket_module() -> cp.RawModule:
    """optimization.cu, compiled once: the trials, the bracket and the updates."""
    return raw_module((KERNEL_DIR / "optimization.cu").read_text())


def _bracket(
    trials: cp.RawKernel, args: tuple, bracket: cpt.NDArray, partial: cpt.NDArray
) -> None:
    """`ROUNDS` rounds of the 32 trial values of `trials` (sums into `partial`), each narrowing `bracket` around the root."""
    narrow = _bracket_module().get_function("bracket_kernel")
    for _ in range(ROUNDS):
        trials((BLOCKS,), (256,), args)
        narrow((1,), (1024,), (partial, np.int32(BLOCKS), bracket))


class OptimalityCriterion:
    """Optimality-criterion update of x in [0, 1] at the volume fraction `volfrac`.

    See https://doi.org/10.1007/s00158-010-0594-7
    """

    def __init__(
        self, volfrac: float, *, move: float = 0.1, damping: float = 0.5
    ) -> None:
        self.volfrac, self.move, self.damping = (
            volfrac,
            np.float32(move),
            np.float32(damping),
        )
        module = _bracket_module()
        self.volumes = module.get_function("oc_volumes_kernel")
        self.update = module.get_function("oc_update_kernel")
        self.bracket, self.partial = cp.empty(5), cp.empty((BLOCKS, 32))

    def step(
        self,
        x: cpt.NDArray,
        dc: cpt.NDArray,
        dv: cpt.NDArray,
    ) -> cpt.NDArray:
        """New design from x, the sensitivity dc and the volume sensitivity dv (all per element)."""
        base = _oc_base(x, dc, dv, self.damping)
        self.bracket[:2] = cp.log(cp.array([1e-9, 1e9]))
        self.bracket[2] = self.volfrac * x.size
        args = (x, base, dv, self.bracket, self.damping, self.move, np.int64(x.size))
        _bracket(self.volumes, (*args, self.partial), self.bracket, self.partial)
        x_new = cp.empty_like(x)
        args = (x, base, self.bracket, self.damping, self.move, np.int64(x.size), x_new)
        self.update((BLOCKS,), (256,), args)
        return x_new


class Adam:
    """Adam optimizer (Kingma & Ba 2015, https://doi.org/10.48550/arXiv.1412.6980)"""

    def __init__(
        self,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = self.v = 0.0
        self.t = 0

    def step(self, x: cpt.NDArray, grad: cpt.NDArray) -> cpt.NDArray:
        """Update `x` using the Adam rule for one gradient `grad`."""
        self.t += 1
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * grad**2
        m_hat = self.m / (1.0 - self.b1**self.t)
        v_hat = self.v / (1.0 - self.b2**self.t)
        return x - self.lr * m_hat / (v_hat**0.5 + self.eps)


class LineSearch(NamedTuple):
    """The trial `Lbfgs.search` accepts."""

    design: cpt.NDArray  # shaped like `x`
    cost: float  # the objective at `design`
    alpha: float  # the fraction of the proposed step taken
    trials: int  # forward evaluations spent


class Lbfgs:
    """L-BFGS with Armijo line search over the last `k` secant pairs.
    Adapted from Fichtner 2021 (https://doi.org/10.33774/coe-2021-qpq2j).
    """

    def __init__(
        self,
        k: int = 10,
        lr: float = 1.0,
        first_step: float = 0.05,
        armijo: float = 1e-4,
        shrink: float = 0.5,
        min_alpha: float = 1e-3,
    ) -> None:
        self.lr = lr
        self.pairs = deque(maxlen=k)  # oldest first, drops the oldest when full
        self.x = self.grad = None
        self.first_step = first_step
        self.armijo, self.shrink, self.min_alpha = armijo, shrink, min_alpha

    def search(
        self,
        x: cpt.NDArray,
        grad: cpt.NDArray,
        cost: float,
        f: Callable,
        project: Callable = lambda x: x,
    ) -> LineSearch:
        """Armijo backtracking on the proposal `step(x, grad)`.

        Args:
            x: the current design.
            grad: its gradient, and the direction the two-loop recursion turns.
            cost: the objective at `x`, which the sufficient decrease is measured from.
            f: forward only, `f(design) -> cost`, so every trial costs one forward
                eval.
            project: applied to every trial, a constraint on the design variables.

        Returns:
            the accepted trial. A search that reaches `min_alpha` without a decrease
            returns `x` and `cost` unchanged and drops the secant pairs, so the next
            call restarts from the scaled gradient.
        """
        step = self.step(x, grad) - x
        if not self.pairs:
            step = step * (self.first_step / float(abs(step).max()))

        alpha, trials = 1.0, 0
        while True:
            trial = project(x + alpha * step)
            trial_cost = f(trial)
            trials += 1
            # projected displacement: a clipped trial moves less than alpha * step
            slope = float(grad.ravel() @ (trial - x).ravel())
            if trial_cost <= cost + self.armijo * slope:
                return LineSearch(trial, trial_cost, alpha, trials)
            if alpha <= self.min_alpha:
                self.pairs.clear()
                return LineSearch(x, cost, alpha, trials)
            alpha *= self.shrink

    def step(self, x: cpt.NDArray, grad: cpt.NDArray) -> cpt.NDArray:
        """Optimization step (evaluated in the line `search`)."""
        flat_x, flat_grad = x.ravel(), grad.ravel()
        if self.x is not None:
            self._put(flat_x - self.x, flat_grad - self.grad)
        self.x, self.grad = flat_x, flat_grad
        return x - self.lr * self._iterate(flat_grad).reshape(x.shape)

    def _put(self, s: cpt.NDArray, y: cpt.NDArray) -> None:
        """Store secant pair `(s, y)` if it satisfies the curvature condition."""
        if y @ s > 0.0:  # skip pairs violating the curvature condition
            self.pairs.append((s, y))

    def _iterate(self, q: cpt.NDArray) -> cpt.NDArray:
        """Two-loop recursion: turn gradient `q` into the L-BFGS descent direction."""
        # backward pass over stored pairs (newest to oldest)
        alpha = []
        for s, y in reversed(self.pairs):
            a = (s @ q) / (y @ s)
            q = q - a * y
            alpha.append(a)

        if self.pairs:
            s, y = self.pairs[-1]
            q = q * ((s @ y) / (y @ y))

        # forward pass building the descent direction (oldest to newest)
        r = q
        for (s, y), a in zip(self.pairs, reversed(alpha)):
            beta = (y @ r) / (y @ s)
            r = r + (a - beta) * s

        return r


@cp.fuse()
def _asymptotes(x, xold1, xold2, low, upp, asyincr, asydecr, asymin, asymax):
    """The asymptotes after the second step, widened or narrowed by oscillation."""
    zzz = (x - xold1) * (xold1 - xold2)
    factor = cp.where(zzz > 0, asyincr, cp.where(zzz < 0, asydecr, 1.0))
    low = x - factor * (xold1 - low)
    upp = x + factor * (upp - xold1)
    low = cp.minimum(cp.maximum(low, x - asymax), x - asymin)
    upp = cp.maximum(cp.minimum(upp, x + asymax), x + asymin)
    return low, upp


@cp.fuse()
def _move_limits(x, low, upp, move, albefa, zero, one):
    """The subproblem's box: asymptote distance, move limit and the bounds [0, 1]."""
    alfa = cp.maximum(cp.maximum(low + albefa * (x - low), x - move), zero)
    beta = cp.minimum(cp.minimum(upp - albefa * (upp - x), x + move), one)
    return alfa, beta


@cp.fuse()
def _approximation(df, x, low, upp, raa0):
    """p and q of one or more gradients, and their terms p / (upp - x) + q / (x - low)."""
    ux, xl = upp - x, x - low
    p, q = cp.maximum(df, 0), cp.maximum(-df, 0)
    pq = 0.001 * (p + q) + raa0
    p, q = (p + pq) * (ux * ux), (q + pq) * (xl * xl)
    return p, q, p / ux + q / xl


class MMA:
    """Method of moving asymptotes for x in [0, 1] of `shape` and `m` constraints g <= 0.

    Svanberg's subproblem with a0 = 1, a = 0, d = 0 and the cost `c` of each constraint's
    slack y. At m = 1 its dual is bracketed on the device in fp32, at m >= 2 the
    primal-dual iteration (`subsolv`) runs in fp64, a host sync per Newton step.
    See https://doi.org/10.1002/nme.1620240207
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        m: int,
        *,
        move: float = 0.5,
        c: float = 1000.0,
    ) -> None:
        n = math.prod(shape)
        if not (m >= 1 and m <= 14 and m < n):
            raise ValueError(f"m must be in [1, 14] and below {n} variables, not {m}")
        if not (move > 0 and move <= 1):
            raise ValueError(f"move must be in (0, 1], not {move}")
        if not c > 0:
            raise ValueError(f"c must be positive, not {c}")

        # state of the asymptotes
        self.shape, self.m, self.move, self.c = tuple(shape), m, move, c
        self.dtype = np.float32 if m == 1 else np.float64
        self.iteration = 0
        self.xold1 = self.xold2 = self.low = self.upp = None

        # m = 1: the dual bracket
        if m == 1:
            module = _bracket_module()
            self.trials = module.get_function("mma_dual_kernel")
            self.update = module.get_function("mma_update_kernel")
            self.start = cp.log(cp.array([DUAL_RANGE * c, c]))
            self.bracket, self.partial = cp.empty(5), cp.empty((BLOCKS, 32))
            return

        # m >= 2: the primal-dual passes, compiled per m
        code = (KERNEL_DIR / "mma.cu").read_text()
        module = raw_module(code, (f"-DM={m}",))
        self.trial = module.get_function("mma_trial_kernel")
        self.direction = module.get_function("mma_direction_kernel")
        width = 2 + 2 * m + m * m
        self.partial = cp.empty(BLOCKS * width)

        # the kernels write their sums straight to mapped host memory
        if ON_GPU:
            pinned = cp.cuda.alloc_pinned_memory(8 * width)  # cupyx.empty_pinned
            self.host_out = np.ndarray(width, np.float64, pinned)
            memory = cp.cuda.UnownedMemory(
                self.host_out.ctypes.data, self.host_out.nbytes, self.host_out
            )
            self.out = cp.ndarray(width, cp.float64, cp.cuda.MemoryPointer(memory, 0))
        else:
            self.host_out = self.out = np.empty(width)

    def step(
        self,
        x: cpt.NDArray,
        df0: cpt.NDArray,
        g: cpt.NDArray,
        dg: cpt.NDArray,
    ) -> cpt.NDArray:
        """The minimizer of the MMA subproblem built at `x`.

        Args:
            x: the design, in [0, 1].
            df0: the gradient of the objective at `x`, shaped like `x`.
            g: (m,) the constraints at `x`, satisfied where g <= 0.
            dg: (m, *shape) their gradients.

        Returns:
            the next design, in the shape and dtype of `x`.
        """
        shape, m, dtype = self.shape, self.m, self.dtype
        for name, value, expected in (
            ("x", x, shape),
            ("df0", df0, shape),
            ("g", g, (m,)),
            ("dg", dg, (m, *shape)),
        ):
            if value.shape != expected:
                raise ValueError(f"{name} has shape {value.shape}, not {expected}")
        self.iteration += 1
        xval = x.astype(dtype).ravel()
        df0dx = df0.astype(dtype, copy=False).ravel()
        dfdx = dg.astype(dtype, copy=False).reshape(m, -1)

        # asymptotes, box and the convex approximation at xval
        if self.iteration <= 2:
            low, upp = xval - dtype(ASYINIT), xval + dtype(ASYINIT)
        else:
            factors = map(dtype, (ASYINCR, ASYDECR, ASYMIN, ASYMAX))
            history = (self.xold1, self.xold2, self.low, self.upp)
            low, upp = _asymptotes(xval, *history, *factors)
        limits = map(dtype, (self.move, ALBEFA, 0.0, 1.0))
        alfa, beta = _move_limits(xval, low, upp, *limits)
        p0, q0, _ = _approximation(df0dx, xval, low, upp, dtype(RAA0))
        P, Q, terms = _approximation(dfdx, xval, low, upp, dtype(RAA0))

        # the subproblem
        if m == 1:
            x_new = self._dual(xval, low, upp, alfa, beta, p0, q0, P, Q, g)
        else:
            b = cp.asnumpy(terms.sum(axis=1)) - cp.asnumpy(g)
            x_new = self._subsolv(low, upp, alfa, beta, p0, q0, P, Q, b)
        self.low, self.upp = low, upp
        self.xold2, self.xold1 = self.xold1, xval
        return x_new.reshape(shape).astype(x.dtype, copy=False)

    def _dual(
        self,
        x0: cpt.NDArray,
        low: cpt.NDArray,
        upp: cpt.NDArray,
        alfa: cpt.NDArray,
        beta: cpt.NDArray,
        p0: cpt.NDArray,
        q0: cpt.NDArray,
        P: cpt.NDArray,
        Q: cpt.NDArray,
        g: cpt.NDArray,
    ) -> cpt.NDArray:
        """The subproblem at one constraint by its dual, lambda bracketed in (0, c]."""
        n = np.int64(x0.size)
        self.bracket[:2] = self.start
        self.bracket[2:] = -g
        args = (x0, low, upp, alfa, beta, p0, q0, P, Q, self.bracket, n, self.partial)
        _bracket(self.trials, args, self.bracket, self.partial)
        x = cp.empty_like(x0)
        args = (low, upp, alfa, beta, p0, q0, P, Q, self.bracket, n, x)
        self.update((BLOCKS,), (256,), args)
        return x

    def _subsolv(
        self,
        low: cpt.NDArray,
        upp: cpt.NDArray,
        alfa: cpt.NDArray,
        beta: cpt.NDArray,
        p0: cpt.NDArray,
        q0: cpt.NDArray,
        P: cpt.NDArray,
        Q: cpt.NDArray,
        b: npt.NDArray[np.float64],
    ) -> cpt.NDArray:
        """Svanberg's primal-dual Newton iteration, epsi from 1 down to `EPSIMIN`."""
        m, c = self.m, np.full(self.m, self.c)
        n = np.int64(alfa.size)
        epsi = 1.0
        x = 0.5 * (alfa + beta)
        y, z, lam, s = np.ones(m), 1.0, np.ones(m), np.ones(m)
        xsi = cp.maximum(1.0 / (x - alfa), 1.0)
        eta = cp.maximum(1.0 / (beta - x), 1.0)
        mu, zet = np.maximum(1.0, 0.5 * c), 1.0

        # device buffers: the direction, the current and the trial point
        fixed = (alfa, beta, low, upp)
        dx, dxsi, deta = (cp.zeros_like(x) for _ in range(3))
        delx, rdiagx = cp.empty_like(x), cp.empty_like(x)
        trial = [cp.empty_like(x) for _ in range(5)]
        by_value = np.dtype((np.void, 8 * m))  # the kernels' Multipliers

        def reduced(kernel, args, width):
            """The kernel's sums and maxima over all variables, on the host."""
            kernel((BLOCKS,), (256,), (*args, self.partial, self.out, n))
            cp.cuda.get_current_stream().synchronize()
            return self.host_out[:width].copy()

        def residual(steg, y, z, lam, mu, zet, s):
            """(norm, max abs) of the KKT residual at x + steg dx, and the Newton sums.

            The trial point and its delx, 1 / diagx are written to `trial`.
            """
            args = (x, xsi, eta, dx, dxsi, deta, np.float64(steg), *fixed, p0, q0)
            args += (P, Q, lam.view(by_value)[0], np.float64(epsi), *trial)
            sums = reduced(self.trial, args, 2 + 2 * m + m * m)
            largest, squares, gvec = sums[0], sums[1], sums[2 : 2 + m]
            host = np.concatenate([
                c - mu - lam,
                [1.0 - zet],
                gvec - y + s - b,
                mu * y - epsi,
                [zet * z - epsi],
                lam * s - epsi,
            ])  # fmt: skip
            norm = (squares + host @ host) ** 0.5
            return norm, max(largest, np.abs(host).max()), sums[2:]

        while epsi > EPSIMIN:
            residunorm, residumax, sums = residual(0.0, y, z, lam, mu, zet, s)
            x, xsi, eta, delx, rdiagx, *trial = *trial, x, xsi, eta, delx, rdiagx
            ittt = 0
            while residumax > 0.9 * epsi and ittt < 200:
                ittt += 1

                # Newton direction: the multipliers on the host, x on the device
                gvec, ggdx, ggggt = sums[:m], sums[m : 2 * m], sums[2 * m :]
                dely = c - lam - epsi / y
                delz = 1.0 - epsi / z
                dellam = gvec - y - b + epsi / lam
                diagy = mu / y
                diaglamyi = s / lam + 1.0 / diagy
                blam = dellam + dely / diagy - ggdx
                dlam = np.linalg.solve(np.diag(diaglamyi) + ggggt.reshape(m, m), blam)
                dz = -delz * z / zet

                # the direction of x, xsi, eta on the device, of the slacks on the host
                args = (delx, rdiagx, x, xsi, eta, *fixed, P, Q)
                args += (dlam.view(by_value)[0], np.float64(epsi), dx, dxsi, deta)
                (bound,) = reduced(self.direction, args, 1)
                dy = -dely / diagy + dlam / diagy
                dmu = -mu + epsi / y - (mu * dy) / y
                dzet = -zet + epsi / z - zet * dz / z
                ds = -s + epsi / lam - (s * dlam) / lam

                # step length: inside the bounds, then halved until the residual drops
                host = np.concatenate([y, [z], lam, mu, [zet], s])
                dhost = np.concatenate([dy, [dz], dlam, dmu, [dzet], ds])
                steg = 1.0 / max(bound, (-1.01 * dhost / host).max(), 1.0)
                old_host = (y, z, lam, mu, zet, s)
                deltas = (dy, dz, dlam, dmu, dzet, ds)
                itto, resinew = 0, 2 * residunorm
                while resinew > residunorm and itto < 50:
                    itto += 1
                    new_host = [v + steg * dv for v, dv in zip(old_host, deltas)]
                    resinew, residumax, sums = residual(steg, *new_host)
                    steg /= 2

                # the accepted trial point becomes the iterate
                x, xsi, eta, delx, rdiagx, *trial = *trial, x, xsi, eta, delx, rdiagx
                y, z, lam, mu, zet, s = new_host
                residunorm = resinew
            epsi *= 0.1
        return x
