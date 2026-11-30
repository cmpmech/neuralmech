from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from ..core.backend import ON_GPU, cp, cpt
from .multigrid import (
    POINTWISE_BLOCKS,
    Half,
    Kernels,
    RED_COUNTER,
    reduction_buffer,
    unpacked,
)


def _address(a: cpt.NDArray) -> int:
    """The address of the first entry of `a`, in device or host memory."""
    return a.data.ptr if ON_GPU else a.ctypes.data


def energy_stop(
    etol: float, energy: float = 0.0
) -> Callable[[float, float, float], bool]:
    """Stop on the energy E = u^T A u / 2 - F^T u, for `ConjugateGradient.solve`.

    Every iteration lowers E by (r^T z)^2 / (2 p^T A p). The energy still missing is the
    larger of the geometric tail of the last decrements and the Gauss-Radau estimate of the
    CG Lanczos matrix, with its node at half the smallest Ritz value; the iteration
    stops once it is below `etol` |E|. `energy` is E of the initial guess.

    Reference: https://doi.org/10.1007/s11075-008-9235-9
    """
    decrements, alphas, betas = [], [], []

    def stop(rz: float, pq: float, rz_next: float) -> bool:
        nonlocal energy
        if betas:  # the actual beta of the previous step replaces its prediction
            betas[-1] = rz / rz_previous[0]
        decrements.append(rz**2 / (2 * pq))
        energy -= decrements[-1]
        alphas.append(rz / pq)
        betas.append(rz_next / rz)
        rz_previous[0] = rz
        # the tail of the decrements, geometric at the rate rho
        if len(decrements) < 3:
            return False
        rho = max(decrements[-1] / decrements[-2], decrements[-2] / decrements[-3])
        rho = min(max(rho, 0.05), 0.99)
        tail = decrements[-1] * rho / (1 - rho)
        if tail > etol * abs(energy):
            return False
        # the Gauss-Radau bound of the error energy from the Lanczos tridiagonal
        a, b = np.array(alphas), np.array(betas)
        if not (np.all(a > 0) and np.all(b > 0) and np.all(np.isfinite(b))):
            return True  # an indefinite preconditioner step: the tail decides
        diagonal = 1 / a + np.r_[0, b[:-1] / a[:-1]]
        off = np.sqrt(b[:-1]) / a[:-1]
        tridiagonal = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
        theta = np.linalg.eigvalsh(tridiagonal)[0]
        mu, g = theta / 2, 2 / theta
        for alpha, beta in zip(a, b):  # Gauss-Radau quadrature of the A-norm error
            g = (g - alpha) / (mu * (g - alpha) + beta)
        return max(tail, g * rz_next / 2) <= etol * abs(energy)

    rz_previous = [0.0]
    return stop


class ConjugateGradient:
    """Flexible preconditioned CG, one iteration replayed as a CUDA graph (on the GPU).

    The dot products are fused into the kernels, and the scalars stay in the
    reduction buffer on the device (krylov.cu); the host reads them once per iteration
    for the stop. q = A p is not stored: the direction pass takes its sums, and the
    residual pass of the next iteration applies A to p again for the step of r.
    """

    def __init__(
        self,
        module: Kernels,
        size: int,
        residual_update: Callable[..., None],
        direction_apply: Callable[..., None],
        precondition: Callable[..., cpt.NDArray],
        blocks: int,
        graph: bool = True,
        workspace: cpt.NDArray | None = None,
        half: bool = False,
    ) -> None:
        """CG on vectors of `size` entries.

        Args:
            module: the kernels of `multigrid.compile_kernels`.
            size: entries of a vector.
            residual_update: residual_update(p, r, red) takes the previous step r -=
                red[6] A p in place (p not read while red[6] = 0), red[11] = r . r.
            direction_apply: direction_apply(z, p, p1, red, x, r) sets the direction
                p1 = z + red[5] p and red[7..10] = (p1 . q, r . q, q . q, z . q) of q =
                A p1, and takes the previous step x += red[6] p, x given by its address
                (`address`).
            precondition: precondition(r, red, x, z) sets z = M r and red[0] = r . z and
                returns z (`Half` with `half`); x and z are two buffers of the direction
                type it may overwrite, z returned in one of them or in its own. The next
                direction goes to whichever of x and z does not hold it.
            blocks: the most blocks of a reduction in the passes or `precondition`.
            graph: replay the iteration as a CUDA graph (on the GPU).
            workspace: float32 buffer of the vectors, `workspace_entries` of them; it may
                be overwritten between solves.
            half: the two directions and z in fp16.
        """
        self.module, self.size, self.half = module, size, half
        self.residual_update, self.direction_apply = residual_update, direction_apply
        self.precondition = precondition
        if workspace is None:
            workspace = cp.empty(self.workspace_entries(size, half), cp.float32)
        if workspace.size < self.workspace_entries(size, half):
            raise ValueError(
                f"workspace has {workspace.size} entries, too few for {size}"
            )
        # the residual, the directions by turns (fp32 for the start) and z
        stride = -(-size // 64) * 64
        self.r, self.start = workspace[:size], workspace[stride:][:size]

        # the directions and z: fp16 halves with a scale each with `half`, else fp32
        if half:
            halves = workspace[stride : 2 * stride].view(cp.float16)
            self.scales = cp.zeros(3)  # of the directions and z
            self.p = [
                Half(halves[i * stride :][:size], self.scales[i:][:1]) for i in (0, 1)
            ]
            self.scratch = workspace[2 * stride :]
            self.z = self.scratch.view(cp.float16)[:size]
            self.buffers = [*self.p, Half(self.z, self.scales[2:])]
        else:
            self.p = [workspace[i * stride :][:size] for i in (1, 2)]
            self.scratch = workspace[3 * stride :]
            self.z = self.scratch[:size]
            self.buffers = [*self.p, self.z]
        # the iterate is the caller's: the graphs read its address from device memory
        self.address = cp.zeros(1, cp.uint64)
        self.red = reduction_buffer(max(blocks, POINTWISE_BLOCKS), 4)  # the CG sums: 4
        # a graph and the next (direction, x, z) buffers per (direction, x, z) buffers
        self.use_graph, self.graphs = graph and ON_GPU, {}
        self.stream = cp.cuda.Stream(non_blocking=True)

    @staticmethod
    def workspace_entries(size: int, half: bool) -> int:
        """float32 workspace entries of r, the two directions and z of `size` entries each, rounded up to 64 (fp16 halves with `half`)."""
        stride = -(-size // 64) * 64
        return 5 * stride // 2 if half else 4 * stride

    def iteration(self, state: tuple[int, int, int]) -> tuple[int, int, int]:
        """The previous step, z = M r, the next direction and its step size; `state` indexes the buffers of the direction, x and z, and the next state returns."""
        ip, ix, iz = state
        p, x, z = (self.buffers[i] for i in state)

        def raw(b):  # the array of a buffer
            return b.v if self.half else b

        self.residual_update(p, self.r, self.red)
        zr = self.precondition(self.r, self.red, raw(x), raw(z))
        # the next direction in whichever of x and z does not hold z = M r
        into = iz if _address(raw(zr)) == _address(raw(x)) else ix
        p1 = self.buffers[into]
        if self.half:  # with the scale of the new direction
            beta = (self.red, zr.s, p.s, p1.s)
            self.module.get_function("cg_beta16_kernel")((1,), (1,), beta)
        else:
            self.module.get_function("cg_beta_kernel")((1,), (1,), (self.red,))
        self.direction_apply(zr, p, p1, self.red, self.address, self.r)
        self.module.get_function("cg_alpha_kernel")((1,), (1,), (self.red,))
        return into, ip, ix if into == iz else iz

    def solve(
        self,
        x: cpt.NDArray,
        stop: Callable[[float, float, float], bool] | None = None,
        rtol: float = 1e-6,
        maxiter: int = 1000,
        rr: float | None = None,
        atol: float = 0.0,
    ) -> int:
        """Solve from the start `x`, updated in place, its residual in `r` (r . r = `rr` if known); returns the iterations.

        `stop` is called after every step with r^T z, p^T A p and the next r^T z, predicted
        from the residual norms, so the last iterate needs no preconditioning (e.g.
        `energy_stop`); without it the iteration stops at |r| <= max(rtol |r_0|, atol).
        """
        cp.cuda.get_current_stream().synchronize()
        with self.stream:
            self.address.fill(_address(x))
            self.red[:RED_COUNTER].fill(0)  # alpha, beta = 0: p[0] is not read
            if self.half:
                self.scales.fill(0)
            # |r|^2 of the start
            if rr is None:
                args = (self.r, self.r, np.int64(self.size), self.red, np.int32(3))
                self.module.pointwise("dot", self.size, args)
                rr = float(cp.asnumpy(self.red[3]))
            else:
                self.red[3] = rr
            tol = max(rtol**2 * rr, atol**2)
            if rr <= tol:  # the start solves it (at 0, a step would divide 0 by 0)
                self.stream.synchronize()
                return 0
            # the iterations, a graph per state of the rotating buffers
            iterations, state = 0, (0, 1, 2)
            while iterations < maxiter:
                if self.use_graph:
                    if state not in self.graphs:
                        self.stream.begin_capture()
                        following = self.iteration(state)
                        self.graphs[state] = self.stream.end_capture(), following
                    graph, following = self.graphs[state]
                    graph.launch(self.stream)
                else:
                    following = self.iteration(state)
                state = following
                iterations += 1
                # the stop, from the sums of the iteration
                s = cp.asnumpy(self.red[:6])
                if not np.isfinite(s[:5]).all():
                    raise FloatingPointError(
                        f"the CG broke down at iteration {iterations}: non-finite sums "
                        "(in 3D with fp16 directions, a coefficient contrast beyond "
                        "fp16's range: build the model with fp16=False)"
                    )
                if s[1] <= 0:  # rounding floor, no further step
                    break
                if stop is None:
                    if s[3] <= tol:
                        break
                elif stop(s[4], s[1], s[4] * s[3] / rr):
                    break
                rr = s[3]
            # the last step of x
            p, n = self.buffers[state[0]], np.int64(self.size)
            self.module.pointwise(
                "cg_step" + "16" * self.half, self.size, (x, *unpacked(p), self.red, n)
            )
        self.stream.synchronize()
        return iterations


# --------------------------------- complex BiCGStab ----------------------------------
SC_RHO, SC_ALPHA, SC_OMEGA, SC_P, SC_V, SC_S, SC_ZERO = range(7)  # krylov.cu


class Convergence(NamedTuple):
    """How `BiCGStab.solve` ended; its solution is in `BiCGStab.x` until the next solve."""

    iterations: int  # BiCGStab iterations
    residual: float  # |r| / |b| of the recursive residual r at the end


class BiCGStab:
    """Right-preconditioned BiCGStab on complex planes, one iteration replayed as a CUDA
    graph: its scalars stay on the device (krylov.cu), the host reads |r|^2 once per
    iteration."""

    def __init__(
        self,
        module: Kernels,
        n: int,
        apply: Callable[[cpt.NDArray, cpt.NDArray], None],
        precondition: Callable[[cpt.NDArray, cpt.NDArray], None],
        graph: bool = True,
    ) -> None:
        """The vectors of the iteration.

        Args:
            module: kernels with BiCGStab's (`compile_kernels(..., helmholtz=True)`).
            n: complex entries of a vector, (2 n) float32 planes.
            apply: `apply(x, y)` writes y = A x.
            precondition: `precondition(r, out)` writes M^-1 r into out.
            graph: replay an iteration as a CUDA graph (on the GPU).
        """
        self.module, self.n, self.use_graph = module, n, graph and ON_GPU
        self.apply, self.precondition = apply, precondition
        self.x, self.r, self.r0, self.p, self.v, self.phat, self.shat, self.t = (
            cp.empty(2 * n, cp.float32) for _ in range(8)
        )
        self.red = reduction_buffer(POINTWISE_BLOCKS, 4)
        self.sc = cp.zeros(14, cp.float64)  # 7 complex scalars, SC_*
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.graph = None

    def _dot(self, a: cpt.NDArray, b: cpt.NDArray, slot: int) -> None:
        args = (a, b, np.int64(self.n), self.red, np.int32(slot))
        self.module.pointwise("complex_dot", self.n, args)

    def _scalars(self, stage: int) -> None:
        args = (self.red, self.sc, np.int32(stage))
        self.module.get_function("bicgstab_scalars_kernel")((1,), (1,), args)

    def _combine(self, x, y, w, z, a: int, b: int) -> None:
        """z = x + sc[a] y + sc[b] w."""
        args = (x, y, w, z, self.sc[2 * a :], self.sc[2 * b :], np.int64(self.n))
        self.module.launch("complex_combine", self.n, args)

    def iteration(self) -> None:
        """One step: p, M^-1 p, s, M^-1 s, t, x and r; red[8] = |r|^2, red[10] = r0^H r."""
        r, v, t, n = self.r, self.v, self.t, np.int64(self.n)

        # p, its preconditioned phat and v = A phat
        self._scalars(0)  # beta, from r0^H r of the last step
        self._combine(r, self.p, v, self.p, SC_P, SC_V)
        self.precondition(self.p, self.phat)
        self.apply(self.phat, v)
        self._dot(self.r0, v, 2)
        self._scalars(1)  # alpha

        # s over r, its preconditioned shat, t = A shat; x and r
        self._combine(r, v, v, r, SC_S, SC_ZERO)
        self.precondition(r, self.shat)
        self.apply(self.shat, t)
        # t^H s, |t|^2
        self.module.pointwise("complex_dot2", self.n, (t, r, n, self.red))
        self._scalars(2)  # omega
        args = (self.x, r, self.phat, self.shat, t, self.r0, self.sc, n, self.red)
        self.module.pointwise("bicgstab_update", self.n, args)

    def solve(self, b: cpt.NDArray, rtol: float, maxiter: int) -> Convergence:
        """x from zero for (2 n) float32 planes `b`, until |r| <= rtol |b|; the solution in `x`, valid until the next solve."""
        cp.cuda.get_current_stream().synchronize()
        with self.stream:
            # the start: x = 0, r = r0 = b, p = v = 0, the scalars at their first values
            self.x.fill(0)
            self.r[...] = b
            self.r0[...] = b
            self.p.fill(0)
            self.v.fill(0)
            self.sc.fill(0)
            self.sc[2 * np.array([SC_RHO, SC_ALPHA, SC_OMEGA])] = 1
            self._dot(b, b, 8)
            self._dot(b, b, 10)  # r0^H r
            bb = float(cp.asnumpy(self.red[8])) or 1.0

            # the iterations, the first launched plainly, the rest as one captured graph
            residual, iterations = 1.0, 0
            while residual > rtol and iterations < maxiter:
                if self.use_graph and iterations > 0:  # the first warms the kernels up
                    if self.graph is None:
                        self.stream.begin_capture()
                        self.iteration()
                        self.graph = self.stream.end_capture()
                    self.graph.launch(self.stream)
                else:
                    self.iteration()
                iterations += 1
                # |r| / |b| after the step, one host read per iteration
                residual = float(cp.asnumpy(self.red[8]) / bb) ** 0.5
                if not np.isfinite(residual):  # breakdown
                    break
        self.stream.synchronize()
        return Convergence(iterations, residual)
