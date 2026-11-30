import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import ON_GPU, cp, cpt
from .elements import Material, gradient_matrix, jacobi_bound, stiffness, strain_matrix
from .krylov import BiCGStab
from .multigrid import (
    NULL,
    Kernels,
    Level,
    box_shapes,
    box_weights,
    coarsen,
    compile_kernels,
    free_and_scale,
    galerkin,
    lattice,
    robin_behind,
    stencil_entries,
    view_at,
    with_robin,
)
from .space import Labels, Space, Values
from .voxels import (
    free_mask,
    node_bits,
    split_coefficient,
    voxel_coefficients,
    voxel_values,
)

W_LEVELS = {2: 1, 3: 3}  # most levels with two coarse corrections, per dimension
BETA = {2: 0.5, 3: 0.7}  # shift of the preconditioner per dimension
CUT_STEPS = 2  # Chebyshev steps that may replace a coarse level's V-cycle
CUT_CONTRACTION = 0.6  # largest |p(lambda)| of those steps at the level's Ritz values
HIGH_CONTRACTION = 0.9  # largest |1 - w lambda| of the degree-p Jacobi at the upper half of its Ritz values

_jacobi_zero = cp.ElementwiseKernel(
    "raw float32 b, raw float32 d, float32 w, int64 N",
    "raw float32 x",
    "const float br = b[i], bi = b[i + N], dr = d[i], di = d[i + N];"
    "x[i] = w * (dr * br - di * bi); x[i + N] = w * (dr * bi + di * br)",
    "jacobi_zero",
)  # x = w D^-1 b on complex planes of N nodes, D^-1 the planes d


_complex_reciprocal = cp.ElementwiseKernel(
    "raw float32 d, int64 N",
    "raw float32 dinv",
    "const float a = d[i], b = d[i + N], s = a * a + b * b;"
    "dinv[i] = s > 0.f ? a / s : 0.f; dinv[i + N] = s > 0.f ? -b / s : 0.f",
    "complex_reciprocal",
)  # 1 / d of complex planes of N entries, 0 where d is

_jacobi_update = cp.ElementwiseKernel(
    "raw float32 x, raw float32 b, raw float32 ax, raw float32 d, float32 w, int64 N",
    "raw float32 y",
    "const float rr = b[i] - ax[i], ri = b[i + N] - ax[i + N], dr = d[i], di = d[i + N];"
    "const float yr = x[i] + w * (dr * rr - di * ri), yi = x[i + N] + w * (dr * ri + di * rr);"
    "y[i] = yr; y[i + N] = yi",
    "jacobi_update",
)  # y = x + w D^-1 (b - ax) of complex planes, D^-1 the planes d; y may be x


def _stretch_of(mass: cpt.NDArray) -> cpt.NDArray:
    """The complex (ndim, voxels) PML factors L_d behind the V voxel masses `mass` (`pml_of` in helmholtz_fine.cu)."""
    V = mass.size
    return view_at(mass, 8 * V, (mass.ndim, V), cp.complex64)


_impedance = cp.ElementwiseKernel(
    "raw float32 x, raw float32 r, float32 omega, int64 N",
    "raw float32 y",
    "const float a = omega * r[i]; y[i] += a * x[i + N]; y[i + N] -= a * x[i]",
    "_impedance",
)  # y += -i omega r x on complex planes of N nodes

_combine_stencils = cp.ElementwiseKernel(
    "float32 sk, float32 sr, float32 sg, float32 omega2, float32 beta",
    "float32 cr, float32 ci",
    "cr = sk - omega2 * sr; ci = -omega2 * (sg + beta * sr)",
    "combine_stencils",
)  # the complex stencil A = SK - omega2 SR - i omega2 (SG + beta SR) of a coarse level


def _chebyshev_dampings(low: float, high: float, steps: int) -> list[np.float32]:
    """Jacobi dampings of the Chebyshev polynomial of degree `steps` on [`low`, `high`], its inverse roots."""
    middle, half = (high + low) / 2, (high - low) / 2
    roots = middle + half * np.cos(np.pi * (2 * np.arange(steps) + 1) / (2 * steps))
    return [np.float32(1 / r) for r in roots]


_scale_half = cp.ElementwiseKernel(
    "float32 a, float32 inverse", "float16 h", "h = a * inverse", "scale_half"
)  # a / scale in fp16

_to_planes = cp.ElementwiseKernel(
    "complex64 v, int64 N",
    "raw float32 x",
    "x[i] = v.real(); x[i + N] = v.imag()",
    "to_planes",
)  # complex v as the two float32 planes x

difference = cp.ElementwiseKernel(
    "raw float32 x, raw float32 y, int64 N",
    "complex64 v",
    "v = complex<float>(x[i] - y[i], x[i + N] - y[i + N])",
    "difference",
)  # the complex v of the planes x - y

slowness = cp.ReductionKernel(
    "float32 c, float32 m",
    "float32 y",
    "c > 0.f ? m / c : 0.f",
    "max(a, b)",
    "y = a",
    "0.f",
    "slowness",
)  # max of m / c over the voxels of stiffness c > 0: (k h / omega)^2 of the slowest medium


def _ritz(
    jacobi: Callable[[cpt.NDArray, cpt.NDArray, cpt.NDArray], None],
    free: cpt.NDArray[cp.float32],
    x: cpt.NDArray,
    y: cpt.NDArray,
    steps: int,
    seed: int,
) -> npt.NDArray[np.complex128]:
    """Eigenvalue estimates of D^-1 A by `steps` Arnoldi steps from a random start of `seed` on the `free` dofs.

    Args:
        jacobi: the undamped Jacobi step (x, b, y) -> y = x + D^-1 (b - A x) on complex
            planes, y not x.
        free: (n) 1 at the free dofs, else 0.
        x: (2 n) planes the steps write.
        y: (2 n) planes the steps write.
        steps: Arnoldi steps.
        seed: of the random start.
    """
    if ON_GPU:  # Gram-Schmidt on the device without a host read; no backend name
        from cupy import cublas

    N = free.size
    zero = cp.zeros(2 * N, cp.float32)
    rng = cp.random.default_rng(seed)
    V = cp.zeros((steps + 1, N), cp.complex64)  # fp32 bounds the transient memory
    V[0] = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * free
    V[0] /= cp.linalg.norm(V[0])
    H = cp.zeros((steps + 1, steps), cp.complex64)
    v, h = cp.empty(N, cp.complex64), cp.empty(steps + 1, cp.complex64)
    norm = cp.empty((), cp.float32)

    # the steps, D^-1 A applied as x - (x + D^-1 (0 - A x))
    for j in range(steps):
        _to_planes(V[j], np.int64(N), x)
        jacobi(x, zero, y)  # y = x - D^-1 A x
        difference(x, y, np.int64(N), v)
        # classical Gram-Schmidt twice, no host read
        Vj, hj = V[: j + 1].T, h[: j + 1]
        for _ in range(2):
            if ON_GPU:
                cublas.gemv("H", 1.0, Vj, v, 0.0, hj)
                cublas.gemv("N", -1.0, Vj, hj, 1.0, v)
            else:
                cp.matmul(Vj.T.conj(), v, out=hj)
                v -= Vj @ hj
            H[: j + 1, j] += hj

        # the next vector
        if ON_GPU:
            cublas.nrm2(v, out=norm)
        else:
            norm[...] = cp.linalg.norm(v)
        H[j + 1, j] = norm
        cp.divide(v, norm, out=V[j + 1])
    H = cp.asnumpy(H)
    # an invariant subspace (a small level) ends the steps early
    ends = np.flatnonzero(np.abs(np.diag(H, -1)) < 1e-10)
    m = ends[0] + 1 if ends.size else steps
    return np.linalg.eigvals(H[:m, :m])


def _damping(
    ritz: npt.NDArray[np.complex128], largest: float, bound: float
) -> np.float32:
    """The largest Jacobi damping w of 240 in (0, `largest`] under which every Ritz value lambda of D^-1 A changes by |1 - w lambda| <= `bound` a step; else the one of the least largest change."""
    w = np.linspace(largest, 0, 241)[:-1]
    growths = np.abs(1 - w[:, None] * ritz[None, :]).max(axis=1)
    within = np.flatnonzero(growths <= bound)
    return np.float32(w[within[0] if within.size else np.argmin(growths)])


class Sensitivities(NamedTuple):
    """dJ of a real objective J(u) per voxel, from `Helmholtz.sensitivities`."""

    stiffness: cpt.NDArray  # (voxels per axis) float32 dJ / dc
    density: cpt.NDArray  # (voxels per axis) float32 dJ / drho
    damping: cpt.NDArray  # (voxels per axis) float32 dJ / dgamma


class Wavefield(NamedTuple):
    """The result of `Helmholtz.solve`."""

    u: cpt.NDArray  # (nf, nodes per axis) complex64 field, `space.shape`
    iterations: int  # BiCGStab iterations, two preconditioner cycles each
    residual: float  # |b - A u| / |b| of the iteration's recursive residual


@dataclass
class ComplexLevel(Level):
    """A `Level` of `ComplexMultigrid`: free bit 0, `S` (3, entries) of c K, rho M, rho gamma M, `scale` 1 where free (unscaled vectors), `vectors` (2 N) planes."""

    # fp16 real and imaginary stencil (2, entries) of A / cscale
    C: cpt.NDArray | None = None
    # A = cscale C at `prepare`'s frequency: its largest entry
    cscale: np.float32 = np.float32(1)
    # with a Robin term r: r of the level, the indices of the centre in S, S[2] there
    robin: cpt.NDArray | None = None
    centre: cpt.NDArray | None = None
    rg0: cpt.NDArray | None = None


class ComplexMultigrid:
    """Multigrid of a complex-shifted Helmholtz operator on voxels: the box weights and
    Galerkin products of the real hierarchy of c K, the products of rho M and rho gamma M
    on the same weights, damped Jacobi and a dense coarsest inverse.

    Level 0 is the voxel operator itself (helmholtz_fine.cu); a coarse level combines its three
    stencils for any omega and beta (helmholtz_stencil.cu), so a new frequency only needs `prepare`.
    """

    def __init__(
        self,
        module: Kernels,
        coeff: cpt.NDArray,
        mass: cpt.NDArray,
        free: cpt.NDArray[cp.uint8],
        coarsest_dofs: int = 200,
        *,
        steps: int = 1,
        damping: float = 0.6,
        growth: float = 1.5,
        arnoldi: int = 16,
        resolved: float = 4.5,
        w_levels: int | None = None,
        wmax: float = 1.5,
        table: cpt.NDArray | None = None,
        modulus: float = 1.0,
    ) -> None:
        """The levels and their Galerkin products.

        Args:
            module: the kernels of `compile_kernels(..., helmholtz=True)`.
            coeff: (voxels per axis) stiffness, fp32 or labels, carrying h^(ndim - 2).
            mass: (voxels per axis) complex64 rho (1 + i gamma), carrying h^ndim.
            free: the node bits of level 0 (`voxels.node_bits`), uint8 per node, bit 4
                for a fixed node; the setup writes bit 0 for a free one.
            coarsest_dofs: coarsen until a level has at most this many dofs.
            steps: damped Jacobi steps after the coarse corrections, and before them
                on the coarse levels; level 0 takes one fewer before.
            damping: the Jacobi factor w of x + w D^-1 (b - A x), lowered on a level
                (`prepare`) until no Ritz value lambda of its D^-1 A grows by more than
                `growth` per step, |1 - w lambda| <= growth: on coarse levels the
                indefinite diagonal can be small, D^-1 A large.
            growth: the largest growth of a mode per smoothing step.
            arnoldi: Arnoldi steps per level for the Ritz values.
            resolved: voxels per wavelength from which a level takes two coarse
                corrections (`prepare`, the shortest wavelength), fewer one.
            w_levels: the most levels with two coarse corrections, level 0 always: 0 a
                V-cycle; None for `W_LEVELS` of the dimension (in 2D a coarse level is a
                quarter of its parent: its visits cost more than the iterations they save).
            wmax: box weights above it fall back to the mean of the parents.
            table: (labels) fp32 stiffness of every label, carrying h^(ndim - 2), when
                `coeff` holds labels.
            modulus: the slowest wave's modulus of a unit coefficient (the shear
                modulus of an elastic material), for the wavelength of `resolved`.
        """
        w_levels = W_LEVELS[coeff.ndim] if w_levels is None else w_levels
        if not (steps >= 1 and w_levels >= 0 and damping > 0 and growth >= 1):
            raise ValueError(
                f"need steps >= 1, w_levels >= 0, damping > 0 and growth >= 1, got {steps}, {w_levels}, {damping}, {growth}"
            )
        if not resolved > 0:
            raise ValueError(f"resolved must be > 0, got {resolved}")

        # the settings, and the two parts of the mass as real arrays
        self.module, self.ndim, self.wmax = module, coeff.ndim, wmax
        self.steps, self.damping, self.w_levels = steps, damping, w_levels
        self.growth, self.arnoldi, self.resolved = growth, arnoldi, resolved
        self.coeff, self.mass, self.table = coeff, mass, table
        self.modulus = modulus
        self.rho = cp.ascontiguousarray(mass.real)
        self.rg = cp.ascontiguousarray(mass.imag)
        ndim = self.ndim

        # the levels of the box hierarchy of c K
        nf = self.nf = module.nf
        nodes = tuple(n + 1 for n in coeff.shape)
        self.levels = [ComplexLevel("voxel", nodes, free, coeff=coeff)]
        for shape in box_shapes(nodes, nf, coarsest_dofs)[1:]:
            N = math.prod(shape)
            entries = stencil_entries(ndim, nf, N)
            self.levels[-1].W = box_weights(ndim, nf, N)
            # zeros: the padding of the last group of 32 nodes enters `prepare`'s scale
            # with a PML two more: the real and imaginary part of its stretch
            S = cp.zeros((3 + 2 * module.pml, entries), cp.float32)
            C = cp.empty((2, entries), cp.float16)
            bits, scale = cp.empty(N, cp.uint8), cp.empty(nf * N, cp.float32)
            self.levels.append(
                ComplexLevel("stencil", shape, bits, S=S, scale=scale, C=C)
            )
        for k, lv in enumerate(self.levels):
            for name in "xyr" + "b" * (k > 0):
                lv.vectors[name] = cp.empty(2 * nf * lv.N, cp.float32)
        self.dinv = cp.zeros(
            2 * nf * self.levels[0].N, cp.float32
        )  # level 0, `prepare`
        self.dmax = cp.zeros(1, cp.float32)
        self.ainv, self.frequency, self.corrected = None, None, w_levels
        self.cut, self.cut_dampings = None, []
        self.setup()

    def setup(self, keep_dampings: bool = False) -> None:
        """Free bits, box weights and the three Galerkin products of every level, in place; the dampings `prepare` estimated per frequency forgotten unless `keep_dampings`."""
        if not keep_dampings:
            self.kept = {}  # (omega, beta): the dampings, cut and its dampings
        fine, module = self.levels[0], self.module
        cp.copyto(self.rho, self.mass.real)  # the mass may have been written in place
        cp.copyto(self.rg, self.mass.imag)
        c = voxel_values(self.coeff, self.table)
        self.slowness = float(slowness(c, self.rho)) / self.modulus
        module.launch("fine_free", fine.N, (self.coeff, fine.free, NULL, *fine.lattice))
        for lv, co in zip(self.levels[:-1], self.levels[1:]):
            # the box weights of c K, its product and those of the two mass parts on them
            if lv.kind == "voxel":
                coarsen(module, lv, co, self.coeff, co.S[0], self.wmax)
                lattices = (*lv.lattice, *co.lattice)
                for m, S in zip((self.rho, self.rg), co.S[1:]):
                    args = (m, lv.free, lv.W, S, *lattices)
                    module.launch("galerkin_mass", co.N, args, y=self.nf)
                # with a PML the stretched stiffness besides
                if module.pml:  # sum_d c (L_d - 1) K_d, real and imaginary part
                    lam, part = (
                        _stretch_of(self.mass),
                        cp.zeros_like(co.S[3]),
                    )  # padding 0
                    for k, S in enumerate(co.S[3:]):
                        S.fill(0)
                        for d in range(self.ndim):
                            factor = lam[d].real - 1 if k == 0 else lam[d].imag
                            m = (c * factor.reshape(c.shape)).astype(cp.float32)
                            args = (m, np.int32(d), lv.free, lv.W, part, *lattices)
                            module.launch("galerkin_axis", co.N, args)
                            S += part
            else:
                # a stencil level: the products of its three operators
                coarsen(module, lv, co, lv.S[0], co.S[0], self.wmax)
                for S, Sc in zip(lv.S[1:], co.S[1:]):
                    galerkin(module, lv, co, S, Sc)
            # free where the stiffness diagonal is, the transfers unscaled
            free_and_scale(module, co, co.S[0], self.dmax)
            cp.not_equal(co.scale, 0, out=co.scale, casting="unsafe")

            # the lumped Robin term, added to the centre of rho gamma M by `prepare`
            if module.robin:
                nf = module.nf
                r = lv.robin if lv.robin is not None else robin_behind(lv.free, nf)
                co.robin = cp.empty(nf * co.N, cp.float32)
                args = (r, co.robin, lv.free, lv.W, *lv.lattice, *co.lattice)
                module.launch("robin_restrict", co.N, args)
                # entry (f, f) of the centre block of node n (`grouped`, common.cuh)
                n, f = cp.arange(co.N), cp.arange(nf)[:, None]
                entries = (3**self.ndim + 1) // 2 * nf * nf
                co.centre = (((n >> 5) * entries + f * nf + f) * 32 + (n & 31)).ravel()
                co.rg0 = co.S[2][co.centre]
        self.frequency = None

    def prepare(self, omega: float, beta: float) -> None:
        """The diagonals, stencils and dampings of the levels for angular frequency `omega` and shift `beta`; the cut level or the coarsest inverse."""
        if self.frequency == (omega, beta):
            return
        self.frequency = (omega, beta)
        self.omega2, self.beta = np.float32(omega**2), np.float32(beta)
        for lv in self.levels[1:]:  # -i omega r = -omega^2 i (r / omega)
            if lv.robin is not None:
                lv.S[2][lv.centre] = lv.rg0 + lv.robin / np.float32(omega)
        fine = self.levels[0]
        args = (self.coeff, self.mass, fine.free, self.dinv, *fine.lattice)
        self.module.launch(
            "helmholtz_fine_diagonal", fine.N, (*args, self.omega2, self.beta)
        )
        # two coarse corrections on the levels that resolve the shortest wavelength
        kh = omega * math.sqrt(self.slowness)
        resolved = sum(2 * math.pi >= kh * 2**k * self.resolved for k in range(30))
        self.corrected = min(self.w_levels, max(1, resolved))

        # per level its stencil, damping (the largest within `growth`) and the `cut`
        kept = self.kept.get((omega, beta))
        self.w = [np.float32(self.damping)] * len(self.levels)
        self.cut, self.cut_dampings = None, []
        for k in range(len(self.levels) - 1):
            if k > 0:
                self._combine(self.levels[k])
            if kept is not None:  # the dampings of an earlier material
                self.w, self.cut, self.cut_dampings = list(kept[0]), *kept[1:]
                if k == self.cut:
                    return
                continue
            # else its damping from the Ritz values of its D^-1 A
            ritz = self._ritz(k, self.arnoldi)
            self.w[k] = _damping(ritz, self.damping, self.growth)

            # the first level below the corrected ones that two Chebyshev steps contract
            if k >= max(1, self.corrected) and ritz.real.min() > 0:
                steps = _chebyshev_dampings(
                    ritz.real.min(), 1.2 * ritz.real.max(), CUT_STEPS
                )
                p = np.prod([1 - wi * ritz for wi in steps], axis=0)
                if np.abs(p).max() <= CUT_CONTRACTION:
                    self.cut, self.cut_dampings = k, steps
                    self.kept[omega, beta] = (list(self.w), k, steps)
                    return
        self.kept[omega, beta] = (list(self.w), None, [])

        # the coarsest level densely, inverted on the device
        k, lv = len(self.levels) - 1, self.levels[-1]
        size = self.nf * lv.N
        AR, AI = (cp.zeros((size, size), cp.float32) for _ in range(2))
        if k > 0:
            args = (*lv.S, lv.free, *lv.lattice, self.omega2, self.beta, AR, AI)
            self.module.launch("helmholtz_stencil_dense", lv.N, args)
        else:  # the voxels themselves, a column per unit vector
            unit, column = cp.zeros(2 * size, cp.float32), lv.vectors["y"]
            for j in range(size):
                unit[j - 1], unit[j] = 0, 1
                self.apply(0, unit, column, omega, beta)
                AR[:, j], AI[:, j] = column[:size], column[size:]

        # its inverse on the free nodes
        A = AR + 1j * AI.astype(cp.complex128)
        free = cp.flatnonzero(free_mask(lv.free, self.nf))
        inverse = cp.zeros_like(A)
        if free.size:
            inverse[cp.ix_(free, free)] = cp.linalg.inv(A[cp.ix_(free, free)])
        self.ainv = cp.stack([inverse.real, inverse.imag]).astype(cp.float32)

    def _combine(self, lv: ComplexLevel) -> None:
        """The complex stencil of coarse level `lv` at `prepare`'s frequency: fp16 times its largest entry."""
        cr, ci = _combine_stencils(*lv.S[:3], self.omega2, self.beta)
        if len(lv.S) > 3:  # the stretch of a PML; the shift times the whole mass
            cr += lv.S[3] + self.omega2 * self.beta * lv.S[2]
            ci += lv.S[4]
        largest = float(cp.maximum(cp.abs(cr).max(), cp.abs(ci).max())) or 1.0
        lv.cscale = np.float32(largest)
        for c, h in zip((cr, ci), lv.C):
            _scale_half(c, np.float32(1 / largest), h)

    def _operator(self, k: int, omega: float | None = None, beta: float = 0.0) -> tuple:
        """The kernel arguments of level k after its vectors, of `prepare`'s frequency by default."""
        lv = self.levels[k]
        data = (self.coeff, self.mass, lv.free) if k == 0 else (*lv.S, lv.free)
        if omega is None:
            return (*data, *lv.lattice, self.omega2, self.beta)
        return (*data, *lv.lattice, np.float32(omega**2), np.float32(beta))

    def apply(
        self, k: int, x: cpt.NDArray, y: cpt.NDArray, omega: float, beta: float = 0.0
    ) -> None:
        """y = A x on level k (planes) for `omega` and `beta`, y not x."""
        args = (x, y, *self._operator(k, omega, beta))
        if k == 0:
            self.module.march("helmholtz_fine_apply", self.levels[0].shape, args)
        else:
            self.module.launch("helmholtz_stencil_apply", self.levels[k].N, args)

    def residual(
        self,
        k: int,
        x: cpt.NDArray,
        b: cpt.NDArray,
        y: cpt.NDArray,
        omega: float | None = None,
        beta: float = 0.0,
    ) -> None:
        """y = b - A x on level k for `omega` and `beta` (default: `prepare`'s, on a coarse level the only one), y not x."""
        lv = self.levels[k]
        if k == 0:
            args = (x, b, y, *self._operator(k, omega, beta))
            self.module.march("helmholtz_fine_residual", lv.shape, args)
        elif omega is None:
            args = (x, b, y, *lv.C, lv.cscale, lv.free, *lv.lattice)
            self.module.launch("helmholtz_stencil_residual", lv.N, args)
        else:
            raise ValueError(f"level {k} has the stencil of `prepare`'s frequency only")

    def smooth(
        self,
        k: int,
        x: cpt.NDArray | None,
        b: cpt.NDArray,
        y: cpt.NDArray,
        w: float | None = None,
    ) -> None:
        """y = x + w D^-1 (b - A x) on level k, x None for zero, w the level's damping by default; y not x."""
        lv = self.levels[k]
        w = self.w[k] if w is None else np.float32(w)
        if k > 0:
            args = (NULL if x is None else x, b, y, w, *lv.C, lv.cscale, lv.free)
            args = (*args, *lv.lattice)
            self.module.launch("helmholtz_stencil_jacobi", lv.N, args)
        elif x is None:
            n = self.nf * lv.N
            _jacobi_zero(b, self.dinv, w, np.int64(n), y, size=n)
        else:
            args = (x, b, y, self.dinv, w, *self._operator(0))
            self.module.march("helmholtz_fine_jacobi", lv.shape, args)

    def _ritz(self, k: int, steps: int) -> npt.NDArray[np.complex128]:
        """Eigenvalue estimates of D^-1 A of level k at `prepare`'s frequency, `steps` Arnoldi steps."""
        lv = self.levels[k]
        jacobi = functools.partial(self.smooth, k, w=1.0)
        free = free_mask(lv.free, self.nf).ravel()
        return _ritz(jacobi, free, lv.vectors["x"], lv.vectors["y"], steps, k)

    def _transfer_args(self, k: int) -> tuple:
        """The arguments of transfer.cu's complex transfers between level k and k + 1 after the vectors."""
        lv, co = self.levels[k], self.levels[k + 1]
        scales = (NULL if k == 0 else lv.scale, co.scale)
        return (lv.W, lv.free, *scales, *lv.lattice, *co.lattice)

    def _restrict(self, k: int, r: cpt.NDArray, bc: cpt.NDArray) -> None:
        """bc = P^T r from level k to level k + 1, both planes in one launch."""
        self.module.launch(
            "complex_restrict", self.levels[k + 1].N, (r, bc, *self._transfer_args(k))
        )

    def _prolong(self, k: int, xc: cpt.NDArray, out: cpt.NDArray) -> None:
        """out = P xc from level k + 1 to level k, both planes in one launch."""
        args = (xc, out, *self._transfer_args(k), np.int32(0))
        self.module.launch("complex_prolong", self.levels[k + 1].N, args)

    def _correct(self, k: int, xc: cpt.NDArray, x: cpt.NDArray) -> None:
        """x += P xc from level k + 1 to level k, both planes in one launch."""
        args = (xc, x, *self._transfer_args(k), np.int32(1))
        self.module.launch("complex_prolong", self.levels[k + 1].N, args)

    def cycle(
        self, b: cpt.NDArray, k: int = 0, out: cpt.NDArray | None = None
    ) -> cpt.NDArray:
        """A cycle for A x = b on level k from zero (`prepare` first); returns the buffer of x, `out` if given."""
        lv = self.levels[k]
        x, y = lv.vectors["x"], lv.vectors["y"]
        if k == self.cut:  # Chebyshev steps instead of the cycle below
            self.smooth(k, None, b, x, w=self.cut_dampings[0])
            for wi in self.cut_dampings[1:]:
                self.smooth(k, x, b, y, w=wi)
                x, y = y, x
            return x

        # the coarsest level: its dense inverse
        if k == len(self.levels) - 1:
            size = self.nf * lv.N
            args = (*self.ainv, b, x, np.int32(size))
            self.module.launch("complex_matvec", 32 * size, args)
            return x

        # smoothing, or on level 0 the first coarse correction: x = P (cycle of P^T b)
        r, co = lv.vectors["r"], self.levels[k + 1]
        corrections = 2 if k < self.corrected and k + 2 < len(self.levels) else 1
        pre = self.steps - (k == 0)
        if pre == 0:
            self._restrict(0, b, co.vectors["b"])
            self._prolong(0, self.cycle(co.vectors["b"], 1), x)
            corrections -= 1
        else:
            self.smooth(k, None, b, x)
            for _ in range(pre - 1):
                self.smooth(k, x, b, y)
                x, y = y, x

        # the coarse corrections and the smoothing after them
        for _ in range(corrections):
            self.residual(k, x, b, r)
            self._restrict(k, r, co.vectors["b"])
            self._correct(k, self.cycle(co.vectors["b"], k + 1), x)
        for i in range(self.steps):
            target = out if out is not None and i == self.steps - 1 else y
            self.smooth(k, x, b, target)
            x, y = target, x
        return x


class ComplexHighOrder:
    """The degree-p level of `Helmholtz` (helmholtz_high.cu) over the voxel `ComplexMultigrid`, nf components:
    damped Jacobi, w = 4 / (3 lambda) with lambda the element's Jacobi bound, lowered per
    frequency until it contracts the upper half of the Ritz values of D^-1 A by
    `HIGH_CONTRACTION` (a PML's stretch turns them complex), the interpolation I of the
    voxel corners at the degree-p nodes and I^T, and the voxel cycle as the coarse
    correction (Q1 within Qp: the Galerkin coarse level is the voxel one).
    """

    def __init__(
        self,
        module: Kernels,
        coeff: cpt.NDArray,
        mass: cpt.NDArray,
        free: cpt.NDArray[cp.uint8],
        p: int,
        material: Material,
        coarse: ComplexMultigrid,
        *,
        steps: int = 2,
        robin: cpt.NDArray | None = None,
    ) -> None:
        """The free bits and vectors of the level.

        Args:
            module: the kernels of `compile_kernels(..., p=p, helmholtz=True)`.
            coeff: (voxels per axis) stiffness, fp32 or labels, carrying h^(ndim - 2).
            mass: (voxels per axis) complex64 rho (1 + i gamma), carrying h^ndim; with
                a PML times prod(s), its factors L_d behind (`Helmholtz.kmass`).
            free: the node bits of the degree-p nodes (`voxels.node_bits`), bit 4 + f
                for a fixed component f; bit f becomes its free bit.
            p: element degree.
            material: the physics of a unit stiffness, a scalar field or an elastic
                solid.
            coarse: the hierarchy of the voxels below.
            steps: Jacobi steps before and after the coarse correction.
            robin: (nf * nodes) coefficients r of the term -i omega r u per component,
                None for none.
        """
        self.module, self.coeff, self.mass, self.p = module, coeff, mass, p
        self.nf = material.nf
        self.robin, self.rf = robin, None  # r, and r on the free nodes (`_free_robin`)
        self.coarse, self.steps, self.free = coarse, steps, free
        self.ndim = ndim = coeff.ndim
        self.shape = tuple(p * n + 1 for n in coeff.shape)
        self.N = math.prod(self.shape)
        self.corners = coarse.levels[0]
        # threads of an element pass: the voxels of colour 0, the largest
        self.colour_voxels = math.prod((n + 1) // 2 for n in coeff.shape)
        self._elements("helmholtz_high_free", (coeff, free, *self.corners.lattice))
        self._free_robin()
        lam = jacobi_bound(stiffness(ndim, material, p))
        # the unstretched element's damping, the one at `prepare`'s frequency, all estimated
        self.largest = np.float32(4 / (3 * lam))
        self.w, self.kept = self.largest, {}
        self.x, self.y, self.r, self.ax, self.dinv = (
            cp.empty(2 * self.nf * self.N, cp.float32) for _ in range(5)
        )
        # the coarse right-hand side
        self.bc = cp.empty(2 * self.nf * self.corners.N, cp.float32)
        self.frequency = None

    def setup(self, keep_dampings: bool = False) -> None:
        """The free bits after new voxel coefficients (written in place); `prepare` again, with the dampings it estimated per frequency forgotten unless `keep_dampings`."""
        if not keep_dampings:
            self.kept = {}
        cp.bitwise_and(self.free, np.uint8(0xF0), out=self.free)
        self._elements(
            "helmholtz_high_free", (self.coeff, self.free, *self.corners.lattice)
        )
        self._free_robin()
        self.frequency = None

    def _free_robin(self) -> None:
        """rf = r on the free nodes, in place: captured graphs hold its address."""
        if self.robin is None:
            return
        if self.rf is None:
            self.rf = cp.empty_like(self.robin)
        cp.multiply(self.robin, free_mask(self.free, self.nf).ravel(), out=self.rf)

    def _elements(self, name: str, args: tuple) -> None:
        """An element pass of helmholtz_high.cu, a launch per parity colour of the voxels."""
        for colour in range(2**self.ndim):
            self.module.launch(name, self.colour_voxels, (*args, np.int32(colour)))

    def _operator(self, omega: float, beta: float) -> tuple:
        lattice = self.corners.lattice
        data = (self.coeff, self.mass, self.free, *lattice, np.int64(self.N))
        return (*data, np.float32(omega**2), np.float32(beta))

    def apply(
        self, x: cpt.NDArray, y: cpt.NDArray, omega: float, beta: float = 0.0
    ) -> None:
        """y = A x on the free degree-p nodes (planes), y not x."""
        y.fill(0)
        operator = self._operator(omega, beta)
        self._elements("helmholtz_high_apply", (x, y, *operator[:3], *operator[3:]))
        if self.robin is not None:  # rf: a replayed graph allocates nothing
            n = self.nf * self.N
            _impedance(x, self.rf, np.float32(omega), np.int64(n), y, size=n)

    def prepare(self, omega: float, beta: float) -> None:
        """The diagonal of the shifted operator, its damping and the voxel hierarchy for `omega` and `beta`."""
        if self.frequency == (omega, beta):
            return
        self.frequency = (omega, beta)
        self.coarse.prepare(omega, beta)
        n = self.nf * self.N
        D = cp.zeros(2 * n, cp.float32)
        operator = self._operator(omega, beta)
        self._elements("helmholtz_high_diagonal", (*operator[:3], D, *operator[3:]))
        if self.robin is not None:
            D[n:] -= np.float32(omega) * self.rf
        _complex_reciprocal(D, np.int64(n), self.dinv, size=n)

        # the damping: the largest that contracts the upper half of the Ritz values
        if (omega, beta) not in self.kept:
            jacobi = functools.partial(self.smooth, w=1.0)
            free = free_mask(self.free, self.nf).ravel()
            ritz = _ritz(jacobi, free, self.x, self.y, self.coarse.arnoldi, 0)
            high = ritz[np.abs(ritz) >= np.abs(ritz).max() / 2]
            self.kept[omega, beta] = _damping(high, self.largest, HIGH_CONTRACTION)
        self.w = self.kept[omega, beta]

    def smooth(
        self,
        x: cpt.NDArray | None,
        b: cpt.NDArray,
        y: cpt.NDArray,
        w: float | None = None,
    ) -> None:
        """y = x + w D^-1 (b - A x) at `prepare`'s frequency, x None for zero, w the level's damping by default; y not x."""
        n = self.nf * self.N
        w = self.w if w is None else np.float32(w)
        if x is None:
            _jacobi_zero(b, self.dinv, w, np.int64(n), y, size=n)
            return
        self.apply(x, self.ax, *self.frequency)
        _jacobi_update(x, b, self.ax, self.dinv, w, np.int64(n), y, size=n)

    def cycle(self, b: cpt.NDArray, out: cpt.NDArray | None = None) -> cpt.NDArray:
        """A cycle for A x = b from zero (`prepare` first); returns the buffer of x, `out` if given."""
        x, y = self.x, self.y
        self.smooth(None, b, x)
        for _ in range(self.steps - 1):
            self.smooth(x, b, y)
            x, y = y, x

        # the coarse correction from the voxel corners, the smoothing after it
        self.apply(x, self.ax, *self.frequency)
        cp.subtract(b, self.ax, out=self.r)
        corners, n = self.corners, np.int64(self.N)
        args = (self.r, self.bc, corners.free, *corners.lattice, n)
        self.module.launch("helmholtz_high_restrict", corners.N, args)
        xc = self.coarse.cycle(self.bc)
        args = (xc, x, self.free, *corners.lattice, n)
        self.module.launch("helmholtz_high_prolong", self.N, args)

        # the smoothing after it, its last step into `out`
        for i in range(self.steps):
            target = out if out is not None and i == self.steps - 1 else y
            self.smooth(x, b, target)
            x, y = target, x
        return x


def _planes(v: npt.ArrayLike) -> cpt.NDArray:
    """The real and the imaginary part of the complex `v`, one float32 vector."""
    v = cp.asarray(v, cp.complex64).reshape(-1)
    return cp.concatenate([v.real, v.imag])


class Helmholtz:
    """Time-harmonic waves on a voxel grid, -div(c C grad u) - omega^2 rho (1 + i gamma) u = f.

    Acoustics (a scalar u, `materials.conduction`) or elastodynamics (u the displacement,
    C of `materials.elasticity`). A voxel carries its stiffness c (0 for void: its nodes
    are removed, a sound-hard obstacle or a free surface) and its complex mass m = rho (1 +
    i gamma), gamma the damping of a sponge; m = i sigma / omega is a conductor without
    inertia (eddy currents, A for u), m = 0 a static region. The operator is
    sum_e c_e K_e + sigma_e M_e with sigma = -omega^2 (m + i beta Re m), beta the shift of
    a preconditioner (0 for the problem itself). Complex vectors are (2, nf, nodes per
    axis) float32: the real planes of the nf components, then the imaginary ones.
    """

    def __init__(
        self,
        space: Space,
        stiffness: Values | Labels,
        material: Material,
        *,
        mass: Values,
        fixed: npt.ArrayLike | None = None,
        robin: npt.ArrayLike | None = None,
        stretch: npt.ArrayLike | None = None,
        coarsest_dofs: int = 200,
    ) -> None:
        """The voxel data and the complex hierarchy below it.

        Args:
            space: the grid, element degree p (a `ComplexHighOrder` level over the voxel
                hierarchy above 1; up to 3 in 3D, 2 for an elastic solid) and the
                components nf of the material.
            stiffness: the stiffness c of every voxel, 0 for void.
            material: the physics of a unit stiffness: acoustics is `isotropic(ndim)` of
                `materials.conduction`, elastodynamics a material of
                `materials.elasticity`.
            mass: complex rho (1 + i gamma) of every voxel, real and imaginary part >= 0
                in the solid, 0 in the void.
            fixed: `space.shape` booleans, the Dirichlet dofs (u = 0); None for none.
            robin: `space.shape` coefficients r >= 0 of the term -i omega r u per
                component: the face weights times sqrt(rho c) absorb at normal incidence
                (`boundary.Robin(sqrt(rho c))`), in a solid sqrt(rho (lambda + 2 mu)) on
                the normal component and sqrt(rho mu) on the others; None for none.
            stretch: (ndim, voxels per axis) complex coordinate stretch s_d of a perfectly
                matched layer (`boundary.pml`), 1 outside it: the stiffness of axis d
                times prod(s) / s_d^2, the mass times prod(s); a scalar field (3D up to
                p = 2).
            coarsest_dofs: dofs of the coarsest level at most, inverted densely.
        """
        grid, h = space.grid, space.grid.h
        self.space, self.degree = space, space.degree
        self.ndim = ndim = grid.ndim
        p = space.degree
        scalar = material.kinematics is gradient_matrix and len(material.C) == ndim
        elastic = material.kinematics is strain_matrix and material.nf == ndim
        if not (scalar or elastic):
            raise ValueError(
                f"material must be a scalar field or an elastic solid of {ndim}D, got {material}"
            )
        self.material, self.nf = material, material.nf
        if material.nf != space.nf:
            raise ValueError(f"material has {material.nf} components, space {space.nf}")

        # the voxel stiffnesses and masses times h^(ndim - 2) and h^ndim
        kscale = np.float32(h ** (ndim - 2))
        array, self.table = split_coefficient(stiffness, grid.voxels)
        self.coeff = voxel_coefficients(array, self.table, kscale)
        solid = voxel_values(self.coeff, self.table) > 0
        self.coeff_scale, self.mass_scale = kscale, np.float32(h**ndim)
        self.mass = cp.empty(solid.shape, cp.complex64)
        # the kernels' masses: times prod(s) with a PML, its factors L_d behind them
        self.kmass, self.product = self.mass, None
        if stretch is not None:
            s = cp.asarray(stretch, cp.complex64)
            if s.shape != (ndim, *solid.shape):
                raise ValueError(
                    f"stretch has shape {s.shape}, expected {(ndim, *solid.shape)}"
                )
            if not bool((cp.isfinite(s) & (s.real > 0) & (s.imag >= 0)).all()):
                raise ValueError(
                    "stretch must be finite, real part > 0, imaginary part >= 0"
                )
            V = solid.size
            buffer = cp.empty((1 + ndim) * V, cp.complex64)
            self.product = s.prod(axis=0)
            buffer[V:] = (self.product / s**2).ravel()
            self.kmass = buffer[:V].reshape(solid.shape)
        # the complex masses
        if not isinstance(mass, Values):
            raise ValueError(f"mass is Values of complex masses, got {type(mass)}")
        self._set_mass(mass.array, solid)

        # the Dirichlet bits: of the degree-p nodes, and at the voxel corners
        self.nodes = space.nodes
        self.N = math.prod(self.nodes)
        fixed = cp.zeros(space.shape, cp.bool_) if fixed is None else fixed
        bits = node_bits(fixed, self.nf, self.nodes)
        if robin is not None:  # behind the bits (`robin_of` in common.cuh)
            bits = with_robin(bits, robin, self.nf)
        vertices = bits.reshape(self.nodes)[(slice(None, None, p),) * ndim]
        corners = cp.ascontiguousarray(vertices).reshape(-1)  # bits itself at p = 1

        # the hierarchy: the voxels, and above them the degree-p level
        labels = self.table is not None
        module = compile_kernels(
            ndim,
            material,
            labels,
            p=p,
            helmholtz=True,
            robin=robin is not None,
            pml=stretch is not None,
        )
        if robin is not None and p > 1:  # the corners take I^T r, behind their bits
            corners = with_robin(corners, self._corner_robin(module, bits), self.nf)
        table = None if self.table is None else cp.asarray(self.table * kscale)
        # the slowest wave of a unit coefficient: the shear modulus of a solid
        modulus = float(np.linalg.eigvalsh(np.array(material.C)).min())
        self.multigrid = ComplexMultigrid(
            module,
            self.coeff,
            self.kmass,
            corners,
            coarsest_dofs,
            table=table,
            modulus=modulus,
        )
        self.high_order = None
        if p > 1:
            args = (module, self.coeff, self.kmass, bits, p, material, self.multigrid)
            r = None if robin is None else robin_behind(bits, self.nf)
            self.high_order = ComplexHighOrder(*args, robin=r)
        # the node bits of the top level, set again in place by `update`
        top = self.multigrid.levels[0] if self.high_order is None else self.high_order
        self.free = top.free
        self.krylov = None  # the BiCGStab of the last (omega, beta), built by `solve`
        self.frequency = None

    def _corner_robin(self, module: Kernels, bits: cpt.NDArray) -> cpt.NDArray:
        """I^T of the degree-p Robin coefficients behind `bits` at the voxel corners, unmasked, per component."""
        shape = tuple((n - 1) // self.degree + 1 for n in self.nodes)
        corners, n = math.prod(shape), self.nf * self.N
        r = cp.concatenate([robin_behind(bits, self.nf), cp.zeros(n, cp.float32)])
        out = cp.empty(2 * self.nf * corners, cp.float32)
        every = cp.full(corners, 2**self.nf - 1, cp.uint8)
        args = (r, out, every, *lattice(shape), np.int64(self.N))
        module.launch("helmholtz_high_restrict", corners, args)
        return out[: self.nf * corners]

    def _set_mass(self, mass: npt.ArrayLike, solid: cpt.NDArray) -> None:
        """The validated complex voxel masses times h^ndim into `mass`."""
        m = cp.asarray(mass, cp.complex64)
        if m.shape != solid.shape:
            raise ValueError(f"mass has shape {m.shape}, expected {solid.shape}")
        valid = cp.where(solid, (m.real >= 0) & (m.imag >= 0), m == 0)
        if not bool(valid.all()):
            raise ValueError(
                "mass must have real and imaginary part >= 0 in the solid, 0 in the void"
            )
        cp.multiply(m, self.mass_scale, out=self.mass)
        if self.product is not None:
            cp.multiply(self.mass, self.product, out=self.kmass)

    def update(
        self,
        stiffness: Values,
        *,
        mass: Values,
        keep_dampings: bool = False,
    ) -> None:
        """New voxel stiffnesses (fp32, not labels) and masses in place: the hierarchy rebuilt, the next `solve` prepares its frequency again.

        Args:
            stiffness: the stiffness of every voxel, 0 for void.
            mass: the complex rho (1 + i gamma) of every voxel, as at construction.
            keep_dampings: reuse the Jacobi dampings and the cut that `prepare` estimated
                at each frequency (Arnoldi steps, most of its cost) instead of estimating
                them anew: for a material close to the last, as after an optimizer step;
                BiCGStab's residual stays the check.
        """
        if self.table is not None:
            raise ValueError("update needs Values, the model holds labels")
        c, table = split_coefficient(stiffness, self.coeff.shape)
        if table is not None or not isinstance(mass, Values):
            raise ValueError("update takes Values of the stiffness and the mass")
        cp.multiply(c, self.coeff_scale, out=self.coeff)
        self._set_mass(mass.array, self.coeff > 0)
        self.multigrid.setup(keep_dampings)
        if self.high_order is not None:
            self.high_order.setup(keep_dampings)
        self.frequency = None

    def apply(
        self, x: cpt.NDArray, y: cpt.NDArray, omega: float, beta: float = 0.0
    ) -> None:
        """y = A x on the free dofs, complex `space.shape`; y must not be x."""
        planes = cp.empty(2 * x.size, cp.float32)
        self._apply(_planes(x), planes, omega, beta)
        y[...] = (planes[: x.size] + 1j * planes[x.size :]).reshape(y.shape)

    def _apply(
        self, x: cpt.NDArray, y: cpt.NDArray, omega: float, beta: float = 0.0
    ) -> None:
        """y = A x on the free nodes, complex planes (2, nodes); y must not be x."""
        if self.high_order is None:
            self.multigrid.apply(0, x, y, omega, beta)
        else:
            self.high_order.apply(x, y, omega, beta)

    def residual(
        self,
        x: cpt.NDArray,
        b: cpt.NDArray,
        y: cpt.NDArray,
        omega: float,
        beta: float = 0.0,
    ) -> None:
        """y = b - A x on the free dofs, complex `space.shape`; y may be b, not x."""
        planes = _planes(b)
        self._residual(_planes(x), planes, planes, omega, beta)
        y[...] = (planes[: x.size] + 1j * planes[x.size :]).reshape(y.shape)

    def _residual(
        self,
        x: cpt.NDArray,
        b: cpt.NDArray,
        y: cpt.NDArray,
        omega: float,
        beta: float = 0.0,
    ) -> None:
        """y = b - A x on the free nodes, complex planes; y may be b, not x."""
        if self.high_order is None:
            self.multigrid.residual(0, x, b, y, omega, beta)
        else:
            ax = cp.empty_like(x)
            self.high_order.apply(x, ax, omega, beta)
            cp.subtract(b, ax, out=y)

    def solve(
        self,
        load: npt.ArrayLike,
        omega: float,
        *,
        beta: float | None = None,
        rtol: float = 1e-6,
        maxiter: int = 1000,
    ) -> Wavefield:
        """The complex field u of the nodal loads `load` at angular frequency `omega`, u = 0 at the fixed nodes.

        Args:
            load: `space.shape` complex nodal loads, read at the free dofs.
            omega: angular frequency.
            beta: shift of the preconditioner, a cycle on the operator with rho (1 + i
                (gamma + beta)) for rho (1 + i gamma); None for `BETA` of the dimension.
            rtol: stop at |b - A u| <= rtol |b|.
            maxiter: BiCGStab iterations at most.
        """
        beta = BETA[self.ndim] if beta is None else beta
        if not (omega > 0 and beta > 0):
            raise ValueError(f"omega and beta must be > 0, got {omega}, {beta}")
        load = cp.asarray(load, cp.complex64)
        shape = self.space.shape
        if load.shape != shape:
            raise ValueError(f"load has shape {load.shape}, expected {shape}")
        top = self.multigrid if self.high_order is None else self.high_order
        free = free_mask(self.free, self.nf).ravel()
        b = cp.concatenate([load.real.ravel() * free, load.imag.ravel() * free])
        # the graph of an iteration captures omega, beta and the dampings: one per pair
        if self.krylov is None or self.frequency != (omega, beta):
            top.prepare(omega, beta)
            self.krylov = BiCGStab(
                self.multigrid.module,
                self.nf * self.N,
                lambda x, y: self._apply(x, y, omega),
                lambda r, out: top.cycle(r, out=out),
            )
            self.frequency = (omega, beta)
        iterations, residual = self.krylov.solve(b, rtol, maxiter)
        if not np.isfinite(residual):  # a breakdown, not a field
            raise RuntimeError(
                f"BiCGStab broke down after {iterations} iterations; with a PML lower its strength"
            )
        x = self.krylov.x
        n = self.nf * self.N
        u = (x[:n] + 1j * x[n:]).reshape(shape)
        return Wavefield(u.astype(cp.complex64), iterations, residual)

    def _voxel_products(
        self, kernel: str, u: cpt.NDArray, v: cpt.NDArray, out: cpt.NDArray
    ) -> None:
        """The products of the planes `u` and `v` in every voxel into `out` by the top level's `kernel` (helmholtz_fine_ or helmholtz_high_ `sensitivity`: 3 per voxel, `axes`: 2 ndim per voxel)."""
        args = (u, v, out, *self.multigrid.levels[0].lattice)
        if self.high_order is None:
            name = f"helmholtz_fine_{kernel}"
        else:
            name, args = f"helmholtz_high_{kernel}", (*args, np.int64(self.N))
        self.multigrid.module.launch(name, self.coeff.size, args)

    def sensitivities(
        self, u: cpt.NDArray, adjoint: cpt.NDArray, omega: float
    ) -> Sensitivities:
        """dJ / dc, dJ / drho and dJ / dgamma per voxel of a real objective J(u).

        With g = dJ / du (Wirtinger: dJ = 2 Re(g^T du), e.g. conj(u) at a receiver for
        |u|^2 there), the adjoint lambda solves A^T lambda = A lambda = g (`solve` with load
        g). Then dJ / dp = -2 Re(lambda^T (dA / dp) u): dA / dc_e = K_e, dA / drho_e =
        -omega^2 (1 + i gamma_e) M_e and dA / dgamma_e = -i omega^2 rho_e M_e.

        Args:
            u: complex field of `solve` at `omega`, shaped as its loads.
            adjoint: complex lambda, shaped as `u`.
            omega: angular frequency.
        """
        x, y, voxels = _planes(u), _planes(adjoint), self.coeff.size
        out = cp.empty(3 * voxels, cp.float32)
        self._voxel_products("sensitivity", x, y, out)
        k, mr, mi = (part.reshape(self.coeff.shape) for part in out.reshape(3, -1))
        # with a PML the stiffness products per axis, weighed by the stretch
        if self.product is not None:  # the stretched stiffness and mass of a PML
            z = cp.empty(2 * self.ndim * voxels, cp.float32)
            self._voxel_products("axes", x, y, z)
            z = z.reshape(self.ndim, 2, *self.coeff.shape)
            lam = _stretch_of(self.kmass).reshape(self.ndim, *self.coeff.shape)
            k = (lam * (z[:, 0] + 1j * z[:, 1])).sum(axis=0).real.astype(cp.float32)
            zm = self.product * (mr + 1j * mi)
            mr, mi = zm.real.astype(cp.float32), zm.imag.astype(cp.float32)

        # dJ / dp = -2 Re(lambda^T (dA / dp) u), in the units of the stored coefficients
        kscale, mscale = self.coeff_scale, self.mass_scale
        rho = self.mass.real / mscale
        gamma = cp.where(
            rho > 0, self.mass.imag / mscale / cp.where(rho > 0, rho, 1), 0
        )
        w2 = np.float32(omega**2)
        return Sensitivities(
            -2 * kscale * k,
            2 * w2 * mscale * (mr - gamma * mi),
            -2 * w2 * mscale * rho * mi,
        )
