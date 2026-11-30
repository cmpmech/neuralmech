"""Time integrators of u_t = L u + N(u) in Fourier space: IFRK4 and ETDRK4.

On the GPU a step allocates nothing: the transforms run planned into preallocated buffers
and the stage arithmetic runs in fused elementwise kernels, so `cuvox.core.graphs`
replays a step as a CUDA graph.
"""

import functools
import math
from collections.abc import Callable

import numpy as np

from ..core.backend import cp, cpt


_IFRK4 = (
    ("T u, H half, T a, {real} dt", "T s", "s = half * (u + dt / {cast}(2) * a)"),
    ("T u, H half, T b, {real} dt", "T s", "s = half * u + dt / {cast}(2) * b"),
    ("T u, H half, T c, {real} dt", "T s", "s = half * half * u + dt * half * c"),
    (
        "H half, T a, T b, T c, T d, {real} dt",
        "T u",
        "u = half * half * (u + dt / {cast}(6) * a) + half * dt / {cast}(3) * (b + c) "
        "+ dt / {cast}(6) * d",
    ),
)  # the stage combinations of integrating-factor RK4
_ETDRK4 = (
    ("T v, C e2, C q, T n", "T s", "s = e2 * v + q * n"),
    ("T a, C e2, C q, T nb, T nv", "T s", "s = e2 * a + q * ({cast}(2) * nb - nv)"),
    (
        "C e, C f1, C f2, C f3, T nv, T na, T nb, T nc",
        "T v",
        "v = e * v + f1 * nv + {cast}(2) * f2 * (na + nb) + f3 * nc",
    ),
)  # those of ETDRK4, in the order of Kassam and Trefethen's operations


# -------------------------------------- helpers --------------------------------------
@functools.cache
def _kernels(
    stages: tuple[tuple[str, str, str], ...], name: str, real: str
) -> tuple[cp.ElementwiseKernel, ...]:
    """The kernels `name`_k of the (inputs, outputs, body) `stages`, `{real}` the type `real` and `{cast}` its C type."""
    cast = "float" if real == "float32" else "double"
    return tuple(
        cp.ElementwiseKernel(
            inputs.format(real=real), outputs, body.format(cast=cast), f"{name}_{k}"
        )
        for k, (inputs, outputs, body) in enumerate(stages)
    )


def _real(u_hat: cpt.NDArray) -> type:
    """The real type of the complex half spectrum `u_hat`; ValueError for a real array."""
    if not cp.iscomplexobj(u_hat):
        raise ValueError(f"u_hat must be a complex half spectrum, not {u_hat.dtype}")
    return np.float32 if u_hat.dtype == cp.complex64 else np.float64


def _coefficients(
    values: tuple[cpt.NDArray, ...],
    L: cpt.NDArray,
    u_hat: cpt.NDArray,
    dealias: cpt.NDArray[cp.bool_] | None,
) -> tuple[cpt.NDArray, ...]:
    """`values`, functions of `L`, masked by `dealias` in the step's type: `u_hat`'s real type where `L` is real, else its own."""
    if np.broadcast_shapes(np.shape(L), u_hat.shape) != u_hat.shape:
        raise ValueError(
            f"L of shape {np.shape(L)} does not broadcast to {u_hat.shape}"
        )
    if dealias is not None and (
        dealias.dtype != cp.bool_
        or np.broadcast_shapes(dealias.shape, u_hat.shape) != u_hat.shape
    ):
        raise ValueError(
            f"dealias must be bool, broadcast to {u_hat.shape}: "
            f"{dealias.dtype} of {dealias.shape}"
        )
    complex_ = cp.iscomplexobj(L)
    dtype = u_hat.dtype if complex_ else _real(u_hat)
    parts = (c if complex_ else c.real for c in values)
    return tuple((c if dealias is None else c * dealias).astype(dtype) for c in parts)


# ---------------------------------- time integrators ---------------------------------
def define_ifrk4(
    u_hat: cpt.NDArray,
    L: cpt.NDArray,
    dt: float,
    nonlinear: Callable[[cpt.NDArray, cpt.NDArray], None],
    *,
    dealias: cpt.NDArray[cp.bool_] | None = None,
) -> Callable[[int], None]:
    """The `step(t)` of integrating-factor RK4 advancing `u_hat` in place by `dt`.

    Integrates u_t = L u + N(u) in Fourier space with the real or complex `L`, broadcast to
    `u_hat`, through exp(L dt / 2) in the precision of `L`, times `dealias` where given (the
    modes it drops leave the linear part); `nonlinear(v_hat, out)` writes N(v) into `out`
    and leaves `v_hat` as it is.
    """
    real = _real(u_hat)
    (half,) = _coefficients((cp.exp(L * dt / 2),), L, u_hat, dealias)
    stage_b, stage_c, stage_d, new = _kernels(_IFRK4, "ifrk4", np.dtype(real).name)
    dt = real(dt)
    a, b, c, d, s = (cp.empty_like(u_hat) for _ in range(5))

    def step(t):
        nonlinear(u_hat, a)
        stage_b(u_hat, half, a, dt, s)
        nonlinear(s, b)
        stage_c(u_hat, half, b, dt, s)
        nonlinear(s, c)
        stage_d(u_hat, half, c, dt, s)
        nonlinear(s, d)
        new(half, a, b, c, d, dt, u_hat)

    return step


def define_etdrk4(
    u_hat: cpt.NDArray,
    L: cpt.NDArray,
    dt: float,
    nonlinear: Callable[[cpt.NDArray, cpt.NDArray], None],
    *,
    dealias: cpt.NDArray[cp.bool_] | None = None,
    contour: int = 32,
) -> Callable[[int], None]:
    """The `step(t)` of exponential time differencing RK4 advancing `u_hat` in place by `dt`.

    Integrates u_t = L u + N(u) in Fourier space with the real or complex `L`, broadcast to
    `u_hat`, whose phi functions come in float64 from the mean over `contour` points of a
    circle of radius 1 around every L dt (Kassam and Trefethen 2005), times `dealias` where
    given (the modes it drops stay zero); `nonlinear(v_hat, out)` writes N(v) into `out` and
    leaves `v_hat` as it is.
    """
    real = _real(u_hat)
    if contour < 1:
        raise ValueError(f"contour needs at least one point, not {contour}")

    # the phi functions of L dt, by the mean over a circle where L dt is near 0
    Ldt = cp.asarray(L, cp.complex128) * dt
    E, E2 = cp.exp(Ldt), cp.exp(Ldt / 2)
    Q, f1, f2, f3 = (cp.zeros(Ldt.shape, cp.complex128) for _ in range(4))
    for j in range(contour):
        LR = Ldt + cp.exp(1j * math.pi * (j + 0.5) / contour)
        eLR = cp.exp(LR)
        Q += dt / contour * ((cp.exp(LR / 2) - 1) / LR)
        f1 += dt / contour * ((-4 - LR + eLR * (4 - 3 * LR + LR**2)) / LR**3)
        f2 += dt / contour * ((2 + LR + eLR * (LR - 2)) / LR**3)
        f3 += dt / contour * ((-4 - 3 * LR - LR**2 + eLR * (4 - LR)) / LR**3)
    E, E2, Q, f1, f2, f3 = _coefficients((E, E2, Q, f1, f2, f3), L, u_hat, dealias)

    # the stages, each nonlinear term kept for the last combination
    half_stage, c_stage, new = _kernels(_ETDRK4, "etdrk4", np.dtype(real).name)
    a, b, c, nv, na, nb, nc = (cp.empty_like(u_hat) for _ in range(7))

    def step(t):
        nonlinear(u_hat, nv)
        half_stage(u_hat, E2, Q, nv, a)
        nonlinear(a, na)
        half_stage(u_hat, E2, Q, na, b)
        nonlinear(b, nb)
        c_stage(a, E2, Q, nb, nv, c)
        nonlinear(c, nc)
        new(E, f1, f2, f3, nv, na, nb, nc, u_hat)

    return step
