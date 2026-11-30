"""Dendritic solidification of a pure melt: an anisotropic phase coupled to heat diffusion.

`kobayashi` and `karma` return the phase, a `Model` of the field `phi` that reads the
temperature `T`; the heat is a `diffusion` model its rate couples into. The flux of the phase
lives on the links, from the face gradient `grad`; the anisotropy is a value (`cubic`,
`fold`) whose CUDA gives that flux.
"""

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ...core.backend import cp
from ..members import Lattice, Model
from ..rates import Rates

A1 = 5 * math.sqrt(2) / 8  # thin-interface constants of the symmetric model
A2 = 47 / 75
FLAT = 1e-12  # |grad phi|^2 under which a link carries no flux


# -------------------------------- discretization setup -------------------------------
class Anisotropy(NamedTuple):
    """An interface energy eps^2 a(n)^2 |grad phi|^2 / 2, by its flux over eps^2 on a link."""

    flux: (
        str  # CUDA assigning q along `axis` from the face gradient g[NDIM], g2 >= FLAT
    )
    hessian: str  # CUDA assigning dq[NDIM], the derivatives of q in g, as the flux
    constants: dict[str, float]  # the names `flux` and `hessian` read
    stiffness: float  # largest interface stiffness over the directions, over eps^2
    ndim: int | None  # the dimension it is stated in, None for any


def cubic(delta: float) -> Anisotropy:
    """a(n) = 1 - 3 delta + 4 delta sum_d n_d^4: Kobayashi's 1 + delta cos(4 theta) in 2D, Karma and Rappel's cubic form in 3D."""
    # beyond 1/15 the interface stiffness turns negative along some direction
    if not 0 <= delta < 1 / 15:
        raise ValueError(f"cubic anisotropy needs 0 <= delta < 1/15, got {delta}")
    flux = (
        "rate_t g4 = 0; for (int e = 0; e < NDIM; e++) g4 += g[e] * g[e] * g[e] * g[e]; "
        "const rate_t iso = 1 - 3 * DELTA, A = iso * g2 + 4 * DELTA * g4 / g2, x = g[axis]; "
        "const rate_t dA = 2 * iso * x + 4 * DELTA * (4 * x * x * x / g2 - 2 * x * g4 / (g2 * g2)); "
        "q = A * dA / g2 - A * A * x / (g2 * g2)"
    )
    # q = dE/dg[axis] of E = A^2 / (2 g2), A = a g2: dq the row `axis` of E's Hessian
    hessian = (
        "rate_t g4 = 0, dA[NDIM]; for (int e = 0; e < NDIM; e++) g4 += g[e] * g[e] * g[e] * g[e]; "
        "const rate_t iso = 1 - 3 * DELTA, A = iso * g2 + 4 * DELTA * g4 / g2, x = g[axis]; "
        "const rate_t g22 = g2 * g2, g23 = g22 * g2; "
        "for (int e = 0; e < NDIM; e++) "
        "dA[e] = 2 * iso * g[e] + 4 * DELTA * (4 * g[e] * g[e] * g[e] / g2 - 2 * g[e] * g4 / g22); "
        "for (int e = 0; e < NDIM; e++) { "
        "const rate_t y = g[e], same = e == axis ? 1 : 0; "
        "const rate_t ddA = 2 * iso * same + 4 * DELTA * (12 * x * x * same / g2 "
        "- 8 * (x * x * x * y + x * y * y * y) / g22 - 2 * same * g4 / g22 + 8 * x * y * g4 / g23); "
        "dq[e] = (dA[axis] * dA[e] + A * ddA) / g2 - 2 * A * (dA[axis] * y + dA[e] * x) / g22 "
        "- A * A * same / g22 + 4 * A * A * x * y / g23; }"
    )
    stiffness = (1 + delta) * (1 + 16 * delta)
    return Anisotropy(flux, hessian, {"DELTA": delta}, stiffness, None)


def fold(j: int, delta: float) -> Anisotropy:
    """Kobayashi's a(theta) = 1 + delta cos(j theta) in 2D, theta the direction of grad phi."""
    if not (j >= 1 and j == int(j) and 0 <= delta < 1 / max(j * j - 1, 1)):
        raise ValueError(
            f"fold needs an integer j >= 1, 0 <= delta < 1/(j^2 - 1): {j}, {delta}"
        )
    # cospi, sinpi: fast math makes cos and sin intrinsics, inexact at j theta
    flux = (
        "const rate_t theta = atan2(g[1], g[0]), a = 1 + DELTA * cospi(J_PI * theta), "
        "da = -DELTA * J * sinpi(J_PI * theta); "
        "q = a * (axis == 0 ? a * g[0] - da * g[1] : a * g[1] + da * g[0])"
    )
    # q = a (a g[axis] + s da g[other]), s = -1 along axis 0, theta' = (-g[1], g[0]) / g2
    hessian = (
        "const rate_t theta = atan2(g[1], g[0]), a = 1 + DELTA * cospi(J_PI * theta), "
        "da = -DELTA * J * sinpi(J_PI * theta), dda = -DELTA * J * J * cospi(J_PI * theta); "
        "const rate_t t[] = {-g[1] / g2, g[0] / g2}, k = da * da + a * dda, s = axis ? 1 : -1; "
        "for (int e = 0; e < 2; e++) "
        "dq[e] = 2 * a * da * t[e] * g[axis] + (e == axis ? a * a : 0) "
        "+ s * (k * t[e] * g[1 - axis] + (e == axis ? 0 : a * da))"
    )
    constants = {"DELTA": delta, "J": j, "J_PI": j / math.pi}
    stiffness = (1 + delta) ** 2 * (1 + (j * j - 1) * delta)
    return Anisotropy(flux, hessian, constants, stiffness, 2)


def kobayashi(
    lattice: Lattice,
    anisotropy: Anisotropy,
    *,
    tau: float = 3e-4,
    epsilon: float = 0.01,
    alpha: float = 0.9,
    gamma: float = 10.0,
    equilibrium: float = 1.0,
) -> Model:
    """Kobayashi's phase in [0, 1], driven by the temperature `T` it reads.

    `tau phi_t = div(F) + phi (1 - phi) (phi - 1/2 + m)` with `m = alpha / pi atan(gamma
    (equilibrium - T))`; its latent heat is the `Rate` of `phi` coupled into the heat. Its
    transposed rates, the cotangent `phi_bar`, transpose the flux through the anisotropy's
    Hessian. Raises ValueError where `dt` passes the phase's explicit limit or the
    anisotropy is stated in another dimension.
    """
    _check(lattice, anisotropy, tau, epsilon, wells=1)
    # atanf on a float: double transcendentals run at a fraction
    body = (
        "const rate_t m = ALPHA_PI * atanf(GAMMA * float(EQUILIBRIUM - T)); "
        "dphi = (div(phi) + phi * (1 - phi) * (phi - rate_t(0.5) + m)) * INV_TAU"
    )
    reverse = (
        "const rate_t m = ALPHA_PI * atanf(GAMMA * float(EQUILIBRIUM - T)), "
        "u = GAMMA * float(EQUILIBRIUM - T), wells = phi * (1 - phi), scaled = phi_bar * INV_TAU; "
        "ddiv(phi_bar) = scaled; "
        "dphi_bar = div(phi_bar) + ((1 - 2 * phi) * (phi - rate_t(0.5) + m) + wells) * scaled; "
        "dT = -wells * ALPHA_PI * GAMMA / (1 + u * u) * scaled"
    )
    constants = {"INV_TAU": 1 / tau, "ALPHA_PI": alpha / math.pi}
    constants |= {"GAMMA": gamma, "EQUILIBRIUM": equilibrium}
    return _phase(lattice, body, constants, epsilon, anisotropy, reverse)


def karma(
    lattice: Lattice,
    delta: float,
    *,
    tau: float = 1.0,
    epsilon: float = 1.0,
    diffusivity: float = 1.0,
) -> Model:
    """Karma and Rappel's thin-interface phase in [-1, 1], driven by the undercooling `T` it reads.

    `tau a(n)^2 phi_t = div(F) + phi (1 - phi^2) - lambda T (1 - phi^2)^2` with the cubic
    anisotropy `delta`, `a(n)` along the node's gradient and `lambda = coupling(tau,
    epsilon, diffusivity)` of the heat's `diffusivity`, into which half the `Rate` of `phi`
    couples. Raises as `kobayashi`.
    """
    anisotropy = cubic(delta)
    _check(lattice, anisotropy, tau * (1 - 2 * delta) ** 2, epsilon, wells=2)
    body = (
        "const rate_t ih[] = INV_H; rate_t g2 = 0, g4 = 0; "
        "for (int d = 0; d < NDIM; d++) { "
        "const rate_t c = (nb(phi, d, 1) - nb(phi, d, 0)) * ih[d] / (open(d, 0) + open(d, 1) == 2 ? 2 : 1); "
        "g2 += c * c; g4 += c * c * c * c; } "
        "const rate_t a = g2 < FLAT ? rate_t(1) : 1 - 3 * DELTA + 4 * DELTA * g4 / (g2 * g2), "
        "cap = 1 - phi * phi; "
        "dphi = (div(phi) + phi * cap - LAMBDA * T * cap * cap) * INV_TAU / (a * a)"
    )
    constants = {"INV_TAU": 1 / tau, "LAMBDA": coupling(tau, epsilon, diffusivity)}
    return _phase(lattice, body, constants, epsilon, anisotropy)


def coupling(tau: float, epsilon: float, diffusivity: float) -> float:
    """The coupling lambda of `karma` that cancels the interface kinetics."""
    return diffusivity * tau / (A2 * epsilon**2)


# -------------------------------------- helpers --------------------------------------
def _check(
    lattice: Lattice, anisotropy: Anisotropy, tau: float, epsilon: float, wells: int
) -> None:
    """Raise unless the lattice's `dt` is within the explicit limit of the phase, `tau` its shortest relaxation."""
    if anisotropy.ndim not in (None, lattice.grid.ndim):
        raise ValueError(
            f"the anisotropy is stated in {anisotropy.ndim}D, the lattice is "
            f"{lattice.grid.ndim}D"
        )
    inv_h2 = sum(h**-2 for h in lattice.dx)
    limit = 2 * tau / (4 * epsilon**2 * anisotropy.stiffness * inv_h2 + wells)
    if not 0 < lattice.dt <= limit:
        raise ValueError(f"dt {lattice.dt} exceeds the explicit limit {limit:.3g}")
    if not lattice.diagonals:
        raise ValueError("the face gradient needs a lattice with diagonals")


def _phase(
    lattice: Lattice,
    body: str,
    constants: dict[str, float],
    epsilon: float,
    anisotropy: Anisotropy,
    reverse: str | None = None,
) -> Model:
    """The phase of `body` reading `T`, the link flux eps^2 h q of `anisotropy`, none below FLAT; with `reverse`, its transposed body, the flux transposed by the Hessian."""
    spacing = ", ".join(f"H{d}" for d in range(lattice.grid.ndim))
    gradient = (
        f"const rate_t h[] = {{{spacing}}}; rate_t g[NDIM], g2 = 0, q = 0; "
        "for (int d = 0; d < NDIM; d++) { g[d] = grad(phi, d); g2 += g[d] * g[d]; } "
    )
    flux = gradient + f"if (g2 >= FLAT) {{ {anisotropy.flux}; }} Fphi = EPSILON2 * h[axis] * q"
    constants = (
        constants | anisotropy.constants | {"EPSILON2": epsilon**2, "FLAT": FLAT}
    )
    constants |= {f"H{d}": h for d, h in enumerate(lattice.dx)}
    rates = Rates(("phi",), body, constants, flux)
    if reverse is None:
        return Model(lattice, rates, inputs={"T": None})

    # the flux cotangent through the Hessian onto the face gradient
    transposed = gradient + (
        f"if (g2 >= FLAT) {{ rate_t dq[NDIM]; {anisotropy.hessian}; "
        "for (int e = 0; e < NDIM; e++) dgrad(phi_bar, e) = EPSILON2 * h[axis] * Fphi_bar * dq[e]; }"
    )
    reversed_ = Rates(("phi_bar",), reverse, {}, transposed)
    return Model(lattice, rates, inputs={"T": None}, transposed=reversed_)


def nucleus(
    phase: Model,
    radius: float,
    center: npt.ArrayLike | None = None,
    *,
    melt: float = 0.0,
) -> None:
    """Set the phase to a solid ball of `radius` nodes at `center` (the middle of the voxels by default) in a melt `melt`."""
    extent = phase.lattice.grid.voxels
    point = np.asarray(extent) / 2 if center is None else np.asarray(center)
    axes = [cp.arange(n, dtype=phase.lattice.dtype) for n in extent]
    grids = cp.meshgrid(*axes, indexing="ij")
    ball = sum((g - a) ** 2 for g, a in zip(grids, point)) <= radius**2
    phase.read(phase.phi)[...] = cp.where(ball, 1, melt)
