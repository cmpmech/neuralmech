"""Cement hydration: a multiphase Allen-Cahn model coupled to heat and solute diffusion.

`hydration` makes the phases `phi0`, `phi1`, ..., a `Model` reading the temperature `T` and
the concentration `c`, then the `diffusion` of each, and the couplings between them: the
phases give the diffusions the media's coefficients and the growth's releases. Within a
node the phases advance in order, each seeing the ones before it already advanced by the
pass's `dt`. `T` is stored as its deviation from the initial temperature, which keeps the
small per-step heat increments above float32 round-off (`components` and `averages` add it
back); the helpers read the lattice's fields `T` and `c`.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ...core.backend import cp, cpt
from ...core.coupling import Coupling
from ...core.grid import Grid
from ..members import Lattice, Model
from ..rates import Rates
from .diffusion import diffusion

GAS_CONSTANT = 8.314  # J/(mol K)
ZERO_CELSIUS = 273.15  # K


# -------------------------------- discretization setup -------------------------------
@dataclass(frozen=True)
class Phase:
    """One solid phase: its Allen-Cahn kinetics and what its growth does to the medium."""

    mobility: float  # Allen-Cahn mobility L
    epsilon: float  # gradient energy coefficient
    overlap: float  # penalty kappa on coexisting phases
    prefactor: float  # Arrhenius frequency factor A
    activation: float  # activation energy E_a, J/mol
    equilibrium: float  # equilibrium concentration c_eq
    heat: float  # temperature change per unit growth K_T
    release: float  # concentration change per unit growth K_C
    thermal_diffusivity: float
    diffusivity: float  # of the solute


# tricalcium silicate dissolves (it grows backwards), releasing heat and solute
C3S = Phase(
    mobility=100.0,
    epsilon=0.02,
    overlap=0.1,
    prefactor=1.0e6,
    activation=35000.0,
    equilibrium=24.0,
    heat=-2.8,
    release=-0.81,
    thermal_diffusivity=0.01,
    diffusivity=0.002,
)
# calcium silicate hydrate precipitates from the pore solution
CSH = Phase(
    mobility=100.0,
    epsilon=0.015,
    overlap=5.0,
    prefactor=2.0e7,
    activation=42000.0,
    equilibrium=20.0,
    heat=1.5,
    release=-0.55,
    thermal_diffusivity=0.02,
    diffusivity=0.015,
)


class Hydration(NamedTuple):
    """The models of `hydration` on one lattice and the couplings between them, for `Coupled`."""

    phases: Model  # phi0, phi1, ...: reads T and c, outputs the media and the releases
    temperature: Model  # T, the deviation from the initial temperature, a `diffusion`
    concentration: Model  # c, the solute, a `diffusion`
    couplings: tuple[Coupling, ...]  # T, c into the phases; media, releases into the diffusions


def hydration(
    lattice: Lattice,
    phases: tuple[Phase, ...] = (C3S, CSH),
    *,
    thermal_diffusivity: float = 0.04,
    diffusivity: float = 0.18,
    temperature: float = 19.5,
    water_below: float = 0.99,
    isotropic: bool = False,
) -> Hydration:
    """Dissolution and precipitation of solid `phases` in pore water, with the diffusion of their heat `T` and solute `c`.

    Each phase relaxes a double well tilted by its undersaturation, at an Arrhenius rate in
    the local temperature, and penalized where it overlaps another phase. The outputs are the
    media's `thermal_diffusivity` and `diffusivity` after the step (the phases' coefficients,
    plus the pore water's, `thermal_diffusivity` and `diffusivity`, wherever the phases sum
    below `water_below`) and the `heat` and `release` of the growth, coupled into the
    `diffusion` of `T` and `c`, made after the phases: the lattice holds the phases, `T`,
    `c`. `temperature` is the initial one in degrees Celsius, the reference `T` is stored
    against. `isotropic` takes the 9- or 19-point `isolap` (the lattice needs `diagonals`),
    else the 5- or 7-point `lap`, in all three. Raises ValueError for no phases or a `dt`
    past the explicit limit of the phases or of the media.
    """
    if not phases:
        raise ValueError("hydration needs at least one phase")
    if isotropic and not lattice.diagonals:
        raise ValueError("the isotropic stencil needs a lattice with diagonals")

    # the summed coefficient of a node, phases and water at once, bounds the diffusion
    inv_h2 = sum(h**-2 for h in lattice.dx)
    thermal = thermal_diffusivity + sum(p.thermal_diffusivity for p in phases)
    solute = diffusivity + sum(p.diffusivity for p in phases)
    limit = 1 / (2 * max(thermal, solute) * inv_h2)
    # a phase is stiffened by its interface, its well (curvature at most 1) and overlap
    for p in phases:
        others = 2 * p.overlap * (len(phases) - 1)
        stiffness = 4 * p.epsilon**2 * inv_h2 + 1 + others
        limit = min(limit, 2 / (p.mobility * stiffness))
    if not 0 < lattice.dt <= limit:
        raise ValueError(f"dt {lattice.dt} exceeds the explicit stability limit {limit:.3g}")

    # the phases in order, each overlap from the phases before it already advanced
    laplacian = "isolap" if isotropic else "lap"
    body = ["const float kelvin = float(T) + KELVIN"]
    for n in range(len(phases)):
        q = [f"new{j}" if j < n else f"phi{j}" for j in range(len(phases)) if j != n]
        others = " + ".join(f"{x} * {x}" for x in q) or "rate_t(0)"
        well = f"phi{n} * (phi{n} - 1) * (phi{n} - rate_t(0.5) + tilt{n})"
        body += [
            # float in every precision: double transcendentals run at a fraction
            f"const float rate{n} = PREFACTOR{n} * __expf(-ACTIVATION{n} / kelvin)",
            f"const rate_t tilt{n} = atanf(rate{n} * float(c - EQUILIBRIUM{n})) * INV_PI",
            f"dphi{n} = MOBILITY{n} * (EPSILON2_{n} * {laplacian}(phi{n}) - {well} "
            f"- OVERLAP2_{n} * phi{n} * ({others}))",
            f"const rate_t new{n} = phi{n} + dt * dphi{n}",
        ]

    # the media from the advanced phases, pore water wherever the solid is incomplete
    solid = " + ".join(f"new{n}" for n in range(len(phases)))
    body += [f"const bool water = {solid} < WATER_BELOW"]
    for medium, release, pore, kind, coupling in (
        ("thermal_diffusivity", "heat", "THERMAL_PORE", "THERMAL", "HEAT"),
        ("diffusivity", "release", "DIFFUSIVITY_PORE", "DIFFUSIVITY", "RELEASE"),
    ):
        alpha = f"(water ? {pore} : rate_t(0))"
        alpha += "".join(f" + {kind}{n} * new{n}" for n in range(len(phases)))
        source = " + ".join(f"{coupling}{n} * dphi{n}" for n in range(len(phases)))
        body += [f"{medium} = {alpha}", f"{release} = {source}"]

    constants = {
        "TEMPERATURE": temperature,
        "KELVIN": temperature + ZERO_CELSIUS,
        "WATER_BELOW": water_below,
        "THERMAL_PORE": thermal_diffusivity,
        "DIFFUSIVITY_PORE": diffusivity,
        "INV_PI": 1 / math.pi,
    }
    for n, p in enumerate(phases):
        constants |= {
            f"MOBILITY{n}": p.mobility,
            f"EPSILON2_{n}": p.epsilon**2,
            f"OVERLAP2_{n}": 2 * p.overlap,
            f"PREFACTOR{n}": p.prefactor,
            f"ACTIVATION{n}": p.activation / GAS_CONSTANT,
            f"EQUILIBRIUM{n}": p.equilibrium,
            f"HEAT{n}": p.heat,
            f"RELEASE{n}": p.release,
            f"THERMAL{n}": p.thermal_diffusivity,
            f"DIFFUSIVITY{n}": p.diffusivity,
        }
    names = tuple(f"phi{n}" for n in range(len(phases)))
    model = Model(
        lattice,
        Rates(names, "; ".join(body), constants),
        inputs={"T": None, "c": None},
        outputs=("thermal_diffusivity", "heat", "diffusivity", "release"),
    )

    # the temperature and the concentration after the phases, read by them, fed their media
    heat_model = diffusion(lattice, "T", isotropic=isotropic)
    solute_model = diffusion(lattice, "c", isotropic=isotropic)
    couplings = (
        Coupling(heat_model.T, model.T),
        Coupling(solute_model.c, model.c),
        Coupling(model.thermal_diffusivity, heat_model.diffusivity),
        Coupling(model.heat, heat_model.source),
        Coupling(model.diffusivity, solute_model.diffusivity),
        Coupling(model.release, solute_model.source),
    )
    return Hydration(model, heat_model, solute_model, couplings)


# -------------------------------------- helpers --------------------------------------
def _nodes(phases: Model) -> cpt.NDArray:
    """A view of the lattice's current state on the nodes inside the ghost ring, (*voxels, nf)."""
    return phases.lattice.state[phases.lattice.inside]


def _slot(phases: Model, name: str) -> int:
    """The index of the lattice's field `name` in its state."""
    return phases.lattice.fields.index(name)


def slabs(
    phases: Model, thickness: int, *, solid: float = 24.01, pore: float = 19.9
) -> None:
    """Initial state: the first phase fills `thickness` nodes at both ends of axis 0.

    The solid holds concentration `solid`, the pore water `pore`, all at the initial
    temperature. The upper slab is one node thicker, as in the reference code.
    """
    nodes, k, c = _nodes(phases), _slot(phases, "phi0"), _slot(phases, "c")
    nodes[:thickness, ..., k] = 1
    nodes[nodes.shape[0] - thickness - 1 :, ..., k] = 1
    nodes[..., c] = cp.where(nodes[..., k] >= 0.99, solid, pore)


def particle(
    phases: Model,
    radius: npt.ArrayLike,
    center: npt.ArrayLike | None = None,
    *,
    solid: float = 24.01,
    pore: float = 19.9,
) -> None:
    """Initial state: the first phase fills a ball of `radius` nodes around each `center`.

    `center` is one point or (count, ndim) points of the voxels, by default their middle,
    and `radius` one radius or one per point; balls wrap around the faces. The solid holds
    concentration `solid`, the pore water `pore`, all at the initial temperature.
    """
    extent = phases.lattice.grid.voxels
    centers = np.atleast_2d(np.asarray(extent) / 2 if center is None else center)
    radii = np.broadcast_to(radius, len(centers))
    inside_ball = cp.zeros(extent, dtype=cp.bool_)
    # each ball in its own bounding box, so many small particles stay cheap
    for point, r in zip(centers, radii):
        axes = [cp.arange(math.floor(a - r), math.ceil(a + r) + 1) for a in point]
        grids = cp.meshgrid(*axes, indexing="ij")
        ball = sum((g - a) ** 2 for g, a in zip(grids, point)) <= r**2
        box = cp.ix_(*[x % n for x, n in zip(axes, extent)])
        inside_ball[box] |= ball
    nodes = _nodes(phases)
    nodes[..., _slot(phases, "phi0")] = inside_ball
    nodes[..., _slot(phases, "c")] = cp.where(inside_ball, solid, pore)


def shell_sites(
    grid: Grid,
    radius: float,
    count: int,
    rng: np.random.Generator,
    center: npt.ArrayLike | None = None,
) -> npt.NDArray[np.int64]:
    """Seed centres at distance `radius` from `center`, in directions drawn without repeat.

    The candidates are 360 equally spaced directions in 2D and a Fibonacci lattice of 720
    on the sphere in 3D. `center` defaults to the middle of the voxels.

    Returns:
        (count, ndim) indices of the voxels.
    """
    if grid.ndim == 2:
        angle = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        directions = np.stack([np.cos(angle), np.sin(angle)], -1)
    else:
        k = np.arange(720) + 0.5
        z = 1 - 2 * k / 720
        azimuth = np.pi * (1 + 5**0.5) * k
        ring = np.sqrt(1 - z**2)
        directions = np.stack([ring * np.cos(azimuth), ring * np.sin(azimuth), z], -1)
    center = np.asarray(grid.voxels) / 2 if center is None else np.asarray(center)
    pick = rng.choice(len(directions), count, replace=False)
    return np.rint(center + radius * directions[pick]).astype(np.int64)


def seed_sites(
    grid: Grid, thickness: int, count: int, rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    """Seed centres on the inner faces of the two `slabs`, drawn without repeat.

    The candidates are a lattice of about `3 * count` points across each face (a row of
    them in 2D), and each face draws its own `count`.

    Returns:
        (count, 2, ndim) indices of the voxels, the lower and the upper face per seeding
        event.
    """
    extent = grid.voxels
    m = math.ceil((3 * count - 2) ** (1 / (grid.ndim - 1))) + 2
    axes = [
        np.ceil(np.linspace(0, n, m)).astype(np.int64)[1:-1] - 1 for n in extent[1:]
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, grid.ndim - 1)
    sites = np.empty((count, 2, grid.ndim), dtype=np.int64)
    for side, row in enumerate((thickness - 1, extent[0] - thickness - 1)):
        sites[:, side, 0] = row
        sites[:, side, 1:] = points[rng.choice(len(points), count, replace=False)]
    return sites


def seed(
    phases: Model,
    centers: npt.ArrayLike,
    radius: int,
    *,
    phase: int = 1,
    value: float = 0.8,
    shape: str = "box",
) -> None:
    """Set `phase` to `value` around each of `centers`, in a box of half-width `radius`.

    `centers` index the voxels and wrap around the faces; `shape="ball"` keeps only the
    nodes within `radius` of the centre, a round seed in place of the reference's square one.
    """
    if shape not in ("box", "ball"):
        raise ValueError(f"shape is box or ball, not {shape}")
    field = _nodes(phases)[..., _slot(phases, phases.rates.fields[phase])]
    offsets = cp.arange(-radius, radius + 1)
    grids = cp.meshgrid(*[offsets] * field.ndim, indexing="ij")
    ball = sum(g**2 for g in grids) <= radius**2
    for center in np.atleast_2d(centers):
        box = cp.ix_(*[(a + offsets) % n for a, n in zip(center, field.shape)])
        field[box] = value if shape == "box" else cp.where(ball, value, field[box])


def solids(phases: Model) -> cpt.NDArray:
    """A view of the phases on the voxels, (nphase, *voxels)."""
    k = _slot(phases, "phi0")
    return cp.moveaxis(_nodes(phases)[..., k : k + len(phases.rates.fields)], -1, 0)


class Components(NamedTuple):
    """The fields of a hydration state on the voxels."""

    phases: cpt.NDArray  # (nphase, *voxels), a view
    temperature: cpt.NDArray  # (*voxels), degrees Celsius, a new array
    concentration: cpt.NDArray  # (*voxels), a view


def components(phases: Model) -> Components:
    """The phases, the temperature and the concentration of the lattice's current state."""
    nodes = _nodes(phases)
    temperature = nodes[..., _slot(phases, "T")] + phases.rates.constants["TEMPERATURE"]
    return Components(solids(phases), temperature, nodes[..., _slot(phases, "c")])


def averages(phases: Model) -> cpt.NDArray:
    """(nf,) means in float64 of the lattice's fields over the voxels: each phase's volume fraction, temperature, concentration."""
    nodes = _nodes(phases)
    nf = nodes.shape[-1]
    # the slowest axis first: a coalesced reduction, 25 times faster than the strided one
    sums = nodes.sum(axis=0, dtype=cp.float64).reshape(-1, nf).sum(axis=0)
    means = sums / math.prod(nodes.shape[:-1])
    means[_slot(phases, "T")] += phases.rates.constants["TEMPERATURE"]
    return means
