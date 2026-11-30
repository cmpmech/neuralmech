"""The grid, the compile-time configuration, and the time loop every equation shares.

`Simulation` holds both and leaves the physics to a subclass in its own module
(`scalar.py`, `elastic.py`, `anisotropic.py`, `maxwell.py`), which names its kernel
sources and supplies the material and factor hooks. The `define_*` factories bind
compiled kernels to one such configuration, and `simulate` loops over the closures they
return.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import ON_GPU, cp, cpt
from ..core.graphs import CHUNK, capture
from ..core.lattice import c_strides, compile_module, grid_block, padded_shape
from .boundary import (
    Pml,
    canonical_boundary,
    define_boundary,
    pml_profiles,
    pml_widths,
    validate_pml,
)
from .decomposition import EVERY, active, decomposable, exchange
from .stencils import STENCILS, cell_coefficients, preamble

PML_THREADS = 256  # threads per block of a pml slab launch
FUSED_TILE = ((16, 32), (4, 8, 32))  # in 2D, 3D: a fused staggered step's tile

# Voigt row order per dimension as (k, l) strain pairs; the shear rows are PAIRS[d][d:]
PAIRS = {
    1: ((0, 0),),
    2: ((0, 0), (1, 1), (0, 1)),
    3: ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)),
}


# ------------------------------------- utilities -------------------------------------
def stable_dt(
    dx: tuple[float, ...],
    wavespeed: float,
    *,
    space_order: int = 2,
    stencil: str = "optimized",
) -> float:
    """CFL-stable timestep for an explicit scheme with grid spacing `dx`, estimated from `wavespeed`; `measured_dt` measures it."""
    # the flux symbol peaks on the grid's Nyquist mode, at the alternating sum
    c = cell_coefficients(space_order // 2, stencil)
    lam = 4.0 * abs(float(c @ (-1.0) ** np.arange(len(c))))
    return 2.0 / (wavespeed * float(np.sqrt(lam * sum(1.0 / d**2 for d in dx))))


def measured_dt(
    sim: Simulation,
    indicator: cpt.NDArray,
    *,
    iterations: int = 60,
    safety: float = 0.95,
) -> float:
    """Largest stable timestep for `sim` under `indicator`, measured not estimated.

    The leapfrog is stable while the spectral radius of `dt**2 minv L` stays under 4,
    and `L` is symmetric with `minv` diagonal, so a power iteration on the step kernel
    itself converges to that radius. Exact for any order, any material and any boundary
    layout, where `stable_dt` only knows the wave speed and the spacing.

    Args:
        sim: the simulation to measure, whose own `dt` sets the scale of the answer.
        indicator: the design field, which is what a high contrast enters through.
        iterations: power iterations, 60 being ample for three digits.
        safety: fraction of the bound to return.

    Returns:
        the timestep to build `sim` with. A wide stencil over a strong contrast can put
        this far below `stable_dt`, which is the signal to drop `space_order` rather
        than to shrink `dt`.
    """
    # the interior operator alone: a pml's memory would make the iteration nonlinear
    sim = replace(sim, pml=None)
    mat = sim.build_materials(indicator)
    step = sim.define_step(compile_kernels(sim), mat)
    shifts = sim.component_offsets
    if shifts is None:
        shifts = np.zeros((sim.ncomp, sim.ndim))
    slices = [
        (c, *(slice(1, n - 1 - (shifts[c][d] > 0)) for d, n in enumerate(sim.Nx)))
        for c in range(sim.ncomp)
    ]
    field = cp.asarray(
        np.random.default_rng(0).standard_normal((sim.ncomp, *sim.Nx_padded)),
        dtype=sim.dtype,
    )
    zero = cp.zeros_like(field)
    out = cp.zeros_like(field)

    def masked(values):
        kept = cp.zeros_like(values)
        for sl in slices:
            kept[sl] = values[sl]
        return kept

    field = masked(field)
    value = 0.0
    for _ in range(iterations):
        field /= cp.linalg.norm(field)
        out[...] = 0.0
        step(zero, field, out)
        applied = masked(2.0 * field - out)
        value = float(cp.sum(field * applied))
        field = applied
    if value <= 0.0:
        raise ValueError(f"the operator came back non-positive: {value}")
    return safety * sim.dt * float(np.sqrt(4.0 / value))


# -------------------------------------- helpers --------------------------------------
def mirror_ghosts(sim: Simulation, field: cpt.NDArray) -> cpt.NDArray:
    """Mirror `field`'s ghost layer onto its second-interior node, for homogeneous Neumann."""
    for d in range(sim.ndim):
        for ghost, mirror in ((0, 2), (sim.Nx[d] - 1, sim.Nx[d] - 3)):
            dst = [slice(None)] * sim.ndim
            dst[d] = ghost
            src = [slice(None)] * sim.ndim
            src[d] = mirror
            field[tuple(dst)] = field[tuple(src)]
    return field


class Blocked(NamedTuple):
    """A step closure advancing several steps a launch, `step(U, V, t, signal, record)`."""

    steps: int  # the steps one call advances, a divisor of CHUNK / 2
    step: Callable


def tile_counts(Nx: tuple[int, ...], tile: tuple[int, int], halo: int) -> list[int]:
    """Tiles per axis whose cores, `tile` less `halo` each side, cover the interior."""
    return [-(-(n - 2) // (t - 2 * halo)) for n, t in zip(Nx, tile)]


class TileHits(NamedTuple):
    """The (tile, point) pairs a blocked step lists, over the two tiled axes."""

    tiles: npt.NDArray[np.int64]  # (2, hits) the tile per axis
    nodes: npt.NDArray[np.int64]  # (2, hits) the point's node per axis
    j: npt.NDArray[np.int64]  # (hits,) the point's column among the points


def covering_hits(
    points: npt.NDArray[np.int64],
    tile: tuple[int, int],
    core: list[int],
    halo: int,
    cores: list[int],
) -> TileHits:
    """Every tile whose nodes, halo included, take one of the (2, num) `points`.

    Args:
        points: (2, num) grid indices on the tiled axes.
        tile: nodes of a tile per axis, halo included.
        core: nodes of a tile's core per axis.
        halo: nodes each side between a tile's edge and its core.
        cores: tiles per axis.
    """
    j = np.arange(points.shape[1])
    # tiles starting at 1 + b C - halo hold rows up to tile - 1 past their start
    low = [(points[d] - 1 + halo - tile[d]) // core[d] + 1 for d in (0, 1)]
    high = [(points[d] - 1 + halo) // core[d] for d in (0, 1)]
    spans = [-(-tile[d] // core[d]) for d in (0, 1)]
    hits = []
    for o0, o1 in itertools.product(range(spans[0]), range(spans[1])):
        b = (low[0] + o0, low[1] + o1)
        ok = (b[0] <= high[0]) & (b[1] <= high[1]) & (b[0] >= 0) & (b[1] >= 0)
        ok &= (b[0] < cores[0]) & (b[1] < cores[1])
        hits.append((np.stack([b[0][ok], b[1][ok]]), points[:, ok], j[ok]))
    return TileHits(*(np.concatenate(h, axis=-1) for h in zip(*hits)))


def owner_hits(
    points: npt.NDArray[np.int64], owners: npt.NDArray[np.int64], core: list[int]
) -> TileHits:
    """The one tile whose core holds each of the (2, num) `owners` nodes, for `points`."""
    tiles = (owners - 1) // np.asarray(core)[:, None]
    return TileHits(tiles, points, np.arange(points.shape[1]))


def column_keys(
    hits: TileHits, tile: tuple[int, int], core: list[int], halo: int, cores: list[int]
) -> npt.NDArray[np.int64]:
    """Each hit's tile, row-major over `cores`, times the tile's nodes plus its node in it."""
    (b0, b1), (a0, a1) = hits.tiles, hits.nodes
    local = (a0 - 1 - b0 * core[0] + halo) * tile[1] + a1 - 1 - b1 * core[1] + halo
    return (b0 * cores[1] + b1) * (tile[0] * tile[1]) + local


def tile_lists(
    hits: TileHits,
    tile: tuple[int, int],
    core: list[int],
    halo: int,
    cores: list[int],
    *,
    layers: npt.NDArray[np.int64] | None = None,
) -> list[cpt.NDArray]:
    """The points each 2D blocked tile holds: CSR row starts, entries `local | j << 16`.

    Args:
        hits: the tiles holding each point.
        tile: nodes of a tile per axis, halo included.
        core: nodes of a tile's core per axis.
        halo: nodes each side between a tile's edge and its core.
        cores: tiles per axis.
        layers: (num,) a component per point, `local` counting the tile's nodes
            once per component before it, or None for one component.
    """
    keys = column_keys(hits, tile, core, halo, cores)
    ids, local = np.divmod(keys, tile[0] * tile[1])
    if layers is not None:
        local = local + layers[hits.j] * (tile[0] * tile[1])
    order = np.argsort(ids, kind="stable")
    entries = (local | hits.j << 16)[order].astype(np.uint32)
    starts = np.searchsorted(ids[order], np.arange(cores[0] * cores[1] + 1))
    return [cp.asarray(starts, dtype=cp.int32), cp.asarray(entries)]


class Recorded(NamedTuple):
    """A step closure advancing several steps a launch into a history, `step(history, t, signal)`."""

    steps: int  # the steps one call advances, a divisor of CHUNK
    step: Callable


class LaunchSlots(NamedTuple):
    """The positions in a blocked kernel's argument list a call fills in."""

    signal: int  # the (N, num_sources) source record
    record: int  # the (N, num_sensors) sensor record, or a dummy
    step: int  # the first step the call advances
    blocks: int | None  # the list a kernel decodes its thread block from, if any


class TiledLaunch(NamedTuple):
    """A blocked kernel's launch before it is wrapped into a step, as `blocked_launches` takes it."""

    steps: int  # the steps one call advances
    launches: list  # (kernel, grid, blocks) each, as `blocked_launches` takes them
    block: tuple[int, ...]  # threads per block
    shared: int  # dynamic shared memory per block in bytes
    args: list  # the kernels' arguments, the fields and `slots` filled per call
    slots: LaunchSlots  # where in `args` a call puts what changes per call


def blocked_launches(
    steps: int,
    launches: list[tuple[cp.RawKernel, tuple[int, ...], cpt.NDArray | None]],
    block: tuple[int, ...],
    shared: int,
    args: list,
    slots: LaunchSlots,
) -> Blocked:
    """The launches of a blocked kernel, `step(U, V, t, signal, record)`.

    Args:
        steps: the steps one call advances.
        launches: (kernel, grid, blocks) each, `blocks` the list the kernel decodes
            its thread block from, or None; every kernel takes u0, u1, v0, v1 first.
        block: threads per block.
        shared: dynamic shared memory per block in bytes.
        args: the kernels' arguments, the fields and `slots` filled per call.
        slots: where in `args` the call puts what changes per call.
    """
    at_signal, at_record, at_t, at_blocks = slots
    dummy = cp.zeros(1, dtype=args[4].dtype)

    def blocked_step(U, V, t, signal, record=None):
        # U[t % 2] holds u^(t - 1) and U[1 - t % 2] u^t, as the plain rotation does
        args[0], args[1] = U[t % 2], U[1 - t % 2]
        args[2], args[3] = V[(t + steps) % 2], V[(t + steps - 1) % 2]
        args[at_signal] = signal
        args[at_record] = dummy if record is None else record
        args[at_t] = np.int32(t)
        for kernel, grid, blocks in launches:
            if blocks is not None:
                args[at_blocks] = blocks
            kernel(grid, block, args, shared_mem=shared)

    return Blocked(steps, blocked_step)


@dataclass
class Source:
    position: cpt.NDArray[cp.int32]  # (ndim, num_sources) grid indices
    signal: cpt.NDArray  # (N, num_sources) time series


class Jacobian(NamedTuple):
    """d(mass, stiff)/d(gamma): a number where a coefficient is affine in the design."""

    mass: float | cpt.NDArray  # constant, or (*Nx_padded) nodal
    stiff: float | cpt.NDArray  # constant, or (*Nx_padded) nodal


class Gradients(NamedTuple):
    """d(cost)/d(mass, stiff), or the densities a `PressureWave` adjoint adds up."""

    mass: cpt.NDArray  # (*Nx_padded) sim.dtype, with respect to the nodal inertia
    stiff: cpt.NDArray  # (*Nx_padded) sim.dtype, with respect to the nodal stiffness

    read_only = ()  # the fields an adjoint reads but does not add into


# W is the cell volume a node owns; docs/fdm/sensitivity.md derives it
def apply_cell_weights(sim: Simulation, field: cpt.NDArray) -> cpt.NDArray:
    """In-place multiply of `field` by the cell weights W."""
    # axes in sequence, so a corner compounds to 1/4 (1/8 in 3D)
    for d in range(sim.ndim):
        for index in (1, sim.Nx[d] - 2):
            face = [slice(None)] * sim.ndim
            face[d] = index
            field[tuple(face)] *= 0.5
    return field


def damped_weights(
    sim: Simulation,
    mat: NamedTuple,
    lin_index: cpt.NDArray[cp.int32],
    weight: cpt.NDArray,
    minv: cpt.NDArray,
) -> cpt.NDArray:
    """Source weights `dt**2 source_factor weight` at `lin_index`, `minv` the inverse inertia there.

    The damped update divides by `1 + beta`, `beta = d dt minv / 2`, so under a damping the
    source shares that divisor.
    """
    if sim.damping is not None:
        node = lin_index % np.int32(sim.comp_stride)
        beta = 0.5 * minv * mat.damping.ravel()[node] * sim.dt
        weight = weight / (1.0 + beta)
    return (sim.dtype(sim.dt**2 * sim.source_factor()) * weight).astype(sim.dtype)


def sensor_cell_weights(sim: Simulation, sensors: cpt.NDArray[cp.int32]) -> cpt.NDArray:
    """Cell weights W at the sensor nodes only, as a (num_sensors,) vector."""
    # the nested loop of apply_cell_weights, so the two agree on a degenerate axis too
    w = cp.ones(sensors.shape[1], dtype=sim.dtype)
    for d in range(sim.ndim):
        for index in (1, sim.Nx[d] - 2):
            w = cp.where(grid_rows(sim, sensors)[d] == index, w * 0.5, w)
    return w


def grid_rows(
    sim: Simulation, position: cpt.NDArray[cp.int32]
) -> cpt.NDArray[cp.int32]:
    """The `ndim` spatial rows of `position`, dropping a leading component row."""
    return position[-sim.ndim :]


def flatten_indices(
    sim: Simulation, position: cpt.NDArray[cp.int32]
) -> cpt.NDArray[cp.int32]:
    """Collapse (node_rows, num) indices `position` into flat indices of the field.

    A vector unknown takes a leading component row, folded in as
    `component * comp_stride`, so the gather and scatter kernels stay scalar.
    """
    if position.shape[0] != sim.node_rows:
        raise ValueError(
            f"position needs {sim.node_rows} rows for ncomp={sim.ncomp} in "
            f"{sim.ndim}D, not {position.shape[0]}"
        )
    lin = cp.zeros(position.shape[1], dtype=cp.int32)
    for d in range(sim.ndim):
        lin += grid_rows(sim, position)[d] * cp.int32(sim.strides[d])
    if sim.ncomp > 1:
        lin += position[0] * cp.int32(sim.comp_stride)
    return lin


# --------------------------------- staggered lattice ---------------------------------
def wall_weights(sim: Simulation, axes: tuple[int, ...]) -> cpt.NDArray:
    """Cell weights of a point family staggered along `axes`: halved on the other walls."""
    w = cp.ones(sim.Nx_padded, dtype=sim.dtype)
    for d in set(range(sim.ndim)) - set(axes):
        for index in (1, sim.Nx[d] - 2):
            wall = [slice(None)] * sim.ndim
            wall[d] = index
            w[tuple(wall)] *= 0.5
    return w


def _point_average(sim: Simulation, field: cpt.NDArray, c: int) -> cpt.NDArray:
    """Arithmetic mean of `field` over the two nodes component `c` sits between."""
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    lo = tuple(slice(0, n - 1) if d == c else slice(0, n) for d, n in enumerate(sim.Nx))
    hi = tuple(slice(1, n) if d == c else slice(0, n) for d, n in enumerate(sim.Nx))
    out[lo] = 0.5 * (field[lo] + field[hi])
    return out


def point_average_adjoint(sim: Simulation, density: cpt.NDArray, c: int) -> cpt.NDArray:
    """Transpose of `_point_average`: half of `density` back onto each node it spans."""
    out = 0.5 * density
    to = [slice(None)] * sim.ndim
    fro = [slice(None)] * sim.ndim
    to[c], fro[c] = slice(1, None), slice(0, -1)
    out[tuple(to)] += 0.5 * density[tuple(fro)]
    return out


def point_harmonic(sim: Simulation, field: cpt.NDArray, c: int) -> cpt.NDArray:
    """Harmonic mean of `field` over the two nodes component `c` sits between.

    The material a component crossing an interface sees in series, so it is second
    order where `_point_average` is first (Farjadpour et al. 2006,
    https://doi.org/10.1364/OL.31.002972).
    """
    mean = _point_average(sim, 1.0 / cp.maximum(field, cp.finfo(sim.dtype).tiny), c)
    return cp.where(mean > 0.0, 1.0 / cp.maximum(mean, cp.finfo(sim.dtype).tiny), 0.0)


def point_harmonic_adjoint(
    sim: Simulation, density: cpt.NDArray, field: cpt.NDArray, c: int
) -> cpt.NDArray:
    """Transpose of `point_harmonic`: d(harmonic mean)/d(node) is `(mean / node)**2 / 2`."""
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    mean = point_harmonic(sim, field, c)
    return point_average_adjoint(sim, density * mean * mean, c) / (safe * safe)


def pair_average(
    sim: Simulation, field: cpt.NDArray, axes: tuple[int, int]
) -> cpt.NDArray:
    """Harmonic mean of `field` over the four nodes a pair point straddles.

    Harmonic for the reason the cell scheme uses it: it keeps the coefficient single
    valued across a material jump.
    """
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    inner = tuple(
        slice(0, n - 1) if d in axes else slice(0, n) for d, n in enumerate(sim.Nx)
    )
    for bits in itertools.product((0, 1), repeat=2):
        shifted = tuple(
            slice(bits[axes.index(d)], n - 1 + bits[axes.index(d)])
            if d in axes
            else slice(0, n)
            for d, n in enumerate(sim.Nx)
        )
        out[inner] += 1.0 / safe[shifted]
    out[inner] = 4.0 / out[inner]
    return out


def pair_average_adjoint(
    sim: Simulation, density: cpt.NDArray, field: cpt.NDArray, axes: tuple[int, int]
) -> cpt.NDArray:
    """Transpose of `pair_average`: d(harmonic mean)/d(node) is `(mean / node)**2 / 4`."""
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    mean = pair_average(sim, field, axes)
    scattered = density * mean * mean * 0.25
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    for bits in itertools.product((0, 1), repeat=2):
        to = [slice(None)] * sim.ndim
        fro = [slice(None)] * sim.ndim
        for d, b in zip(axes, bits):
            to[d], fro[d] = slice(b, None), slice(0, -b if b else None)
        out[tuple(to)] += scattered[tuple(fro)] / safe[tuple(to)] ** 2
    return out


# -------------------------------- discretization setup -------------------------------
def _unsupplied(sim: Simulation, hook: str) -> NotImplementedError:
    """The error a hook raises that the equation of `sim` does not supply."""
    return NotImplementedError(f"{type(sim).__name__} supplies no {hook}")


@dataclass
class Simulation:
    """Grid, timestepping, and compile-time configuration shared by all wave equations."""

    Nx: tuple[int, ...]  # logical grid points per axis (incl. ghost nodes)
    dx: tuple[float, ...]
    N: int  # number of time steps
    dt: float
    threads: tuple[int, ...]  # threads per block, per axis
    precision: str = "float32"  # "float32" or "float64"
    space_order: int = 2  # finite difference order: any even number
    stencil: str = "optimized"  # or "taylor": the full radius fitted for dispersion
    boundary: tuple = None  # ((low, high),) per axis; None is the equation's default
    damping: cpt.NDArray | None = None  # nodal field d, None for a lossless operator
    domain: cpt.NDArray | None = None  # nodal mask of the physical domain, None for all
    dirichlet: cpt.NDArray | None = None  # nodal mask held at zero, its cells left open
    pml: Pml | None = None  # perfectly matched layer behind the faces, None for none
    devices: tuple[int, ...] | None = None  # GPUs axis 0 is split over, None for one

    accepts_domain = False  # whether the step kernel honours -DUSE_DOMAIN
    accepts_pml = False  # whether the step and its adjoint carry the pml memory terms
    pml_shifted = False  # whether a pml needs the CFS shift, cross terms coupling it
    pml_walls = None  # the conditions a lined face may carry, None for any
    fuses_adjoint = False  # whether the gradients ride in the adjoint step kernels
    fuses_superposition = False  # whether the Frechet integrands ride in the step kernel

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """`-DUSE_DAMPING` and `-DUSE_DOMAIN` for the fields that are set."""
        if self.masked and not self.accepts_domain:
            raise ValueError(f"{type(self).__name__} steps every node: unset domain")
        flags = ("-DUSE_DAMPING",) if self.damping is not None else ()
        return flags + (("-DUSE_DOMAIN",) if self.masked else ())

    @property
    def masked(self) -> bool:
        """Whether `domain` or `dirichlet` takes nodes out of the stepped set."""
        return self.domain is not None or self.dirichlet is not None

    def define_folded_step(
        self, kernels: cp.RawModule, mat: NamedTuple, source: Source
    ) -> Callable | None:
        """The step, the excitation and the ghost refill in fewer launches, `step(u0, u1, u2, signal, t)`: None here."""
        return None

    def define_recorded_step(self, mat: NamedTuple, source: Source) -> Recorded | None:
        """The step advancing several steps a launch into a history, `step(history, t, signal)`: None here."""
        return None

    kernel_path = None  # forward source this equation compiles, set by the subclass
    sensitivity_path = None  # and the adjoint one
    default_boundary = None  # what `boundary=None` means for this equation

    @property
    def ncomp(self) -> int:
        """Field components per node: 1 for a scalar unknown, `ndim` for a vector one."""
        return 1

    @property
    def component_offsets(self) -> npt.NDArray[np.float64] | None:
        """(ncomp, ndim) grid offsets of each component in units of `dx`, or None for nodal."""
        return None

    @property
    def reach(self) -> int:
        """Nodes one step reads past a point, which a reconstruction strip must cover."""
        return self.space_order // 2

    @property
    def pml_margin(self) -> int:
        """Undamped layer nodes before the front, where the step reads what a pml corrects."""
        return 0

    def __post_init__(self) -> None:
        """Derive `ndim`, padded shape, strides, dtype, and canonical `boundary`."""
        self.ndim = len(self.Nx)
        if len(self.threads) != self.ndim:
            raise ValueError(f"threads needs one entry per axis: {self.threads}")
        if self.precision not in ("float32", "float64"):
            raise ValueError(f"precision is float32 or float64, not {self.precision}")
        self.Nx_padded = padded_shape(self.Nx)
        self.strides = c_strides(self.Nx_padded)
        self.dtype = cp.float32 if self.precision == "float32" else cp.float64
        self.boundary = canonical_boundary(
            self.boundary, self.ndim, default=self.default_boundary
        )

        # the stencil, then the layout of a field of `ncomp` components
        if self.space_order % 2 != 0 or self.space_order < 2:
            raise ValueError("space_order must be an even integer >= 2")
        if self.stencil not in STENCILS:
            raise ValueError(f"unknown stencil {self.stencil!r}, expected one of {STENCILS}")
        self.comp_stride = int(np.prod(self.Nx_padded))
        self.node_rows = self.ndim + (self.ncomp > 1)
        self.field_shape = (
            self.Nx_padded if self.ncomp == 1 else (self.ncomp, *self.Nx_padded)
        )
        # flatten_indices accumulates in int32, so the whole field has to address in it
        if self.devices is None and self.ncomp * self.comp_stride >= 2**31:
            raise ValueError(
                f"{self.ncomp} x {self.comp_stride} nodes overflow the int32 flat "
                f"index; coarsen the grid"
            )
        if self.pml is not None:
            validate_pml(self)

    def pml_slabs(self) -> list[tuple]:
        """(d, lo, hi, profile, plane) per lined axis, `plane` the nodes of one slab row."""
        total = int(np.prod(self.Nx_padded))
        widths, profiles = pml_widths(self), pml_profiles(self)
        return [
            (d, lo, hi, profile, total // self.Nx_padded[d])
            for d, ((lo, hi), profile) in enumerate(zip(widths, profiles))
            if profile is not None
        ]

    def adjoint_mass_factor(self) -> float:
        """Scale of the inertia gradient density: `1 / dt**2`, the residual's own."""
        return 1.0 / self.dt**2

    def define_step(self, kernels: cp.RawModule, mat: NamedTuple) -> Callable:
        """Closure launching the finite-difference step kernel over (u0, u1, u2)."""
        fd_kernel = kernels.get_function("fd_kernel")
        grid, block = grid_block(self.Nx_padded, self.threads)
        args = [None, None, None, *self.step_kernel_args(mat)]
        if self.masked:
            cells = domain_cells(self)
            tiles = domain_tiles(self, cells)
            grid = (tiles.shape[0],)
            args += [cells, tiles]
        args += factored_geometry(self, self.step_factors())

        def fd_step(u0, u1, u2):
            args[0], args[1], args[2] = u0, u1, u2
            fd_kernel(grid, block, args)
            return u2

        return fd_step

    def define_adjoint_step(
        self, kernels: cp.RawModule, sens_kernels: cp.RawModule, mat: NamedTuple
    ) -> Callable:
        """Closure stepping the adjoint field: `define_step`, wherever that is its own transpose."""
        return self.define_step(kernels, mat)

    def define_blocked_step(
        self, mat: NamedTuple, source: Source, sensors: cpt.NDArray[cp.int32] | None
    ) -> Blocked | None:
        """The step advancing several steps a launch, None for a class without one."""
        return None

    def source_factor(self) -> float:
        """Source scaling on top of `dt**2 / inertia`: 1, the inertia holding the material."""
        return 1.0

    # the hooks an equation supplies, which `simulate` and the adjoints call
    def build_materials(self, indicator: cpt.NDArray) -> NamedTuple:
        """The fields the kernels read for the design `indicator`, the equation's `mat`."""
        raise _unsupplied(self, "build_materials")

    def inverse_inertia(self, indicator: cpt.NDArray) -> cpt.NDArray:
        """Nodal `1 / inertia` for `indicator`, what a sponge scales its damping by."""
        raise _unsupplied(self, "inverse_inertia")

    def parametrization_jacobian(self, indicator: cpt.NDArray) -> Jacobian:
        """d(mass, stiff)/d(gamma) at `indicator`, which a caller chains the gradients through."""
        raise _unsupplied(self, "parametrization_jacobian")

    def step_factors(self) -> list:
        """Per-axis factors the step kernels take, `sim.dtype` each."""
        raise _unsupplied(self, "step_factors")

    def step_kernel_args(self, mat: NamedTuple) -> list:
        """The material arguments `fd_kernel` takes in the base `define_step`."""
        raise _unsupplied(self, "step_kernel_args")

    def excitation_weights(
        self, mat: NamedTuple, lin_index: cpt.NDArray[cp.int32]
    ) -> cpt.NDArray:
        """Weights the excitation multiplies a signal by at the flat indices `lin_index`."""
        raise _unsupplied(self, "excitation_weights")

    def adjoint_weights(self, sensors: cpt.NDArray[cp.int32]) -> cpt.NDArray:
        """Divisor the adjoint signal carries at `sensors`, so the adjoint source is dJ/du."""
        raise _unsupplied(self, "adjoint_weights")

    def gradient_fields(self, mat: NamedTuple) -> NamedTuple:
        """Zeroed accumulators the gradient kernels add into, and the fields they read."""
        raise _unsupplied(self, "gradient_fields")

    def finalize_gradients(self, grads: NamedTuple, kernels: cp.RawModule) -> Gradients:
        """The accumulated `grads` chained onto the nodal (mass, stiff) after the march."""
        raise _unsupplied(self, "finalize_gradients")

    def define_gradient(
        self, kernels: cp.RawModule, mat: NamedTuple, grads: NamedTuple
    ) -> Callable:
        """Closure adding the gradient densities into `grads`, `step(u0, u1, u2, l1)`."""
        raise _unsupplied(self, "define_gradient")

    def define_adjoint_gradient(
        self, kernels: cp.RawModule, mat: NamedTuple, grads: NamedTuple
    ) -> Callable:
        """Closure stepping the adjoint and adding into `grads`, `step(l0, l1, u1)`, where `fuses_adjoint`."""
        raise _unsupplied(self, "define_adjoint_gradient")

    def define_frechet(
        self, kernels: cp.RawModule, accs: NamedTuple, sign: float
    ) -> Callable:
        """Closure adding `sign` times a triplet's Frechet densities, `step(u0, u1, u2)`."""
        raise _unsupplied(self, "define_frechet")

    def define_superposed(
        self, kernels: cp.RawModule, mat: NamedTuple, accs: NamedTuple, sign: float
    ) -> Callable:
        """Closure stepping a triplet and adding `sign` times its densities, where `fuses_superposition`."""
        raise _unsupplied(self, "define_superposed")


@dataclass
class StaggeredWave(Simulation):
    """A vector unknown on the staggered lattice, stepped by a first pass and an update.

    Component `c` sits half a node up axis `c` and the pair `(k, l)` half a node up both
    of its axes. The first pass writes a scratch field the update reads back (the
    stresses of `ElasticWave`, the curl of `MaxwellWave`). A subclass supplies the two
    passes as `_define_pair` and their fused launch as `_fused_launch`.
    """

    @property
    def ncomp(self) -> int:
        """One component per axis."""
        return self.ndim

    @property
    def component_offsets(self) -> npt.NDArray[np.float64]:
        """Component `c` sits half a node up axis `c`: the staggering itself."""
        return 0.5 * np.eye(self.ndim)

    @property
    def npairs(self) -> int:
        """Pair points per node, one per axis pair: 0, 1 and 3 in 1D, 2D and 3D."""
        return len(PAIRS[self.ndim]) - self.ndim

    @property
    def radius(self) -> int:
        """Half the stencil width, so `space_order` is twice it."""
        return self.space_order // 2

    @property
    def reach(self) -> int:
        """The first pass' reach compounds with the update's: `2 radius - 1` nodes."""
        return 2 * self.radius - 1

    @property
    def pml_margin(self) -> int:
        """Undamped layer nodes before the front: a first-pass value the step corrects is read this far."""
        return self.radius - 1

    def define_step(self, kernels: cp.RawModule, mat: NamedTuple) -> Callable:
        """Closure launching the first pass and then the update over (u0, u1, u2)."""
        return self._define_pair(kernels, mat, adjoint=False)

    def define_adjoint_step(
        self, kernels: cp.RawModule, sens_kernels: cp.RawModule, mat: NamedTuple
    ) -> Callable:
        """Closure stepping the adjoint: the step itself, unless a pml breaks its symmetry."""
        return self._define_pair(kernels, mat, adjoint=self.pml is not None)

    def _define_pair(
        self, kernels: cp.RawModule, mat: NamedTuple, adjoint: bool
    ) -> Callable:
        """The first pass and the update, a pml's terms with them; fused past L2 without one."""
        raise _unsupplied(self, "_define_pair")

    def _fused_launch(
        self, mat: NamedTuple, flags: tuple[str, ...]
    ) -> tuple[list, Callable]:
        """The fused step's argument list, compiled with `flags` too, and a launch over it."""
        raise _unsupplied(self, "_fused_launch")

    def _define_fused(self, mat: NamedTuple) -> Callable:
        """The step as one launch, each block's first-pass values in shared memory, ring included."""
        args, launch = self._fused_launch(mat, ())

        def fd_step(u0, u1, u2):
            args[0], args[1], args[2] = u0, u1, u2
            launch()
            return u2

        fd_step.memory = []
        return fd_step

    def adjoint_weights(self, sensors: cpt.NDArray[cp.int32]) -> cpt.NDArray:
        """`1 / V`: dJ/du is nodal, so it undoes the volume the source weights divide by."""
        volume = self.dtype(1.0 / float(np.prod(self.dx)))
        return cp.full(sensors.shape[1], volume, dtype=self.dtype)

    def step_factors(self) -> list:
        """Per-axis update factors `dt**2 / dx`, the first pass carrying the other `1 / dx`."""
        return [self.dtype(self.dt**2 / d) for d in self.dx]


# ----------------------------------- kernel helpers ----------------------------------
COMMON_PATH = Path(__file__).parent / "kernels" / "common.cuh"


def compile_kernels(
    sim: Simulation, *, path: Path | None = None, flags: tuple[str, ...] = ()
) -> cp.RawModule:
    """Compile `path` for `sim` and the extra `-D` `flags`, defaulting to its own source, stencil table injected."""
    path = sim.kernel_path if path is None else path
    # injected as source, so the module cache keys on the order without a -D flag
    code = preamble(sim.space_order, sim.stencil) + COMMON_PATH.read_text() + Path(path).read_text()
    return compile_module(code, sim.ndim, sim.precision, (*sim.compile_flags, *flags))


DEEP = 1 << 30  # the cell code of a node whose stencil never reaches the wall
DIRICHLET = 7  # the radius code of a cell open onto a node held at zero


def _stepped_nodes(sim: Simulation) -> cpt.NDArray[cp.bool_]:
    """The nodes the step updates: `domain` (all by default) less `dirichlet`."""
    stepped = cp.ones(sim.Nx_padded, dtype=cp.bool_)
    if sim.domain is not None:
        stepped &= sim.domain
    if sim.dirichlet is not None:
        stepped &= ~sim.dirichlet
    return stepped


def domain_cells(sim: Simulation) -> cpt.NDArray[cp.int32]:
    """Per stepped node, the radii of its two cells along each axis, packed.

    A cell's stencil may only reach stepped nodes, so its radius is capped by the run
    of them on either side, which is zero for the cell leaving them: that is the
    zero-flux wall, unless the node across is `dirichlet`, which leaves the cell open
    onto a zero at its midpoint (`DIRICHLET`), where the Neumann wall sits too. The code is 0 for a node not stepped,
    `DEEP` where every radius is the full one, and otherwise (rp | rm << 3) << 6 * axis.
    """
    R = sim.space_order // 2
    if R >= DIRICHLET:
        raise ValueError(
            f"space_order {sim.space_order} overflows the 3-bit cell radius"
        )
    interior = tuple(slice(1, n - 1) for n in sim.Nx)
    # ghost nodes count as stepped, so the closure at the box walls is unchanged
    inside = cp.ones(sim.Nx_padded, dtype=cp.bool_)
    inside[interior] = _stepped_nodes(sim)[interior]
    held = cp.zeros(sim.Nx_padded, dtype=cp.bool_)
    if sim.dirichlet is not None:
        held[interior] = sim.dirichlet[interior]

    # `mask` k nodes along axis d, `fill` past the array
    def shifted(mask, d, k, fill):
        window = [slice(R, R + n) for n in sim.Nx_padded]
        window[d] = slice(R + k, R + k + sim.Nx_padded[d])
        return cp.pad(mask, R, constant_values=fill)[tuple(window)]

    code = cp.zeros(sim.Nx_padded, dtype=cp.int32)
    deep = inside.copy()
    for d in range(sim.ndim):
        shape = [1] * sim.ndim
        shape[d] = -1
        a = cp.arange(sim.Nx_padded[d]).reshape(shape)
        wall = cp.minimum(R, cp.minimum(a, sim.Nx[d] - 1 - a))  # CLOSURE

        def run(sign):
            count, on = cp.zeros(sim.Nx_padded, cp.int32), cp.ones_like(inside)
            for k in range(1, R + 1):
                on &= shifted(inside, d, sign * k, True)
                count += on & (k <= wall)
            return count

        up, down = run(1), run(-1)
        rp = cp.minimum(wall, cp.minimum(1 + down, up))
        rm = cp.minimum(wall, cp.minimum(down, 1 + up))
        rp = cp.where((rp == 0) & shifted(held, d, 1, False), DIRICHLET, rp)
        rm = cp.where((rm == 0) & shifted(held, d, -1, False), DIRICHLET, rm)
        code |= (rp | rm << 3) << (6 * d)
        deep &= (rp == wall) & (rm == wall)
    code = cp.where(deep, DEEP, code)
    return cp.where(inside, code, 0).astype(cp.int32)


def domain_tiles(
    sim: Simulation, cells: cpt.NDArray[cp.int32]
) -> cpt.NDArray[cp.int32]:
    """The tiles holding any stepped node, in C order, one packed int each.

    A block index takes 10 bits an axis with the fastest lowest, and bit 30 marks a
    tile holding a node that is not `DEEP`, the only tiles that read `cells`.
    """
    grid = [-(-n // t) for n, t in zip(sim.Nx_padded, sim.threads)]
    if max(grid) > 1024:
        raise ValueError(f"{grid} blocks per axis overflow the 10-bit tile packing")
    interior = tuple(slice(1, n - 1) for n in sim.Nx)
    within = tuple(range(1, 2 * sim.ndim, 2))

    # per tile, with the nodes the kernel never steps filled so they decide nothing
    def reduce(fill, test):
        tiled = cp.full([g * t for g, t in zip(grid, sim.threads)], fill, cp.int32)
        tiled[interior] = cells[interior]
        tiled = tiled.reshape([s for g, t in zip(grid, sim.threads) for s in (g, t)])
        return test(tiled).any(axis=within)

    occupied = reduce(0, lambda t: t != 0)
    wall = reduce(DEEP, lambda t: t != DEEP)
    blocks = cp.argwhere(occupied).astype(cp.int32)
    tiles = wall[tuple(blocks.T)].astype(cp.int32) << 30
    for d in range(sim.ndim):
        tiles |= blocks[:, d] << (10 * (sim.ndim - 1 - d))
    return tiles


def slab_grid(lo: int, hi: int, plane: int, *, reach: int = 0) -> tuple[int]:
    """1D grid over a slab of `lo + hi` rows, each lined side grown `reach` rows inward."""
    rows = (lo + reach if lo else 0) + (hi + reach if hi else 0)
    return (-(-rows * plane // PML_THREADS),)


def factored_geometry(sim: Simulation, factors: list) -> list:
    """The tail `f0, N0, [f1, N1, s0], [f2, N2, s1]` the step kernels end with: `factors` per axis, then `axis_geometry`'s extent and stride."""
    geom = []
    for d in range(sim.ndim):
        geom += [factors[d], sim.Nx[d]] + ([sim.strides[d - 1]] if d else [])
    return geom


# ----------------------------------- time marching -----------------------------------
# a record of this dtype holds bfloat16: the high half of each float32
BFLOAT16 = np.dtype(np.uint16)


def narrow(values: cpt.NDArray, dtype: npt.DTypeLike) -> cpt.NDArray:
    """`values` stored as `dtype`, rounded to the nearest even bfloat16 for `BFLOAT16`."""
    if np.dtype(dtype) != BFLOAT16:
        return values.astype(dtype, copy=False)
    bits = values.astype(cp.float32).view(cp.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(cp.uint16)


def widen(values: cpt.NDArray, dtype: npt.DTypeLike) -> cpt.NDArray:
    """Inverse of `narrow`: a stored record read back as `dtype`."""
    if values.dtype != BFLOAT16:
        return values.astype(dtype, copy=False)
    return (values.astype(cp.uint32) << 16).view(cp.float32).astype(dtype)


@dataclass
class Window:
    """A record `march` stages for a graph: `step` reads or writes it at row t + offset.

    An input loads the `halo` rows past each chunk as well; a store window writes its
    rows `halo ..` back and, if it also loads, loads only the `halo` rows it starts from.
    A record stored narrower than the kernels read it names their `dtype`, and the
    staging converts it both ways (`narrow`, `widen`).
    """

    record: cpt.NDArray
    halo: int = 0
    load: bool = True
    store: bool = False
    dtype: npt.DTypeLike | None = None

    def __post_init__(self) -> None:
        """An output only stores, so `store=True` alone clears `load`."""
        self.load = self.load and (not self.store or self.halo > 0)
        self.dtype = np.dtype(self.record.dtype if self.dtype is None else self.dtype)

    @property
    def converts(self) -> bool:
        """Whether the record is stored in another dtype than the kernels read."""
        return self.dtype != self.record.dtype


def march(
    N: int, step: Callable, *, windows: list[Window] = (), state: list = ()
) -> None:
    """Call `step(t, *records)` for t in range(N), replaying chunks as a captured graph.

    Per-step host work is the launch itself, which on a small grid outweighs the kernel,
    so `CHUNK` steps are captured once and replayed (on the GPU; the CPU steps one by
    one). `step` may launch kernels only, rotate its slots by t modulo a divisor of
    `CHUNK`, and touch each window's record at rows t .. t + halo. A graph addresses
    fixed memory, so the windows are staged through buffers of `CHUNK + halo` rows, and
    only while they fit in L2 (there the staging copy is free); past that the kernels
    outweigh the launch anyway, and only a converting window is still staged.

    Args:
        N: the number of steps.
        step: launches step t, taking the windows' records in order.
        windows: the records `step` reads or writes per step, each a `Window`.
        state: the arrays the march carries between steps besides a stored window's
            halo rows, which a subdomain exchanges every `EVERY` steps.
    """
    size = EVERY if active() else CHUNK
    chunk = min(size, N)
    carried = [w for w in windows if w.store and w.halo]

    def refresh(t):
        exchange([*state, *(w.record[t : t + w.halo] for w in carried)])

    shapes = [(chunk + w.halo, *w.record.shape[1:]) for w in windows]
    nbytes = sum(int(np.prod(s)) * w.dtype.itemsize for s, w in zip(shapes, windows))
    graphed = (
        ON_GPU
        and N >= 2 * size
        and nbytes <= cp.cuda.Device().attributes["L2CacheSize"]
    )
    if not graphed and not any(w.converts for w in windows):
        for t in range(N):
            step(t, *(w.record for w in windows))
            if (t + 1) % chunk == 0 or t == N - 1:
                refresh(t + 1)
        return

    staging = [cp.empty(s, dtype=w.dtype) for s, w in zip(shapes, windows)]
    if graphed:
        graph = capture(lambda: [step(k, *staging) for k in range(size)])
    for start in range(0, N, chunk):
        count = min(chunk, N - start)

        # the chunk's rows staged in, then stepped by the graph or one by one
        for w, buf in zip(windows, staging):
            if w.load:
                rows = w.halo if w.store else count + w.halo
                buf[:rows] = widen(w.record[start : start + rows], w.dtype)
        if graphed and count == size:
            graph.launch()
        else:
            for k in range(count):
                step(k, *staging)

        # the stored rows written back, then the halos exchanged
        for w, buf in zip(windows, staging):
            if w.store:
                rows = slice(start + w.halo, start + w.halo + count)
                w.record[rows] = narrow(buf[w.halo : w.halo + count], w.record.dtype)
        refresh(start + count)


# -------------------------------- simulation functions -------------------------------
def _define_transfer(
    sim: Simulation,
    name: str,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    *extra: cpt.NDArray,
) -> Callable:
    """Closure launching transfer kernel `name` between `u` and row t of a record."""
    if sim.masked:
        inside = _stepped_nodes(sim)[tuple(grid_rows(sim, position))]
        if not bool(inside.all()):
            raise ValueError(f"{name} reaches a node that is never stepped")
    kernel = kernels.get_function(name)
    threads = 256
    num = position.shape[1]
    blocks = ((num + threads - 1) // threads,)
    # the whole (N, num) record plus a row offset, not a row view
    args = [None, None, np.int32(0), flatten_indices(sim, position), np.int32(num)]
    args += extra

    def transfer_step(u, record, t_index):
        args[0], args[1] = u, record
        args[2] = np.int32(t_index * num)
        kernel(blocks, (threads,), args)
        return u

    return transfer_step


def define_excitation(
    sim: Simulation,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    mat: NamedTuple,
) -> Callable:
    """Closure adding row `t_index` of an (N, num_sources) signal into `u` at `position`."""
    weight = sim.excitation_weights(mat, flatten_indices(sim, position))
    return _define_transfer(sim, "excitation_kernel", position, kernels, weight)


def define_driven_step(
    sim: Simulation,
    step: Callable,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    mat: NamedTuple,
) -> Callable:
    """`step`, then the excitation at `position` and the ghost refill, `driven_step(u0, u1, u2, signal, row)`.

    `step` is the forward step and `position` the sources, or the adjoint step and the
    sensors; the closure carries `step.memory`, a pml's state, for a march to exchange.
    """
    bc_step = define_boundary(sim, kernels)
    excitation_step = define_excitation(sim, position, kernels, mat)

    def driven_step(u0, u1, u2, signal, row):
        u = step(u0, u1, u2)
        excitation_step(u, signal, row)
        return bc_step(u)

    driven_step.memory = getattr(step, "memory", [])
    return driven_step


def define_adjoint_excitation(
    sim: Simulation,
    sensors: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    mat: NamedTuple,
    grads: NamedTuple,
) -> Callable:
    """Closure adding row `t_index` of the adjoint signal into `l2`, and its share of the inertia gradient against `u1`."""
    lin_index = flatten_indices(sim, sensors)
    kernel = kernels.get_function("adjoint_excitation_kernel")
    threads = 256
    num = sensors.shape[1]
    blocks = ((num + threads - 1) // threads,)
    args = [None, None, np.int32(0), lin_index, np.int32(num)]
    args += [sim.excitation_weights(mat, lin_index), grads.mass, None]
    args.append(sim.dtype(sim.adjoint_mass_factor()))

    def adjoint_excitation_step(l2, signal, u1, t_index):
        args[0], args[1], args[7] = l2, signal, u1
        args[2] = np.int32(t_index * num)
        kernel(blocks, (threads,), args)
        return l2

    return adjoint_excitation_step


def define_get_signal(
    sim: Simulation, sensors: cpt.NDArray[cp.int32], kernels: cp.RawModule
) -> Callable:
    """Closure writing row `t_index` of the (N, num_sensors) record `um` from `u`."""
    return _define_transfer(sim, "get_signal_kernel", sensors, kernels)


def define_set_signal(
    sim: Simulation, sensors: cpt.NDArray[cp.int32], kernels: cp.RawModule
) -> Callable:
    """Closure writing `u` at `sensors` back from row `t_index`, restoring rather than adding."""
    return _define_transfer(sim, "set_signal_kernel", sensors, kernels)


def define_dft(
    sim: Simulation,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    acc: cpt.NDArray,
) -> Callable:
    """Closure adding `u` at `position`, times row `t_index` of a phase table, into `acc`.

    Args:
        sim: the simulation whose field is transformed.
        position: (node_rows, num) grid indices to transform at.
        kernels: the compiled forward module.
        acc: (rows, num) accumulator the caller zeroes, one row per table column.

    Returns:
        `dft_step(u, table, t_index)`, `table` an (N, rows) record of the phase
        factors, so a running DFT stays inside a captured graph.
    """
    kernel = kernels.get_function("dft_kernel")
    threads = 256
    num = position.shape[1]
    rows = acc.shape[0]
    blocks = ((num + threads - 1) // threads,)
    args = [None, acc, None, np.int32(0), flatten_indices(sim, position)]
    args += [np.int32(num), np.int32(rows)]

    def dft_step(u, table, t_index):
        args[0], args[2] = u, table
        args[3] = np.int32(t_index * rows)
        kernel(blocks, (threads,), args)
        return u

    return dft_step


class ForwardRun(NamedTuple):
    """What `simulate` returns: the last field, the record and snapshots asked for."""

    field: cpt.NDArray  # (*Nx), (ncomp, *Nx) for a vector, the ghost ring included
    traces: cpt.NDArray | None  # (N, num_sensors) at `sensors`, None without them
    snapshots: npt.NDArray | None  # (count, *field) on the host, None unasked


@decomposable
def simulate(
    sim: Simulation,
    source: Source,
    indicator: cpt.NDArray,
    *,
    sensors: cpt.NDArray[cp.int32] | None = None,
    record_every: int | None = None,
) -> ForwardRun:
    """Run `sim` forward under `source` and material `indicator`.

    Args:
        sim: the simulation to step, which fixes the grid and the kernels compiled.
        source: the shot to inject, its signal an (N, num_sources) record.
        indicator: the design field the materials are built from.
        sensors: (ndim, num_sensors) grid indices to record at, or None for no record.
        record_every: snapshot the interior field every this many steps, or None.

    Returns:
        the field at the last step over the logical grid, the record at `sensors`
        and the host snapshots every `record_every` steps, None where not asked for.
    """
    U = cp.zeros((2, *sim.field_shape), dtype=sim.dtype)

    mat = sim.build_materials(indicator)
    kernels = compile_kernels(sim)
    fd_step = sim.define_step(kernels, mat)
    driven_step = define_driven_step(sim, fd_step, source.position, kernels, mat)
    windows = [Window(source.signal)]
    if sensors is not None:
        get_signal = define_get_signal(sim, sensors, kernels)
        um = cp.zeros((sim.N, sensors.shape[1]), dtype=sim.dtype)
        windows.append(Window(um, store=True))
    interior = (Ellipsis, *(slice(0, n) for n in sim.Nx))

    # several steps a launch where there is a blocked step and memory for its pair
    blocked = None
    if record_every is None and not active():
        blocked = sim.define_blocked_step(mat, source, sensors)
    if blocked is not None:
        try:
            spare = cp.zeros_like(U)
        except cp.cuda.memory.OutOfMemoryError:
            blocked = None
    # else the step, the excitation and the refill in fewer launches where it can
    folded = sim.define_folded_step(kernels, mat, source) if blocked is None else None
    driven = driven_step if folded is None else folded

    # U[t % 2] takes u^t over u^(t - 2), so the rotation is a function of t alone
    def step(t, signal, um=None):
        u = driven(U[t % 2], U[1 - t % 2], U[t % 2], signal, t)
        if um is not None:
            get_signal(u, um, t)

    if blocked is not None:
        # whole blocks alternate between U and a second pair, the rest step by step
        S = blocked.steps
        if CHUNK // 2 % S:
            raise ValueError(f"a blocked step of {S} steps must divide CHUNK / 2")
        pairs = (U, spare)

        def blocked_step(t, signal, um=None):
            if t % S == 0:
                launch = t // S % 2
                blocked.step(pairs[launch], pairs[1 - launch], t, signal, um)

        # the launches through the graphs, then the steps left over
        full = sim.N - sim.N % S
        if full:
            march(full, blocked_step, windows=windows)
        U = pairs[full // S % 2]
        for t in range(full, sim.N):
            step(t, *(w.record for w in windows))
    # else every step through the graphs, or one by one for the snapshots
    elif record_every is None:
        march(sim.N, step, windows=windows, state=[U, *driven_step.memory])
    else:
        snapshots = []
        for t in range(sim.N):
            step(t, *(w.record for w in windows))
            if t % record_every == 0:
                snapshots.append(cp.asnumpy(U[t % 2][interior]))

    traces = None if sensors is None else um
    stacked = None if record_every is None else np.stack(snapshots)
    return ForwardRun(U[(sim.N - 1) % 2][interior], traces, stacked)
