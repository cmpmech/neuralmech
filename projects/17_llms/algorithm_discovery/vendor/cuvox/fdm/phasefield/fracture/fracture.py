"""Dynamic brittle fracture: explicit elastodynamics with an AT2 phase-field crack.

The state is one (*Nx, nf) array, node-major: the displacement components, the damage d and
the history H of the crack driving force. Component c sits half a node up its own axis, as
in cuwave's `ElasticWave`, so the normal strains land on the nodes and the shear of an axis
pair half a node up both. The leapfrog needs two time levels: `S[t % 2]` holds step t and
the other buffer step t - 1, which the update overwrites with t + 1. There is no ghost ring:
every face is periodic or zero flux, which the radius-one stencil resolves by selecting the
neighbour at the boundary.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ....core.backend import ON_GPU, cp, cpt
from ....core.crack import Crack, at2
from ....core.graphs import define_march
from ....core.lattice import axis_geometry, c_strides, compile_module
from ...rates import PRELUDE_PATH

KERNEL_PATH = Path(__file__).parent / "kernels" / "fracture.cu"
SWEEP_DEPTH = 3  # most damage sweeps per pass through memory


# -------------------------------- discretization setup -------------------------------
@dataclass
class Fracture:
    """Elastodynamics degraded by a damage field that relaxes towards the AT2 crack.

    Momentum is the leapfrog of `rho u'' = div sigma` on a staggered grid, the stress
    degraded by `g(d) = (1 - k) (1 - d)**2 + k` (with Amor's split only in volumetric
    tension). The damage relaxes towards the AT2 crack driven by the history of the
    undegraded tensile energy, one Jacobi sweep per step plus `sweeps` more, slowed by
    `viscosity` (0 is the rate-independent crack), and never decreases. A free axis keeps
    its two outermost node layers as void, which makes the faces traction free and lets a
    normal `traction` pull on them, ramped up over `rise`; a periodic axis wraps.
    """

    Nx: tuple[int, ...]  # nodes per axis
    N: int  # number of time steps
    threads: tuple[int, ...]  # threads per block, per axis
    precision: str = "float32"  # "float32" or "float64"
    _: KW_ONLY
    dx: float | tuple[float, ...]  # grid spacing, one or per axis
    dt: float
    density: float
    young: float  # Young's modulus E
    poisson: float  # Poisson's ratio, plane strain in 2D
    toughness: float  # critical energy release rate G_c
    length: float  # regularization length l of the crack
    viscosity: float = 0.0  # of the damage, eta; 0 is rate independent
    sweeps: int = 0  # extra Jacobi sweeps of the damage per step
    residual: float = 1e-6  # stiffness k left in broken material
    split: bool = True  # Amor's split: volumetric compression keeps its stiffness
    model: Callable[[float, float], Crack] = at2  # the crack, or at1 (cuvox.core.crack)
    periodic: tuple[bool, ...] | None = None  # per axis, else free; None is all free
    traction: tuple[tuple[float, float], ...] | None = None  # outward normal, per face
    rise: float = 0.0  # time over which the tractions ramp up linearly, 0 is sudden

    @property
    def lame(self) -> float:
        """First Lame parameter `E nu / ((1 + nu) (1 - 2 nu))`."""
        return self.young * self.poisson / ((1 + self.poisson) * (1 - 2 * self.poisson))

    @property
    def shear(self) -> float:
        """Shear modulus `E / (2 (1 + nu))`."""
        return self.young / (2 * (1 + self.poisson))

    @property
    def bulk(self) -> float:
        """Bulk modulus `lambda + 2 mu / 3`, also in plane strain."""
        return self.lame + 2 * self.shear / 3

    @property
    def wavespeed_p(self) -> float:
        """Pressure wave speed."""
        return math.sqrt((self.lame + 2 * self.shear) / self.density)

    @property
    def wavespeed_s(self) -> float:
        """Shear wave speed."""
        return math.sqrt(self.shear / self.density)

    @property
    def rayleigh(self) -> float:
        """Rayleigh wave speed, Viktorov's approximation, the limit of a crack tip."""
        return self.wavespeed_s * (0.862 + 1.14 * self.poisson) / (1 + self.poisson)

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """`-DPERIODIC<d>` for every periodic axis, `-DSPLIT` for Amor's split."""
        flags = tuple(f"-DPERIODIC{d}" for d, p in enumerate(self.periodic) if p)
        return flags + (("-DSPLIT",) if self.split else ())

    def __post_init__(self) -> None:
        """Derive the grid, the spacing per axis, the faces and the field count; check the step."""
        # the grid: two or three axes of two nodes or more, a thread count each
        self.Nx = tuple(self.Nx)
        self.ndim = len(self.Nx)
        if self.ndim not in (2, 3):
            raise ValueError(f"fracture runs in 2D or 3D, not {self.ndim}D")
        if len(self.threads) != self.ndim:
            raise ValueError(f"threads needs one entry per axis: {self.threads}")
        if min(self.Nx) < 2:
            raise ValueError(f"every axis needs two nodes: {self.Nx}")
        if self.precision not in ("float32", "float64"):
            raise ValueError(f"precision is float32 or float64, not {self.precision}")

        # its C-order strides, node count and dtype
        self.strides = c_strides(self.Nx)
        self.size = math.prod(self.Nx)
        self.dtype = cp.float32 if self.precision == "float32" else cp.float64

        # the spacing and the periodic axes, one per axis
        self.dx = (self.dx,) * self.ndim if np.isscalar(self.dx) else tuple(self.dx)
        if len(self.dx) != self.ndim:
            raise ValueError(f"dx needs one entry per axis: {self.dx}")
        self.periodic = (False,) * self.ndim if self.periodic is None else self.periodic
        if len(self.periodic) != self.ndim:
            raise ValueError(f"periodic needs one entry per axis: {self.periodic}")

        # the tractions, a pair per axis and none on a periodic one
        if self.traction is None:
            self.traction = ((0.0, 0.0),) * self.ndim
        if len(self.traction) != self.ndim:
            raise ValueError(
                f"traction needs one (low, high) per axis: {self.traction}"
            )
        for d, (pair, p) in enumerate(zip(self.traction, self.periodic)):
            if p and any(pair):
                raise ValueError(f"periodic axis {d} has no face to pull: {pair}")

        # the material, the state's fields and the crack
        if not 0 <= self.poisson < 0.5:
            raise ValueError(f"poisson must be in [0, 0.5): {self.poisson}")
        self.nf = self.ndim + 2
        if self.size >= 2**31:
            raise ValueError(f"{self.size} nodes overflow the int32 node index")
        if not isinstance(self.crack, Crack):
            raise ValueError(f"model must build a Crack (at1, at2), got {self.model}")
        if self.rise < 0:
            raise ValueError(f"rise must be >= 0: {self.rise}")
        if self.viscosity < 0 or self.sweeps < 0:
            raise ValueError(
                f"viscosity and sweeps must be >= 0: {self.viscosity}, {self.sweeps}"
            )

        # a block marches threads[0] planes with threads[1:] across them, a halo of one
        across = self.threads[1:]
        if min(across) < 3 or math.prod(across) > 1024:
            raise ValueError(
                f"threads across axis 0 need 3 or more each, 1024 at most: {self.threads}"
            )
        # the staggered leapfrog; the damage sweep is stable at any step
        limit = 1 / (self.wavespeed_p * math.sqrt(sum(h**-2 for h in self.dx)))
        if self.dt > limit:
            raise ValueError(
                f"dt {self.dt} exceeds the explicit stability limit {limit:.3g}"
            )

    @property
    def crack(self) -> Crack:
        """The damage equation's coefficients, `model` of the toughness and length."""
        return self.model(self.toughness, self.length)

    @property
    def sweep_depth(self) -> int:
        """Sweeps per pass of `sweep_kernel`: the largest divisor of `sweeps` it allows.

        A pass of k sweeps keeps a halo of k nodes on each side across axis 0.
        """
        most = min(self.sweeps, SWEEP_DEPTH, (min(self.threads[1:]) - 1) // 2)
        return next((k for k in range(most, 0, -1) if self.sweeps % k == 0), 1)

    def preamble(self) -> str:
        """The material and step constants and the per-axis tables, compiled in as source."""
        scalars = {
            "BULK": self.bulk,
            "SHEAR": self.shear,
            "RESIDUAL": self.residual,
            "DT2_RHO": self.dt**2 / self.density,
            "ETA_DT": self.viscosity / self.dt,
            **dict(
                zip(("CRACK_GRADIENT", "CRACK_LINEAR", "CRACK_THRESHOLD"), self.crack)
            ),
            "RISE_STEPS": self.rise / self.dt,
        }
        tables = {
            "inv_h": [1 / h for h in self.dx],
            "inv_h2": [h**-2 for h in self.dx],
            "traction_low": [low for low, _ in self.traction],
            "traction_high": [high for _, high in self.traction],
        }
        lines = [
            f"#define DEPTH {self.sweep_depth}",
            f"#define MARCH {self.threads[0]}",
        ]
        lines += [f"constexpr real_t {k} = {float(v)!r};" for k, v in scalars.items()]
        for name, values in tables.items():
            body = ", ".join(repr(float(v)) for v in values)
            lines.append(
                f"__device__ __forceinline__ real_t {name}(int d) "
                f"{{ const real_t v[] = {{{body}}}; return v[d]; }}"
            )
        return "\n".join(lines) + "\n"


# -------------------------------------- helpers --------------------------------------
def solid(sim: Fracture) -> cpt.NDArray[cp.bool_]:
    """(*Nx) mask of the body: every node but the outer layer of each free axis."""
    mask = cp.ones(sim.Nx, dtype=cp.bool_)
    for d, p in enumerate(sim.periodic):
        if not p:
            face = [slice(None)] * sim.ndim
            face[d] = [0, sim.Nx[d] - 1]
            mask[tuple(face)] = False
    return mask


def at_rest(sim: Fracture) -> cpt.NDArray:
    """Initial state: no displacement, no damage, no history."""
    return cp.zeros((*sim.Nx, sim.nf), dtype=sim.dtype)


def notch(
    sim: Fracture,
    state: cpt.NDArray,
    start: npt.ArrayLike,
    end: npt.ArrayLike,
    *,
    width: float = 1.0,
    strength: float = 1e3,
    through: int | None = None,
) -> None:
    """Seed a crack on the body nodes within `width / 2` nodes of the segment `start`, `end`.

    `start` and `end` are node coordinates, fractional ones allowed; with `through` the
    crack spans that whole axis, so a 3D segment becomes a plane. The history there is set
    to `strength` times `G_c / l`, as Borden et al. do, so the damage grows its own AT2
    profile around the segment rather than starting from a sharp, too costly line.
    """
    axes = [a for a in range(sim.ndim) if a != through]
    start = np.asarray(start, dtype=float)[axes]
    span = np.asarray(end, dtype=float)[axes] - start
    grids = cp.meshgrid(*[cp.arange(sim.Nx[a]) for a in axes], indexing="ij")

    # each node's distance to its nearest point on the segment
    offset = [g - a for g, a in zip(grids, start)]
    along = sum(o * a for o, a in zip(offset, span)) / max(float(span @ span), 1e-30)
    along = cp.clip(along, 0, 1)
    distance2 = sum((o - along * a) ** 2 for o, a in zip(offset, span))
    near = distance2 <= (width / 2) ** 2 + 1e-9
    if through is not None:
        near = cp.expand_dims(near, through)
    broken = near & solid(sim)
    state[..., -1][broken] = strength * sim.toughness / sim.length


def penny(
    sim: Fracture,
    state: cpt.NDArray,
    center: npt.ArrayLike,
    radius: float,
    normal: npt.ArrayLike,
    *,
    width: float = 2.0,
    strength: float = 1e3,
) -> None:
    """Seed a disc-shaped crack of `radius` nodes around `center`, facing `normal` (3D).

    The body nodes within `width / 2` nodes of the disc get the history `strength` times
    `G_c / l`, as in `notch`; the default width of two nodes keeps an inclined disc free of
    gaps between its staircase of nodes.
    """
    if sim.ndim != 3:
        raise ValueError(f"a penny crack needs 3D, not {sim.ndim}D")
    center = np.asarray(center, dtype=float)
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    # only the box around the disc, so a large grid needs no full-size coordinates
    reach = radius + width
    lo = [max(0, math.floor(c - reach)) for c in center]
    hi = [min(n, math.ceil(c + reach) + 1) for c, n in zip(center, sim.Nx)]
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    grids = cp.meshgrid(*[cp.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
    offset = [g - c for g, c in zip(grids, center)]
    across = sum(o * n for o, n in zip(offset, normal))
    inside = sum(o**2 for o in offset) - across**2 <= radius**2
    near = (cp.abs(across) <= width / 2) & inside & solid(sim)[box]
    state[(*box, -1)][near] = strength * sim.toughness / sim.length


class Fields(NamedTuple):
    """The fields of a fracture state, as views into it."""

    displacement: cpt.NDArray  # (ndim, *Nx), component c half a node up axis c
    damage: cpt.NDArray  # (*Nx) the damage d
    history: cpt.NDArray  # (*Nx) the history H of the crack driving force


def fields(sim: Fracture, state: cpt.NDArray) -> Fields:
    """The displacement, the damage and the history of `state`, as views."""
    u = cp.moveaxis(state[..., : sim.ndim], -1, 0)
    return Fields(u, state[..., -2], state[..., -1])


def energies(sim: Fracture, current: cpt.NDArray, previous: cpt.NDArray) -> cpt.NDArray:
    """(4,) float64 energies of step t: kinetic, elastic, fracture, work of the tractions.

    Kinetic from the backward difference to `previous` (step t - 1); elastic and fracture
    as the kernel discretizes them. Without damage growth the first two sum to the work,
    up to the leapfrog's O(dt) staggering of the levels. The fields stay in the state's
    precision and only the sums run in float64, so a large grid fits beside its run.
    """
    u, d, _ = fields(sim, current)
    u_prev = fields(sim, previous)[0]
    volume = math.prod(sim.dx)
    body = solid(sim)

    def up(f, a):
        return cp.roll(f, -1, axis=a)

    def g(d):
        return (1 - sim.residual) * (1 - d) ** 2 + sim.residual

    def total(f):
        return f.sum(dtype=cp.float64)

    kinetic = sum(total((u[c] - u_prev[c]) ** 2) for c in range(sim.ndim))
    kinetic *= 0.5 * sim.density * volume / sim.dt**2

    # the void nodes and the shear points touching them are masked, so a wrap is harmless
    eps = [(u[c] - cp.roll(u[c], 1, axis=c)) / sim.dx[c] for c in range(sim.ndim)]
    tr = sum(eps)
    pos = cp.maximum(tr, 0) if sim.split else tr
    neg = tr - pos
    deviator = sum((e - tr / 3) ** 2 for e in eps)
    if sim.ndim == 2:
        deviator = deviator + (tr / 3) ** 2
    node = g(d) * (0.5 * sim.bulk * pos**2 + sim.shear * deviator)
    elastic = volume * total(body * (node + 0.5 * sim.bulk * neg**2))
    del eps, tr, pos, neg, deviator, node

    # the shear of each axis pair, on the points between four body nodes
    for k in range(sim.ndim - 1):
        for m in range(k + 1, sim.ndim):
            gamma = (up(u[k], m) - u[k]) / sim.dx[m] + (up(u[m], k) - u[m]) / sim.dx[k]
            mean = (d + up(d, k) + up(d, m) + up(up(d, k), m)) / 4
            inside = body & up(body, k) & up(body, m) & up(up(body, k), m)
            elastic += volume * total(inside * g(mean) * 0.5 * sim.shear * gamma**2)

    gradient = sum(
        (body & up(body, a)) * ((up(d, a) - d) / sim.dx[a]) ** 2
        for a in range(sim.ndim)
    )
    crack = sim.crack  # energy linear d^2 / 2 + threshold d + gradient |grad d|^2 / 2
    density = 0.5 * crack.linear * d**2 + crack.threshold * d
    fracture = volume * total(body * (density + 0.5 * crack.gradient * gradient))

    # a traction pulls on the components crossing the faces, at the body's nodes
    work = 0.0
    for c, (low, high) in enumerate(sim.traction):
        across = body.take(1, axis=c)
        edge_low = total(u[c].take(0, axis=c)[across])
        edge_high = total(u[c].take(sim.Nx[c] - 2, axis=c)[across])
        work += volume / sim.dx[c] * (high * edge_high - low * edge_low)
    return cp.stack(
        [cp.asarray(e, dtype=cp.float64) for e in (kinetic, elastic, fracture, work)]
    )


# -------------------------------- simulation functions -------------------------------
class Leapfrog(NamedTuple):
    """The two time levels of a fracture run and the step `march` replays."""

    S: tuple[cpt.NDArray, cpt.NDArray]  # step t in S[t % 2], t - 1 in the other
    step: Callable[[int], None]  # launches step t


def define_simulation(
    sim: Fracture, state: cpt.NDArray, *, inplace: bool = False
) -> Leapfrog:
    """The buffer pair `S` started at rest from `state`, and the `step(t)` that `march` replays.

    `S[t % 2]` holds step t and `S[1 - t % 2]` step t - 1, both `state` at t = 0, so the
    body starts with zero velocity and the traction ramp from zero. With `inplace`,
    `state` itself is `S[0]`.
    """
    if state.shape != (*sim.Nx, sim.nf) or state.dtype != sim.dtype:
        raise ValueError(
            f"state must be {sim.precision} on {(*sim.Nx, sim.nf)}, not "
            f"{state.dtype} on {state.shape}"
        )
    # the constants compiled in as source, so the module cache keys on them without a flag
    code = PRELUDE_PATH.read_text() + sim.preamble() + KERNEL_PATH.read_text()
    module = compile_module(code, sim.ndim, sim.precision, sim.compile_flags)
    step_kernel = module.get_function("step_kernel")
    sweep_kernel = module.get_function("sweep_kernel")
    tick_kernel = module.get_function("tick_kernel")
    current = state if inplace else state.copy()
    S = (current, current.copy())
    geometry = axis_geometry(sim.Nx, sim.strides)
    # steps since the start, which the traction ramp reads on the device
    clock = cp.zeros(1, dtype=cp.int32)

    # a block marches threads[0] planes along axis 0, one thread per node across them
    block = sim.threads[:0:-1]
    limit = math.inf  # a host block's shared memory is a buffer of its own
    if ON_GPU:
        limit = cp.cuda.Device().attributes["MaxSharedMemoryPerBlockOptin"]
    launches = []
    # the step's halo and three planes of stress points, the sweeps' halo and levels
    for halo, rows in (
        (1, 3 * (sim.ndim + sim.ndim * (sim.ndim - 1) + 1)),
        (sim.sweep_depth, 4 * (sim.sweep_depth + 1)),
    ):
        inner = (-(-n // (b - 2 * halo)) for n, b in zip(sim.Nx[:0:-1], block))
        shared = rows * math.prod(block) * state.itemsize
        if shared > limit:
            raise ValueError(
                f"threads {sim.threads} need {shared} B of shared memory, over {limit}"
            )
        launches.append(((*inner, -(-sim.Nx[0] // sim.threads[0])), shared))
    (grid, ring), (sweep_grid, shared) = launches
    # the cap belongs to the compiled kernel, which sims of other threads may share
    if ON_GPU:
        step_kernel.max_dynamic_shared_size_bytes = limit
        sweep_kernel.max_dynamic_shared_size_bytes = limit

    # sweep passes alternate state and spare row, the update starting where they end
    passes = sim.sweeps // sim.sweep_depth
    spare = cp.empty(sim.Nx, dtype=sim.dtype) if passes else None
    step_args, sweep_args = [], []
    for parity in (0, 1):
        new = S[1 - parity]
        # a field's slot: the flat state from its first entry, read at stride nf
        flat = new.reshape(-1)
        slots = [(flat[sim.nf - 2 :], np.int32(sim.nf)), (spare, np.int32(1))]
        slots = slots[::-1] if passes % 2 else slots
        step_args.append([S[parity], new, clock, *slots[0], *geometry])
        sweep_args.append(
            [
                [*slots[k % 2], flat[sim.nf - 1 :], *slots[1 - k % 2], *geometry]
                for k in range(passes)
            ]
        )

    def step(t):
        step_kernel(grid, block, step_args[t % 2], shared_mem=ring)
        for args in sweep_args[t % 2]:
            sweep_kernel(sweep_grid, block, args, shared_mem=shared)
        if sim.rise > 0:
            tick_kernel((1,), (1,), (clock,))

    return Leapfrog(S, step)


def evolve(
    sim: Fracture, state: cpt.NDArray, stops: Iterable[int], *, inplace: bool = False
) -> Iterator[tuple[int, cpt.NDArray, cpt.NDArray]]:
    """Step `state` up to each of the increasing `stops`, yielding `(t, current, previous)`.

    `current` and `previous` are the live buffers of steps t and t - 1: edits to `current`
    carry into the run, and a record needs a copy. `state` itself is left untouched unless
    `inplace`.
    """
    S, step = define_simulation(sim, state, inplace=inplace)
    del state
    advance = define_march(step)
    t = 0
    for stop in stops:
        if not t <= stop <= sim.N:
            raise ValueError(f"stop {stop} is outside [{t}, {sim.N}]")
        advance(t, stop - t)
        t = stop
        yield t, S[t % 2], S[1 - t % 2]


def simulate(sim: Fracture, state: cpt.NDArray) -> cpt.NDArray:
    """The state after `sim.N` steps from `state` at rest."""
    return next(evolve(sim, state, (sim.N,)))[1]
