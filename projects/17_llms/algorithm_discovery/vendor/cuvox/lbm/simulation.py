"""Lattice Boltzmann on the voxel grid: one fused stream-collide kernel per step.

`LatticeBoltzmann` works in lattice units (spacing and step 1), keeps the populations as
their deviation `f - w` from rest in two (q, *Nx_padded) buffers, and marks every node
fluid, solid or moving wall in one `flags` field that the kernel and the tiles both read.
A nodal Brinkman `resistance` adds the force `-resistance * u`, grading fluid into solid.
With `storage="float16"` the buffers hold the deviation times `HALF_SCALE` in half
precision, the stored form `equilibrium` returns and `moments` reads; with `inplace` one
buffer replaces the two.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import ON_GPU, cp, cpt, gpu_attributes
from ..core.graphs import TemporalBlock, march
from ..core.lattice import Simulation, axis_geometry, grid_block, interior
from .boundary import (
    Outflow,
    Periodic,
    Slip,
    Wall,
    canonical_boundary,
    define_fill,
    refilled_once,
    slips,
)
from .grid import block_kernel, compile_kernels, stepped_tiles
from .velocities import D2Q9, D3Q19, Lattice, preamble

KERNEL_PATH = Path(__file__).parent / "kernels" / "lbm.cu"
FLUID, SOLID, WALL = 0, 1, 2
WALL_U_ARG = 1  # the place of `wall_u` in `physics_args()`, after `flags`
HALF_SCALE = 2**14  # of half-precision deviations, so |f - w| < 4 fits, 4e-9 is normal


# -------------------------------- discretization setup -------------------------------
class Tier(NamedTuple):
    """A tier of the temporal blocking: the tile a thread block steps, its thread rows, the steps a launch."""

    tile: tuple[int, int]  # nodes per tile along axes 0 and 1, the halo included
    rows: int  # thread rows; a thread steps tile[0] / rows nodes along axis 0
    steps: int  # odd steps a launch, the halo's width


# the tiers of the temporal blocking, for ever smaller grids
BLOCKS = (
    Tier((32, 64), 8, 5),
    Tier((24, 32), 24, 3),
    Tier((16, 32), 16, 3),
    Tier((16, 32), 16, 5),
)
OPEN_BLOCK = Tier((40, 64), 8, 5)  # past half the L2, for OPEN_SHARE open tiles or more
OPEN_SHARE = 7 / 8  # walled tiles lose about as much on it as open ones gain


class StepLaunch(NamedTuple):
    """How the step kernels of a `LatticeBoltzmann` launch (`LatticeBoltzmann.launch`)."""

    grid: tuple[
        int, ...
    ]  # blocks, the fastest axis first, or (tiles,) over fluid tiles
    block: tuple[int, ...]  # threads per block, the fastest axis first
    tail: list  # the kernel arguments after the population buffers


@dataclass(kw_only=True)
class LatticeBoltzmann(Simulation):
    """Weakly compressible, isothermal Navier-Stokes through a two-relaxation-time scheme.

    The viscosity sets the symmetric rate, `viscosity = (1 / omega_plus - 1/2) / 3`, and
    the `magic` product fixes the antisymmetric one: 1/4 for stability, 3/16 for a
    bounce-back wall exactly halfway, which makes Poiseuille flow exact. A
    `wall_velocity` moves the bounce-back off every solid node at the node's velocity: a
    body's, or an inlet's profile on a wall face's ghost layer (the plain step alone).
    """

    viscosity: float  # kinematic, lattice units
    lattice: Lattice | None = None  # None is D2Q9 in 2D, D3Q19 in 3D
    magic: float = 0.25
    boundary: tuple = None  # ((low, high),) per axis; None is a stationary wall
    solid: cpt.NDArray | None = None  # nodal mask of bounce-back nodes, None for none
    force: tuple[float, ...] | None = None  # constant body force per unit volume
    resistance: cpt.NDArray | None = None  # nodal Brinkman coefficient, force -alpha u
    wall_velocity: cpt.NDArray | None = (
        None  # (ndim, *Nx_padded) of the moving solid nodes
    )
    storage: str | None = None  # population dtype, None for `precision`, or "float16"
    inplace: bool = False  # one population buffer (the AA pattern) in `simulate`
    transposed = True  # the adjoint kernels transpose the collision, else refuse it

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """`-DUSE_FORCE`, `-DUSE_BRINKMAN`, `-DUSE_TILES` for the fields set, the face masks, `-DWHOLE_SECTORS` past a GPU's L2, `-DREFILLED_ONCE`."""
        flags = ("-DUSE_FORCE",) if self.force is not None else ()
        # a partly written sector costs a DRAM read where the buffers spill out of L2
        if ON_GPU and self._buffer_bytes > cp.cuda.Device().attributes["L2CacheSize"]:
            flags += ("-DWHOLE_SECTORS",)
        flags += ("-DUSE_BRINKMAN",) if self.resistance is not None else ()
        flags += ("-DNODAL_WALLS",) if self.wall_velocity is not None else ()
        flags += ("-DUSE_TILES",) if self.solid is not None else ()
        flags += ("-DSTORE_HALF",) if self.half_storage else ()
        flags += ("-DUSE_MASK",) if self._masked else ()
        flags += ("-DREFILLED_ONCE",) if refilled_once(self) else ()

        # the faces as bit masks by face code
        periodic = sum(
            isinstance(low, Periodic) << d for d, (low, _) in enumerate(self.boundary)
        )
        faces = [
            (2 * d + side, bc)
            for d, pair in enumerate(self.boundary)
            for side, bc in enumerate(pair)
        ]
        outflow = sum(isinstance(bc, Outflow) << face for face, bc in faces)
        moving = sum(
            (isinstance(bc, Wall) and bc.velocity is not None) << face
            for face, bc in faces
        )
        slip = sum(isinstance(bc, Slip) << face for face, bc in faces)
        return (
            flags
            + (f"-DPERIODIC={periodic}", f"-DOUTFLOW={outflow}", f"-DMOVING={moving}")
            + ((f"-DSLIP={slip}",) if slip else ())
        )

    def __post_init__(self) -> None:
        """Derive the lattice, the canonical boundary and the two relaxation rates."""
        super().__post_init__()
        # the lattice, which has to fit the grid
        if self.ndim not in (2, 3):
            raise ValueError(f"lattice Boltzmann runs in 2D or 3D, not {self.ndim}D")
        if self.lattice is None:
            self.lattice = D2Q9 if self.ndim == 2 else D3Q19
        if self.lattice.c.shape[1] != self.ndim:
            raise ValueError(f"{self.lattice.name} does not fit a {self.ndim}D grid")

        # the physics: viscosity, force and the resistance per node
        if self.viscosity <= 0:
            raise ValueError(f"viscosity must be positive: {self.viscosity}")
        if self.force is not None and len(self.force) != self.ndim:
            raise ValueError(f"force needs {self.ndim} components: {self.force}")
        if self.resistance is not None and (
            self.resistance.shape != self.Nx_padded
            or self.resistance.dtype != self.dtype
        ):
            raise ValueError(
                f"resistance must be {self.precision} on {self.Nx_padded}, not "
                f"{self.resistance.dtype} on {self.resistance.shape}"
            )
        if self.wall_velocity is not None and (
            self.wall_velocity.shape != (self.ndim, *self.Nx_padded)
            or self.wall_velocity.dtype != self.dtype
        ):
            raise ValueError(
                f"wall_velocity must be {self.precision} on "
                f"{(self.ndim, *self.Nx_padded)}, not {self.wall_velocity.dtype} on "
                f"{self.wall_velocity.shape}"
            )
        self.q = len(self.lattice.w)

        # storage and layout of the populations
        self.populations = self.q  # stored per node, the flow's and any carried
        if self.storage not in (None, self.precision, "float16"):
            raise ValueError(f"storage is {self.precision} or float16: {self.storage}")
        if self.half_storage and self.precision != "float32":
            raise ValueError(
                f"float16 storage computes in float32, not {self.precision}"
            )
        self.storage_dtype = cp.float16 if self.half_storage else self.dtype
        self.scale = HALF_SCALE if self.half_storage else 1

        # the faces, and what the in-place march takes
        self.boundary = canonical_boundary(self.boundary, self.ndim)
        if self.inplace and self.N % 2:
            raise ValueError(f"in place marches an even number of steps, not {self.N}")
        if self.inplace and slips(self):
            raise ValueError("in place reflects off no slip face")
        if self.inplace and self.wall_velocity is not None:
            raise ValueError("in place moves no solid node")

        # the two relaxation rates
        tau_plus = 3 * self.viscosity + 0.5
        self.omega_plus = 1 / tau_plus
        self.omega_minus = 1 / (self.magic / (tau_plus - 0.5) + 0.5)

    @cached_property
    def flags(self) -> cpt.NDArray[cp.uint8]:
        """Per node `FLUID`, `SOLID`, or `WALL + face` on a moving wall's ghost layer."""
        flags = cp.full(self.Nx_padded, SOLID, dtype=cp.uint8)
        inner = interior(self.Nx)
        flags[inner] = FLUID
        if self.solid is not None:
            flags[inner] = cp.where(self.solid[inner], SOLID, FLUID)
        for d, pair in enumerate(self.boundary):
            for side, bc in enumerate(pair):
                if isinstance(bc, Wall):
                    ghost = [slice(None)] * self.ndim
                    ghost[d] = 0 if side == 0 else self.Nx[d] - 1
                    flags[tuple(ghost)] = (
                        SOLID if bc.velocity is None else WALL + 2 * d + side
                    )
        # a periodic ghost is solid where its image is
        define_fill(self, flags)()
        return flags

    @cached_property
    def stepped(self) -> cpt.NDArray[cp.bool_]:
        """The nodes the kernel updates: interior fluid."""
        stepped = cp.zeros(self.Nx_padded, dtype=cp.bool_)
        inner = interior(self.Nx)
        stepped[inner] = self.flags[inner] == FLUID
        return stepped

    @cached_property
    def wall_u(self) -> cpt.NDArray:
        """(2 * ndim, ndim) velocity per face code 2 * axis + side, zero off moving walls."""
        u = np.zeros((2 * self.ndim, self.ndim))
        for d, pair in enumerate(self.boundary):
            for side, bc in enumerate(pair):
                if isinstance(bc, Wall) and bc.velocity is not None:
                    u[2 * d + side] = bc.velocity
        return cp.asarray(u, dtype=self.dtype)

    @property
    def half_storage(self) -> bool:
        """Whether the populations are stored in half precision, as deviations times `HALF_SCALE`."""
        return self.storage == "float16"

    @property
    def carries_scalar(self) -> bool:
        """Whether a scalar's populations follow the flow's in the buffers (`Boussinesq`)."""
        return self.populations > self.q

    @property
    def _buffer_bytes(self) -> int:
        """The bytes of two population buffers, against the L2 cache."""
        return 2 * self.populations * self.size * np.dtype(self.storage_dtype).itemsize

    @cached_property
    def _tiles(self) -> cpt.NDArray[cp.int32]:
        """The tiles holding a stepped node (`stepped_tiles`), which the kernels launch with a solid."""
        return stepped_tiles(self, self.stepped)

    @property
    def _masked(self) -> bool:
        """Whether the kernels take neighbour masks (`-DUSE_MASK`): in 3D half storage, whose 19 flag gathers a node cost as much as its loads."""
        return self.half_storage and self.ndim == 3

    def _body_force(self, f: cpt.NDArray) -> cpt.NDArray | None:
        """The force per unit volume the collision of `f` added, broadcast over the grid, None for none."""
        if self.force is None:
            return None
        return cp.asarray(self.force, dtype=self.dtype).reshape(-1, *[1] * self.ndim)

    def physics_args(self) -> list:
        """The kernel arguments from `flags` to `alpha`, as every step kernel takes them, `wall_u` at `WALL_U_ARG`."""
        args = [self.flags, self.wall_u]
        args += [self.dtype(self.omega_plus), self.dtype(self.omega_minus)]
        if self.force is not None:
            args += [self.dtype(f) for f in (*self.force, 0.0)[:3]]
        if self.resistance is not None:
            args.append(self.resistance)
        if self.wall_velocity is not None:
            args.append(self.wall_velocity)
        return args

    def geometry_args(self) -> list:
        """The kernel arguments every kernel of `lbm.cu` ends with: the population stride, then `axis_geometry`."""
        return [np.int64(self.size), *axis_geometry(self.Nx, self.strides)]

    def launch(self) -> StepLaunch:
        """Grid, block and the arguments after the buffers, shared with the adjoint kernel."""
        grid, block = grid_block(self.Nx_padded, self.threads)
        args = self.physics_args()
        if self.solid is not None:
            grid = (self._tiles.shape[0],)
            args.append(self._tiles)
        return StepLaunch(grid, block, args + self.geometry_args())

    def _mask_args(self, kernels: cp.RawModule) -> list:
        """The neighbour masks a `-DUSE_MASK` kernel takes last, formed once, else nothing."""
        if not self._masked:
            return []
        grid, block, _ = self.launch()
        tiles = [self._tiles] if self.solid is not None else []
        masks = cp.zeros(self.Nx_padded, dtype=cp.uint32)
        args = [self.flags, masks, *tiles, *self.geometry_args()]
        kernels.get_function("mask_kernel")(grid, block, args)
        return [masks]

    def define_step(self, kernels: cp.RawModule) -> Callable:
        """Closure launching the stream-collide kernel from `src` into `dst`, walls moving at `wall_u`."""
        kernel = block_kernel(self, kernels, "stream_collide_kernel")
        grid, block, tail = self.launch()
        args = [None, None]  # src, dst
        wall = len(args) + WALL_U_ARG
        args += [*tail, *self._mask_args(kernels)]

        def stream_collide_step(src, dst, wall_u=None):
            args[0], args[1] = src, dst
            args[wall] = self.wall_u if wall_u is None else wall_u
            kernel(grid, block, args)
            return dst

        return stream_collide_step


# -------------------------------- simulation functions -------------------------------
def compile_lbm(sim: LatticeBoltzmann) -> cp.RawModule:
    """The lattice Boltzmann kernels compiled for `sim`."""
    return compile_kernels(sim, KERNEL_PATH, preamble(sim.lattice))


class Run(NamedTuple):
    """The buffers of a run and the step that `march` replays (`define_simulation`)."""

    F: cpt.NDArray  # (2, populations, *Nx_padded) buffer pair, step t in F[t % 2]
    step: Callable[[int], None]  # step(t) advances F[t % 2] into F[1 - t % 2]


def define_simulation(sim: LatticeBoltzmann, f: cpt.NDArray) -> Run:
    """The buffer pair `F` started from populations `f`, and the `step(t)` that `march` replays.

    `F[t % 2]` holds step t, so the rotation is a function of t alone. The step leaves
    the periodic ghosts stale, since the kernels pull from their images directly. `f` is
    in the stored form, as `equilibrium` returns it.
    """
    if (f.dtype == cp.float16) != sim.half_storage:
        raise ValueError(f"f must be in the stored {sim.storage_dtype}, not {f.dtype}")
    if f.shape != (sim.populations, *sim.Nx_padded):
        raise ValueError(
            f"f must be {(sim.populations, *sim.Nx_padded)}, not {f.shape}"
        )
    if sim.inplace:
        raise ValueError("define_simulation keeps two buffers, simulate runs in place")
    kernels = compile_lbm(sim)
    stream_collide_step = sim.define_step(kernels)
    F = cp.zeros((2, sim.populations, *sim.Nx_padded), dtype=sim.storage_dtype)
    F[0] = f
    fills = [define_fill(sim, F[k], kernels, periodic=False) for k in (0, 1)]
    # both run once outside the graph, so their copy kernels are compiled before capture
    fills[1]()
    fills[0]()

    def step(t):
        stream_collide_step(F[t % 2], F[1 - t % 2])
        fills[1 - t % 2]()

    return Run(F, step)


def swap(sim: LatticeBoltzmann, f: cpt.NDArray) -> None:
    """Exchange the populations of every opposite pair of `f` in place, a carried scalar's too."""
    # a carried scalar's velocities are the lattice's first
    carried = sim.q + sim.lattice.opp[: sim.populations - sim.q]
    swapped = cp.empty(sim.Nx_padded, dtype=f.dtype)
    for i, o in enumerate([*sim.lattice.opp, *carried]):
        if i < o:
            cp.copyto(swapped, f[i])
            cp.copyto(f[i], f[o])
            cp.copyto(f[o], swapped)


def define_inplace(sim: LatticeBoltzmann, f: cpt.NDArray) -> Callable[[int], None]:
    """The `step(t)` that `march` replays on the one buffer `f`, in place by the AA pattern.

    The odd step pulls from the neighbours' swapped slots and pushes into theirs, the even
    one collides every node into its own swapped slots. `f` is in the stored form; here
    its outflow ghosts are refilled and its opposite pairs swapped. After an even number of
    steps it holds the post-collision populations in the swapped slots again, which `swap`
    undoes; a node's sum over the scalar's populations needs no swap.
    """
    if not sim.inplace:
        raise ValueError("define_inplace steps a simulation built with inplace=True")
    if (f.dtype == cp.float16) != sim.half_storage:
        raise ValueError(f"f must be in the stored {sim.storage_dtype}, not {f.dtype}")
    if f.shape != (sim.populations, *sim.Nx_padded):
        raise ValueError(
            f"f must be {(sim.populations, *sim.Nx_padded)}, not {f.shape}"
        )
    kernels = compile_lbm(sim)
    odd = block_kernel(sim, kernels, "aa_odd_kernel")
    even = block_kernel(sim, kernels, "aa_even_kernel")
    grid, block, tail = sim.launch()
    args = [f, *tail, *sim._mask_args(kernels)]

    def step(t):
        (odd if t % 2 == 0 else even)(grid, block, args)

    define_fill(sim, f, kernels, periodic=False)()
    swap(sim, f)
    return step


def _march_inplace(sim, f):
    """March `f` by `sim.N` steps in place and undo the swapped layout."""
    march(sim.N, define_inplace(sim, f))
    swap(sim, f)
    return f


def _open_tiles(
    sim: LatticeBoltzmann, tile: tuple[int, int], steps: int, cores: list[int]
) -> npt.NDArray[np.bool_]:
    """Which blocked tiles hold fluid nodes alone, halo included, a periodic one by its image.

    Args:
        sim: the 2D simulation whose flags are read.
        tile: nodes of a tile per axis, halo included.
        steps: steps a launch, the halo's width.
        cores: tiles per axis.

    Returns:
        (cores[0], cores[1]) True where every node a tile loads is fluid.
    """
    fluid = cp.asnumpy(sim.flags[: sim.Nx[0], : sim.Nx[1]] == FLUID)
    real = []
    for d, (low, _) in enumerate(sim.boundary):
        n, core = sim.Nx[d], tile[d] - 2 * steps
        v = np.arange(1 - steps, 1 - steps + (cores[d] - 1) * core + tile[d])
        if isinstance(low, Periodic):
            real.append(1 + (v - 1) % (n - 2))
        else:
            real.append(np.where((v >= 1) & (v <= n - 2), v, -1))
    ok = fluid[real[0].clip(0)[:, None], real[1].clip(0)[None, :]]
    ok &= (real[0] >= 0)[:, None] & (real[1] >= 0)[None, :]
    # a tile's count of good nodes off the summed table
    table = np.zeros((ok.shape[0] + 1, ok.shape[1] + 1), dtype=np.int64)
    table[1:, 1:] = ok.cumsum(0).cumsum(1)
    a = (np.arange(cores[0]) * (tile[0] - 2 * steps))[:, None]
    b = (np.arange(cores[1]) * (tile[1] - 2 * steps))[None, :]
    good = table[a + tile[0], b + tile[1]] - table[a, b + tile[1]]
    good += table[a, b] - table[a + tile[0], b]
    return good == tile[0] * tile[1]


def _blocking_pays(sim):
    """Whether the blocked 2D step saves more than its halo costs: on the GPU, float32, and past L2 or below a full GPU."""
    # on the host each thread of a block switches at every barrier, so the plain step wins
    device = gpu_attributes()
    if device is None or sim.ndim != 2 or sim.precision != "float32":
        return False
    # the blocked kernel reflects off no slip face, carries no scalar, moves no solid
    if slips(sim) or sim.carries_scalar or sim.wall_velocity is not None:
        return False
    resident = device["MultiProcessorCount"] * device["MaxThreadsPerMultiProcessor"]
    # blocking saves memory traffic beyond the L2 cache, and launches on a small grid
    return 2 * sim._buffer_bytes > device["L2CacheSize"] or sim.size < resident


def _cores(sim, tile, steps):
    return [-(-(n - 2) // (t - 2 * steps)) for n, t in zip(sim.Nx, tile)]


def filling_tier(sim: LatticeBoltzmann, tiers: tuple[Tier, ...]) -> Tier:
    """The first of `tiers` whose tiles fill three quarters of the multiprocessors, else the last."""
    sms = gpu_attributes()["MultiProcessorCount"]
    filling = [
        tier
        for tier in tiers
        if 4 * math.prod(_cores(sim, tier.tile, tier.steps)) >= 3 * sms
    ]
    return (filling or tiers[-1:])[0]


def tile_grid(
    sim: LatticeBoltzmann, tile: tuple[int, int], steps: int
) -> tuple[int, ...]:
    """The thread blocks of tiles of `tile` nodes over the interior of `sim`, overlapping by a halo of `steps`, the fastest axis first."""
    return tuple(_cores(sim, tile, steps)[::-1])


def compile_blocked(
    sim: LatticeBoltzmann, name: str, flags: tuple[str, ...], shared: int
) -> cp.RawKernel:
    """The blocked kernel `name` of `lbm.cu` compiled for `sim` with the extra `flags`, allowed `shared` bytes of dynamic shared memory a block."""
    kernels = compile_kernels(sim, KERNEL_PATH, preamble(sim.lattice), flags)
    kernel = kernels.get_function(name)
    if ON_GPU:  # a host block's shared memory is a buffer of its own
        kernel.max_dynamic_shared_size_bytes = shared
    return kernel


def _shared_bytes(sim, tile, states):
    # the populations between guard rows, then the flags in a fluid ring
    words = states * sim.q * tile[0] * tile[1] + (states + 1) * (tile[1] + 1)
    return words * sim.dtype().itemsize + (tile[0] + 2) * (tile[1] + 2)


def _block_flags(sim, tile, rows, steps):
    """The blocked kernel's flags for a tier, and the shared memory it takes."""
    flags = (f"-DSTEPS={steps}", f"-DTILE0={tile[0]}", f"-DTILE1={tile[1]}")
    flags += (f"-DROWS={rows}",)
    # two tile states where a thread holds one node (timed there) and they fit, so a
    # step needs one barrier, not two
    optin = gpu_attributes()["MaxSharedMemoryPerBlockOptin"]
    one = rows == tile[0]
    states = 2 if one and _shared_bytes(sim, tile, 2) <= optin else 1
    flags += ("-DDOUBLE_TILE",) if states == 2 else ()
    return flags, _shared_bytes(sim, tile, states)


def define_temporal_block(
    sim: LatticeBoltzmann, F: cpt.NDArray
) -> TemporalBlock | None:
    """The 2D step advancing several steps a launch on the buffer pair `F`, else None.

    Each thread block loads a tile with a halo as wide as the steps, steps it in shared
    memory, refills its outflow ghosts there, and writes back its core: bitwise the plain
    step and refill repeated, at a fraction of the launches and of the memory traffic.
    The tile and the steps are the first of `BLOCKS` whose tiles fill three quarters of
    the multiprocessors. None where the halo's recomputation costs more than it saves: a
    grid that fits the L2 cache and fills the GPU, 3D, and float64 (whose hoisted force
    terms also round differently); with a slip face or a carried scalar; and on the CPU.
    """
    if not _blocking_pays(sim):
        return None
    device = gpu_attributes()
    tile, rows, steps = filling_tier(sim, BLOCKS)

    # a larger tile for a grid whose tiles mostly hold fluid alone, which walls slow
    optin = device["MaxSharedMemoryPerBlockOptin"]
    spills = 2 * sim._buffer_bytes > device["L2CacheSize"]
    big_tile, _, big_steps = OPEN_BLOCK
    if spills and _shared_bytes(sim, big_tile, 1) <= optin:
        big_cores = _cores(sim, big_tile, big_steps)
        if _open_tiles(sim, big_tile, big_steps, big_cores).mean() >= OPEN_SHARE:
            tile, rows, steps = OPEN_BLOCK

    # the tier's blocked kernel, one launch over every tile
    flags, shared = _block_flags(sim, tile, rows, steps)
    kernel = compile_blocked(sim, "blocked_kernel", flags, shared)
    head, tail = [None, None, *sim.physics_args()], sim.geometry_args()
    launches = [(kernel, tile_grid(sim, tile, steps), [*head, *tail])]

    # past half the L2, tiles of fluid alone step without the wall code, each kind
    # off its own list; a launch-bound grid keeps the one launch
    opened = _open_tiles(sim, tile, steps, _cores(sim, tile, steps)) if spills else None
    if spills and opened.any():
        launches = []
        for kind in (False, True):
            b0, b1 = np.nonzero(opened == kind)
            if not len(b0):
                continue

            # the open tiles' kernel compiled without the wall code
            extra = ("-DTILE_LIST", "-DOPEN") if kind else ("-DTILE_LIST",)
            listed = compile_blocked(sim, "blocked_kernel", flags + extra, shared)
            tiles = cp.asarray(b0 << 16 | b1, dtype=cp.int32)
            launches.append((listed, (len(b0),), [*head, tiles, *tail]))
    views = (F[0], F[1])

    def blocked_step(t):
        for launch, blocks, args in launches:
            args[0], args[1] = views[t % 2], views[1 - t % 2]
            launch(blocks, (tile[1], rows), args, shared_mem=shared)

    return TemporalBlock(steps, blocked_step)


def define_recorded_block(
    sim: LatticeBoltzmann, states: cpt.NDArray, walls: cpt.NDArray
) -> TemporalBlock | None:
    """The 2D step advancing `states[k]` several steps a launch into `states[k + 1:]`, else None.

    Each launch writes every state it passes and moves the walls of step `k + t` by row
    `k + t` of `walls`: bitwise the plain step and refill repeated, for a transient that
    keeps its states. The tier is `define_temporal_block`'s for a grid of fluid and
    walls; None where that is None, or with a periodic face, whose ghosts the plain
    refill copies and the tiles do not write.

    Args:
        sim: the simulation, 2D float32.
        states: (K + 1, q, *Nx_padded) populations, one state a step.
        walls: (K, 2 * ndim, ndim) wall velocities, row k moving step k to k + 1.
    """
    periodic = any(isinstance(low, Periodic) for low, _ in sim.boundary)
    if periodic or not _blocking_pays(sim):
        return None
    tile, rows, steps = filling_tier(sim, BLOCKS)
    flags, shared = _block_flags(sim, tile, rows, steps)
    kernel = compile_blocked(sim, "blocked_kernel", (*flags, "-DRECORD"), shared)
    args = [None, None]  # the state of step k, those after it
    wall = len(args) + WALL_U_ARG
    args += [*sim.physics_args(), np.int64(states[0].size), *sim.geometry_args()]
    grid = tile_grid(sim, tile, steps)

    def recorded_step(k):
        args[0], args[1], args[wall] = states[k], states[k + 1], walls[k]
        kernel(grid, (tile[1], rows), args, shared_mem=shared)

    return TemporalBlock(steps, recorded_step)


def equilibrium(
    sim: LatticeBoltzmann,
    rho: npt.ArrayLike = 1.0,
    u: npt.ArrayLike | None = None,
) -> cpt.NDArray:
    """Equilibrium deviation `feq - w` for density `rho` and velocity `u`, in the stored form.

    Args:
        sim: the simulation fixing the lattice and the grid.
        rho: scalar or padded nodal density.
        u: (ndim,) uniform velocity, (ndim, *Nx_padded) field, or None for rest.

    Returns:
        the (q, *Nx_padded) populations in the stored deviation form.
    """
    rho = cp.asarray(rho, dtype=cp.float64)
    u = cp.zeros(sim.ndim) if u is None else cp.asarray(u, dtype=cp.float64)
    u = u.reshape(sim.ndim, *[1] * (sim.ndim - u.ndim + 1), *u.shape[1:])
    uu = 1.5 * (u * u).sum(0)
    feq = cp.empty((sim.q, *sim.Nx_padded), dtype=sim.storage_dtype)
    # one population at a time, so the float64 temporaries stay one field each
    for i, (c, w) in enumerate(zip(sim.lattice.c, sim.lattice.w)):
        cu = 3 * sum(float(c[d]) * u[d] for d in range(sim.ndim))
        feq[i] = sim.scale * float(w) * (rho * (1 + cu + 0.5 * cu**2 - uu) - 1)
    return feq


def define_wall_force(
    sim: LatticeBoltzmann,
) -> Callable[[cpt.NDArray, cpt.NDArray], None]:
    """The closure `wall_force(f, out)`: the force of the fluid on every solid node of the interior.

    Each link of a solid node exchanges momentum with its fluid neighbour x + c_i, from the
    post-collision populations `f` (stored form, own slots) as deviations from rest, so a
    body feels the pressure beyond the reference; a moving node's velocity enters as its
    bounce-back. `out` is (ndim, *interior) in `sim.dtype`, zero off the solid, lattice units.
    """
    kernel = compile_lbm(sim).get_function("wall_force_kernel")
    interior_shape = tuple(n - 2 for n in sim.Nx)
    blocks = ((math.prod(interior_shape) + 255) // 256,)
    walls = [] if sim.wall_velocity is None else [sim.wall_velocity]
    tail = sim.geometry_args()

    def wall_force(f, out):
        if out.shape != (sim.ndim, *interior_shape) or out.dtype != sim.dtype:
            raise ValueError(
                f"out must be {sim.precision} on {(sim.ndim, *interior_shape)}, not "
                f"{out.dtype} on {out.shape}"
            )
        kernel(blocks, (256,), [f, sim.flags, *walls, out, *tail])

    return wall_force


def define_cover(
    sim: LatticeBoltzmann,
) -> Callable[[cpt.NDArray, cpt.NDArray], None]:
    """The closure `cover(f, covered)`: the interior nodes a moving solid covers solid, those it uncovers refilled.

    `covered` is (*interior) in `sim.dtype`, nonzero where the moving solid covers a node. Each
    interior node solid now, outside `sim.solid` and uncovered gets the equilibrium of the mean
    density and velocity of its fluid neighbours in the populations `f` (stored form, own
    slots), rest where none is fluid; then the interior's flags are solid at `sim.solid` and
    at the covered nodes, fluid elsewhere. The tiles stay those of `sim.solid`.
    """
    refused = {
        "in place": sim.inplace,
        "a resistance": sim.resistance is not None,
        "a carried scalar": sim.carries_scalar,
        "a body force": sim.force is not None,
        "3D half storage": sim._masked,
    }
    if any(refused.values()):
        names = [name for name, on in refused.items() if on]
        raise ValueError(f"a moving solid is not refilled with {', '.join(names)}")

    # the two kernels, the solid of sim on the padded grid, the arguments after it
    kernels = compile_lbm(sim)
    refill, mark = (kernels.get_function(f"{k}_kernel") for k in ("refill", "cover"))
    interior_shape = tuple(n - 2 for n in sim.Nx)
    blocks = ((math.prod(interior_shape) + 255) // 256,)
    fixed = cp.zeros(sim.Nx_padded, cp.uint8)
    inner = interior(sim.Nx)
    if sim.solid is not None:
        fixed[inner] = sim.solid[inner]
    tail = sim.geometry_args()

    def cover(f, covered):
        if covered.shape != interior_shape or covered.dtype != sim.dtype:
            raise ValueError(
                f"covered must be {sim.precision} on {interior_shape}, not "
                f"{covered.dtype} on {covered.shape}"
            )
        refill(blocks, (256,), [f, sim.flags, fixed, covered, *tail])
        mark(blocks, (256,), [sim.flags, fixed, covered, *tail])

    return cover


class Moments(NamedTuple):
    """Density and velocity on the interior (`moments`), NaN off the fluid."""

    rho: cpt.NDArray  # (*interior,) density
    u: cpt.NDArray  # (ndim, *interior) velocity


def moments(sim: LatticeBoltzmann, f: cpt.NDArray) -> Moments:
    """Density and velocity of the post-collision populations `f` on the interior.

    Collision added the whole force, of which the velocity carries half, so the stored
    momentum is `(rho - resistance / 2) u + force / 2`, invertible below 2. `f` is in
    the stored form; the sums run one population at a time in `sim.dtype`.
    """
    drho = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    j = cp.zeros((sim.ndim, *sim.Nx_padded), dtype=sim.dtype)
    for i, c in enumerate(sim.lattice.c):
        fi = f[i].astype(sim.dtype)
        drho += fi
        for d in np.flatnonzero(c):
            j[d] += int(c[d]) * fi
    rho = 1 + drho / sim.scale
    j /= sim.scale

    # the velocity carries half the force and half the drag
    force = sim._body_force(f)
    if force is not None:
        j -= 0.5 * force
    D = rho
    if sim.resistance is not None:
        if float(sim.resistance.max()) >= 2:
            raise ValueError(
                f"moments needs resistance below 2: {float(sim.resistance.max())}"
            )
        D = rho - sim.resistance / 2
    inner = interior(sim.Nx)
    fluid = sim.flags[inner] == FLUID
    u = (j / D)[(Ellipsis, *inner)]
    return Moments(cp.where(fluid, rho[inner], cp.nan), cp.where(fluid, u, cp.nan))


def simulate(
    sim: LatticeBoltzmann,
    rho0: npt.ArrayLike = 1.0,
    u0: npt.ArrayLike | None = None,
) -> cpt.NDArray:
    """Run `sim` for `sim.N` steps from the equilibrium of `rho0` and `u0`.

    Args:
        sim: the simulation to step, which fixes the grid and the kernel compiled.
        rho0: scalar or padded nodal initial density.
        u0: (ndim,) uniform or (ndim, *Nx_padded) initial velocity, None for rest.

    Returns:
        the final (q, *Nx_padded) populations.
    """
    if sim.inplace:
        return _march_inplace(sim, equilibrium(sim, rho0, u0))
    F, step = define_simulation(sim, equilibrium(sim, rho0, u0))
    march(sim.N, step, define_temporal_block(sim, F))
    return F[sim.N % 2]


def march_until_steady(
    N: int,
    state: cpt.NDArray,
    step: Callable[[int], None],
    block: TemporalBlock | None = None,
    *,
    every: int,
    tol: float,
) -> int:
    """March `step` (or `block`) in rounds of `every` steps until `state` changes by less than `tol`, and return the steps taken.

    Args:
        N: the most steps marched; ValueError where `state` is not steady by then.
        state: the array the steps advance, compared before and after each round.
        step: `step(t)` as `march` replays it.
        block: the temporally blocked step `march` takes, None for none.
        every: steps a round.
        tol: relative change of `state` over a round that counts as steady.
    """
    previous = cp.empty_like(state)
    for start in range(0, N, every):
        cp.copyto(previous, state)
        march(every, step, block)
        change = float(cp.linalg.norm(state - previous) / cp.linalg.norm(state))
        if change < tol:
            return start + every
    raise ValueError(f"no steady state within {N} steps, change {change:.2e}")


class SteadyState(NamedTuple):
    """The result of `steady`."""

    f: cpt.NDArray  # (q, *Nx_padded) steady populations
    steps: int  # steps taken


def steady(
    sim: LatticeBoltzmann,
    f: cpt.NDArray | None = None,
    *,
    tol: float = 1e-6,
    every: int = 1000,
) -> SteadyState:
    """March `sim` from populations `f` to a steady state, at most `sim.N` steps.

    Args:
        sim: the simulation to step.
        f: (q, *Nx_padded) starting populations, None for rest.
        tol: relative change of the populations over `every` steps that counts as steady.
        every: steps between checks, even so the state sits in the first buffer.
    """
    if every % 2:
        raise ValueError(f"every must be even: {every}")
    if sim.half_storage:
        raise ValueError(f"steady needs {sim.precision} storage, not {sim.storage}")
    F, step = define_simulation(sim, equilibrium(sim) if f is None else f)
    block = define_temporal_block(sim, F)
    steps = march_until_steady(sim.N, F[0], step, block, every=every, tol=tol)
    return SteadyState(F[0], steps)
