"""Discrete adjoint of the lattice Boltzmann step, for gradients in the resistance.

At a steady state `f = Phi(f)` of the step `Phi` (pull, collide, refill) an objective
`J(f)` has the gradient `Phi_alpha^T lam`, where `lam = Phi_f^T lam + dJ/df` is iterated
like the forward. Through a transient the same transposed step runs backward in time,
`lam^n = Phi_f^T lam^(n+1) + dJ/df^n`, over stretches recomputed from checkpoints.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from ..core.backend import ON_GPU, cp, cpt, gpu_attributes
from ..core.graphs import TemporalBlock, capture
from .boundary import (
    Periodic,
    define_fill,
    define_fill_adjoint,
    refilled_once,
    slips,
)
from .boussinesq import Boussinesq
from .grid import block_kernel
from .simulation import (
    WALL_U_ARG,
    LatticeBoltzmann,
    Tier,
    compile_blocked,
    compile_lbm,
    define_recorded_block,
    equilibrium,
    filling_tier,
    march_until_steady,
    tile_grid,
)

# the tiers of the blocked adjoint, a node a thread, for ever smaller grids
ADJOINT_BLOCKS = (Tier((24, 32), 24, 3), Tier((16, 32), 16, 3), Tier((16, 32), 16, 5))


# -------------------------------- discretization setup -------------------------------
def _untransposed(sim: LatticeBoltzmann) -> dict[str, bool]:
    """What no adjoint kernel transposes, by name, and whether `sim` has it: the collision of a class not `transposed`, a slip face, a moving solid."""
    return {
        f"collision of a {type(sim).__name__}": not sim.transposed,
        "slip face": slips(sim),
        "moving solid (wall_velocity)": sim.wall_velocity is not None,
    }


def _refuse(untransposed: dict[str, bool]) -> None:
    """ValueError naming each of `untransposed` that holds, which the adjoint transposes no step of."""
    names = [name for name, on in untransposed.items() if on]
    if names:
        raise ValueError(f"the adjoint transposes no {', no '.join(names)}")


def define_adjoint_step(
    sim: LatticeBoltzmann,
    kernels: cp.RawModule,
    dJdf: cpt.NDArray,
    dalpha: cpt.NDArray | None = None,
    *,
    start: cpt.NDArray | None = None,
) -> Callable:
    """Closure writing `dJdf` plus the step about `f` transposed, applied to adjoint `src`, into `dst`.

    The resistance gradient `Phi_alpha^T src` is added onto `start` into `dalpha`, None
    `start` for a running sum. Where `refilled_once(sim)` the kernel transposes the
    refills on `src` too, about the step's result `f_next`; elsewhere `src` takes
    `define_fill_adjoint` first and `dst` holds `dJdf`. ValueError for what no adjoint
    kernel transposes and a carried scalar (`define_buoyant_adjoint_step`).
    """
    _refuse(_untransposed(sim) | {"carried scalar": sim.carries_scalar})
    kernel = block_kernel(sim, kernels, "stream_collide_adjoint_kernel")
    grid, block, tail = sim.launch()
    args = [None, None, None, None, dJdf]
    if sim.resistance is not None:
        args += [dalpha if start is None else start, dalpha]
    wall = len(args) + WALL_U_ARG
    args += tail

    def stream_collide_adjoint_step(f, src, dst, wall_u=None, f_next=None):
        args[0], args[2], args[3] = f, src, dst
        args[1] = f if f_next is None else f_next
        args[wall] = sim.wall_u if wall_u is None else wall_u
        kernel(grid, block, args)
        return dst

    return stream_collide_adjoint_step


def define_buoyant_adjoint_step(
    sim: Boussinesq, kernels: cp.RawModule, dalpha: cpt.NDArray | None = None
) -> Callable[[cpt.NDArray, cpt.NDArray, cpt.NDArray], None]:
    """Closure writing the step of a flow and its scalar about `f` transposed, applied to adjoint `src`, into `dst`.

    `f`, `src` and `dst` are (populations, *Nx_padded) in `sim.dtype`, the flow's q then
    the scalar's 5; the buoyancy and the velocity carrying the scalar couple both
    cotangents. Each slot of a fluid node is written, the others are left; the step's
    resistance gradient is written into `dalpha` at the stepped nodes, which `sim` with a
    `resistance` needs. ValueError for a `sim` carrying no scalar, and for what no adjoint
    kernel transposes: a slip face, a moving solid, the cumulant collision
    (`CumulantBoussinesq`).
    """
    if not sim.carries_scalar:
        raise ValueError(f"the buoyant adjoint steps a Boussinesq, not {sim}")
    _refuse(_untransposed(sim))
    if (sim.resistance is None) != (dalpha is None):
        raise ValueError("dalpha is the resistance's gradient: given where sim has one")
    kernel = block_kernel(sim, kernels, "buoyant_adjoint_kernel")
    grid, block, tail = sim.launch()
    args = [None, None, None, *([] if dalpha is None else [dalpha]), *tail]

    def buoyant_adjoint_step(f, src, dst):
        args[0], args[1], args[2] = f, src, dst
        kernel(grid, block, args)

    return buoyant_adjoint_step


def define_wall_force_adjoint(
    sim: LatticeBoltzmann,
) -> Callable[[cpt.NDArray, cpt.NDArray], None]:
    """The closure `wall_force_adjoint(force_bar, lam)`: `define_wall_force` transposed, added into `lam`.

    `force_bar` is (ndim, *interior) in `sim.dtype`, the adjoint of the force on the solid
    nodes; each fluid population a node's force reads gains its share in the adjoint
    populations `lam`, (q, *Nx_padded) in `sim.dtype`.
    """
    kernel = compile_lbm(sim).get_function("wall_force_adjoint_kernel")
    interior_shape = tuple(n - 2 for n in sim.Nx)
    blocks = ((math.prod(interior_shape) + 255) // 256,)
    tail = sim.geometry_args()
    shapes = ((sim.ndim, *interior_shape), (sim.q, *sim.Nx_padded))

    def wall_force_adjoint(force_bar, lam):
        if (force_bar.shape, lam.shape) != shapes or {force_bar.dtype, lam.dtype} != {
            cp.dtype(sim.dtype)
        }:
            raise ValueError(
                f"force_bar and lam must be {sim.precision} on {shapes}, not "
                f"{force_bar.dtype} on {force_bar.shape} and {lam.dtype} on {lam.shape}"
            )
        kernel(blocks, (256,), [force_bar, sim.flags, lam, *tail])

    return wall_force_adjoint


def _adjoint_kernel(sim, extra=()):
    """The blocked adjoint kernel for `sim`, its tile, steps, grid and shared memory, else None."""
    _refuse(_untransposed(sim))
    periodic = any(isinstance(low, Periodic) for low, _ in sim.boundary)
    # on the host each thread of a block switches at every barrier, so the plain step wins
    if gpu_attributes() is None:
        return None
    if sim.ndim != 2 or sim.precision != "float32" or periodic or sim.carries_scalar:
        return None
    # the cumulant's transpose rounds as the compiler contracts it, unpinned
    if "-DCUMULANT" in sim.compile_flags:
        return None
    if not refilled_once(sim):
        return None
    tile, rows, steps = filling_tier(sim, ADJOINT_BLOCKS)

    # the populations' adjoint and the ghosts' between them, then the node kinds
    shared = 2 * sim.q * math.prod(tile) * 4 + (tile[0] + 2) * (tile[1] + 2)
    flags = ("-DADJOINT_BLOCK", f"-DSTEPS={steps}", f"-DROWS={rows}")
    flags += (f"-DTILE0={tile[0]}", f"-DTILE1={tile[1]}", *extra)
    kernel = compile_blocked(sim, "blocked_adjoint_kernel", flags, shared)
    grid, block = tile_grid(sim, tile, steps), (tile[1], rows)
    return lambda args: kernel(grid, block, args, shared_mem=shared), steps


def define_adjoint_block(
    sim: LatticeBoltzmann,
    f: cpt.NDArray,
    L: cpt.NDArray,
    dJdf: cpt.NDArray,
    dalpha: cpt.NDArray,
    start: cpt.NDArray,
) -> TemporalBlock | None:
    """The steady adjoint about `f` advancing several steps a launch on the pair `L`, else None.

    Each thread block loads a tile with a halo as wide as the steps, linearises its
    nodes' collision once, and steps the adjoint in shared memory, each outflow refill
    transposed at its image: bitwise the one-launch step repeated, the gradient of the
    last step added onto `start` into `dalpha`. The tile and the steps are the first of
    `ADJOINT_BLOCKS` whose tiles fill three quarters of the multiprocessors. None on the
    CPU, in 3D, in float64, with a periodic face, with refilled faces on two axes, with a
    carried scalar, or for the cumulant collision; ValueError for what no adjoint kernel
    transposes.
    """
    blocked = _adjoint_kernel(sim)
    if blocked is None:
        return None
    launch, steps = blocked
    args = [f, None, None, dJdf, start, dalpha]
    args += [*sim.physics_args(), *sim.geometry_args()]

    def adjoint_block_step(t):
        args[1], args[2] = L[t % 2], L[1 - t % 2]
        launch(args)

    return TemporalBlock(steps, adjoint_block_step)


def define_transient_adjoint_block(
    sim: LatticeBoltzmann,
    states: cpt.NDArray,
    walls: cpt.NDArray,
    L: cpt.NDArray,
    dJdf: cpt.NDArray,
    dalpha: cpt.NDArray,
) -> TemporalBlock | None:
    """The transient adjoint stepping back several steps a launch on the pair `L`, else None.

    `step(k)` takes the adjoint of step k + 1 back to that of step k + 1 - `steps`, each
    step linearised about its state in `states` and moved by its row of `walls`, the
    gradient summed into `dalpha`: bitwise the one-launch step repeated. None where
    `define_adjoint_block` is.

    Args:
        sim: the simulation, 2D float32.
        states: (K + 1, q, *Nx_padded) the states of a segment, f^k in row k.
        walls: (K, 2 * ndim, ndim) wall velocities, row k moving step k to k + 1.
        L: (2, q, *Nx_padded) the adjoint pair, lambda^k in row k % 2.
        dJdf: (q, *Nx_padded) weights of the populations in the objective.
        dalpha: (*Nx_padded,) the gradient, summed into.
    """
    blocked = _adjoint_kernel(sim, ("-DTRANSIENT",))
    if blocked is None:
        return None
    launch, steps = blocked
    args = [None, None, None, dJdf, dalpha, dalpha]  # the state, the adjoint pair
    wall = len(args) + WALL_U_ARG
    args += [*sim.physics_args(), np.int64(states[0].size), *sim.geometry_args()]

    def transient_adjoint_block_step(k):
        args[0], args[wall] = states[k], walls[k]
        args[1], args[2] = L[(k + 1) % 2], L[(k + 1 - steps) % 2]
        launch(args)

    return TemporalBlock(steps, transient_adjoint_block_step)


# -------------------------------------- helpers --------------------------------------
def _check_adjoint(sim: LatticeBoltzmann) -> None:
    """ValueError for a `sim` the steady and the transient adjoint do not take: without a resistance, with what their step does not transpose, in half storage."""
    if sim.resistance is None:
        raise ValueError("the adjoint differentiates the resistance, which is not set")
    _refuse(_untransposed(sim) | {"carried scalar": sim.carries_scalar})
    if sim.half_storage:
        raise ValueError(
            f"the adjoint needs {sim.precision} storage, not {sim.storage}"
        )


def _replayed(run):
    """`run` itself on the first call, so its kernels compile, then a captured graph of it (on the GPU; the CPU calls `run`)."""
    if not ON_GPU:
        return run
    graph = None

    def replay():
        nonlocal graph
        if graph is None:
            run()
            graph = capture(run)
        else:
            graph.launch()

    return replay


# -------------------------------- simulation functions -------------------------------
class AdjointState(NamedTuple):
    """The result of `steady_adjoint`."""

    lam: cpt.NDArray  # (q, *Nx_padded) adjoint populations
    dalpha: cpt.NDArray  # (*Nx_padded,) gradient dJ / dresistance, zero off the fluid
    steps: int  # steps taken


class TransientGradient(NamedTuple):
    """The result of `transient_adjoint`."""

    contributions: cpt.NDArray  # (N,) dJdf . f^n for n = 1 .. N
    dalpha: cpt.NDArray  # (*Nx_padded,) gradient of their sum in the resistance


def steady_adjoint(
    sim: LatticeBoltzmann,
    f: cpt.NDArray,
    dJdf: cpt.NDArray,
    *,
    lam: cpt.NDArray | None = None,
    tol: float = 1e-6,
    every: int = 1000,
) -> AdjointState:
    """Solve the adjoint about the steady state `f` for the objective gradient `dJdf`.

    Args:
        sim: the simulation `f` is steady for, with a `resistance`.
        f: (q, *Nx_padded) steady populations, as `steady` returns them.
        dJdf: (q, *Nx_padded) derivative of the objective in the populations.
        lam: (q, *Nx_padded) starting adjoint, None for `dJdf`.
        tol: relative change of the adjoint over `every` steps that counts as converged.
        every: steps between checks, even.
    """
    _check_adjoint(sim)
    if every % 2:
        raise ValueError(f"every must be even: {every}")

    # the transposed step on an adjoint buffer pair, and the refills it leaves out
    kernels = compile_lbm(sim)
    dJdf = cp.asarray(dJdf, dtype=sim.dtype)
    dalpha = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    zero = cp.zeros_like(dalpha)
    # every step adds its gradient onto zero, so the last one's is returned
    stream_collide_adjoint_step = define_adjoint_step(
        sim, kernels, dJdf, dalpha, start=zero
    )
    L = cp.zeros((2, sim.q, *sim.Nx_padded), dtype=sim.dtype)
    L[0] = dJdf if lam is None else lam
    in_kernel = refilled_once(sim)
    if not in_kernel:
        fills = [define_fill_adjoint(sim, L[s], kernels, f) for s in (0, 1)]
        # run once on the zero buffer, so the elementwise kernels compile before capture
        fills[1]()

    def step(t):
        s = t % 2
        if not in_kernel:
            fills[s]()
            cp.copyto(L[1 - s], dJdf)
        stream_collide_adjoint_step(f, L[s], L[1 - s])

    block = define_adjoint_block(sim, f, L, dJdf, dalpha, zero)
    steps = march_until_steady(sim.N, L[0], step, block, every=every, tol=tol)
    return AdjointState(L[0], dalpha, steps)


def transient_adjoint(
    sim: LatticeBoltzmann,
    dJdf: cpt.NDArray,
    *,
    wall_u: cpt.NDArray | None = None,
    f: cpt.NDArray | None = None,
    segment: int = 100,
) -> TransientGradient:
    """Run `sim.N` steps, weigh every state by `dJdf`, and differentiate the sum backward in time.

    Memory holds a checkpoint every `segment` steps and one segment of states, which the
    backward sweep recomputes from its checkpoint, so the forward runs twice. Each
    segment, forward and adjoint, is replayed as a captured graph on the GPU.

    Args:
        sim: the simulation, with a `resistance`.
        dJdf: (q, *Nx_padded) weights of the populations `f^n` in the objective.
        wall_u: (N, 2 * ndim, ndim) wall velocities, row n moving the walls of step n
            to n + 1, or None for `sim.wall_u` throughout.
        f: (q, *Nx_padded) initial populations `f^0`, None for rest.
        segment: steps per checkpoint, an even divisor of `sim.N`.

    Returns:
        the (N,) contributions `dJdf . f^n` for n = 1 .. N, and the gradient of their
        sum in the resistance (*Nx_padded,), zero off the fluid.
    """
    N, K = sim.N, segment
    _check_adjoint(sim)
    if K % 2 or N % K:
        raise ValueError(f"segment must be an even divisor of {N}: {K}")

    # the kernels, the walls of a segment, its states, the checkpoints and the adjoint pair
    kernels = compile_lbm(sim)
    shape = (sim.q, *sim.Nx_padded)
    dJdf = cp.asarray(dJdf, dtype=sim.dtype)
    if wall_u is None:
        wall_u = cp.broadcast_to(sim.wall_u, (N, *sim.wall_u.shape))
    walls = cp.empty((K, *sim.wall_u.shape), dtype=sim.dtype)
    # states[k] is f^(sK + k) within segment s, lam^n sits in L[n % 2]
    states = cp.zeros((K + 1, *shape), dtype=sim.dtype)
    checkpoints = cp.empty((N // K, *shape), dtype=sim.dtype)
    L = cp.zeros((2, *shape), dtype=sim.dtype)
    dalpha = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    stream_collide_step = sim.define_step(kernels)
    stream_collide_adjoint_step = define_adjoint_step(sim, kernels, dJdf, dalpha)
    in_kernel = refilled_once(sim)
    fills = [define_fill(sim, states[k], kernels) for k in range(K + 1)]
    # whole blocks of steps a launch, writing every state, the rest one by one
    recorded = define_recorded_block(sim, states, walls)
    blocked = K - K % recorded.steps if recorded is not None else 0
    fills_adjoint = [
        define_fill_adjoint(sim, L[k % 2], kernels, states[k]) for k in range(K + 1)
    ]

    def forward():
        for k in range(0, blocked, recorded.steps if blocked else 1):
            recorded.step(k)
        for k in range(blocked, K):
            stream_collide_step(states[k], states[k + 1], walls[k])
            fills[k + 1]()

    # whole blocks of steps a launch from the top, the rest one by one
    back = define_transient_adjoint_block(sim, states, walls, L, dJdf, dalpha)
    top = K - 1 - (K // back.steps * back.steps if back is not None else 0)

    def backward():
        for k in range(K - 1, top, -back.steps if back is not None else -1):
            back.step(k)
        for k in range(top, -1, -1):
            if not in_kernel:
                fills_adjoint[k + 1]()
                cp.copyto(L[k % 2], dJdf)
            stream_collide_adjoint_step(
                states[k], L[(k + 1) % 2], L[k % 2], walls[k], states[k + 1]
            )

    forward, backward = _replayed(forward), _replayed(backward)

    # the forward sweep: a checkpoint per segment, the objective of every step
    states[0] = equilibrium(sim) if f is None else f
    z = cp.empty(N, dtype=sim.dtype)
    for s in range(N // K):
        cp.copyto(checkpoints[s], states[0])
        cp.copyto(walls, wall_u[s * K : (s + 1) * K])
        forward()
        z[s * K : (s + 1) * K] = states[1:].reshape(K, -1) @ dJdf.ravel()
        if s < N // K - 1:
            cp.copyto(states[0], states[K])
    if not bool(cp.isfinite(z).all()):
        raise ValueError(
            f"the forward diverged at step {int(cp.argmin(cp.isfinite(z)))}"
        )

    # the backward sweep, each segment recomputed from its checkpoint
    L[0] = dJdf
    for s in reversed(range(N // K)):
        cp.copyto(states[0], checkpoints[s])
        cp.copyto(walls, wall_u[s * K : (s + 1) * K])
        # the last segment is still in memory from the forward sweep
        if s < N // K - 1:
            forward()
        backward()
    return TransientGradient(z, dalpha)
