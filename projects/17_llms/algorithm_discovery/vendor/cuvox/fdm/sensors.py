import copy
import dataclasses
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from .sensitivity import l2_misfit, sensitivity
from .sources import distribute
from .wave import Gradients, Simulation, Source, simulate


# -------------------------------------- helpers --------------------------------------
def _reparametrize(
    sim: Simulation, indicator: cpt.NDArray, grads: Gradients
) -> cpt.NDArray:
    """Chain d(cost)/d(mass, stiff) onto the indicator with `parametrization_jacobian`."""
    d_mass, d_stiff = sim.parametrization_jacobian(indicator)
    return d_mass * grads.mass + d_stiff * grads.stiff


def _replicate(value, device: int):
    """`value` with every device array in it copied onto `device`, shared if already there"""
    if isinstance(value, cp.ndarray):
        if value.device.id == device:
            return value
        with cp.cuda.Device(device):
            return value.copy()

    # containers rebuilt around their replicated contents
    if isinstance(value, (list, tuple)):
        moved = [_replicate(v, device) for v in value]
        return value._make(moved) if hasattr(value, "_make") else type(value)(moved)

    # objects copied with their device arrays replicated, untouched if none moved
    if isinstance(value, Sensors):
        twin = copy.copy(value)
        vars(twin).update({k: _replicate(v, device) for k, v in vars(value).items()})
        return twin
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = [f.name for f in dataclasses.fields(value) if f.init]
        moved = {k: _replicate(getattr(value, k), device) for k in fields}
        if all(moved[k] is getattr(value, k) for k in fields):
            return value
        with cp.cuda.Device(device):
            return dataclasses.replace(value, **moved)
    return value


def _spread(
    devices: Sequence[int], work: Callable, shared: tuple, *shots: Sequence
) -> list:
    """`work(*shared, *shares)` per device, its share every `len(devices)`-th entry of `shots`.

    Each device runs in its own thread on its own stream, with `shared` and its share
    replicated there, and what `work` returns comes back onto the calling device.
    """
    cp.cuda.get_current_stream().synchronize()
    home, n = cp.cuda.Device().id, len(devices)

    def run(k):
        device = devices[k]
        with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True) as stream:
            shares = (_replicate(list(s[k::n]), device) for s in shots)
            out = work(*_replicate(shared, device), *shares)
            stream.synchronize()
        return _replicate(out, home)

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(run, range(n)))


# -------------------------------------- general --------------------------------------
class CostGradient(NamedTuple):
    """A cost and its derivative with respect to the indicator."""

    cost: float
    gradient: cpt.NDArray  # (*Nx_padded) d(cost)/d(indicator), reparametrized


class Response(NamedTuple):
    """A cost and the wave field that scored it."""

    cost: float
    wavefield: cpt.NDArray  # the field at the last step over the logical grid


class Sensors:
    """Receivers at arbitrary coordinates, multilinearly interpolated onto the grid.

    The interpolation `nodes` and `weights` are precomputed once, so `traces` and its
    transpose `scatter` are the only per-record work.

    Args:
        sim: the simulation whose grid the receivers land on.
        coords: (count, ndim) physical coordinates of the receivers.
        direction: (ndim,) or (count, ndim) components each receiver measures along,
            required where the unknown is a vector.
    """

    def __init__(
        self,
        sim: Simulation,
        coords: npt.ArrayLike,
        *,
        direction: npt.ArrayLike | None = None,
    ) -> None:
        self.sim = sim
        self.coordinates = np.atleast_2d(np.asarray(coords, dtype=float))
        self.count = len(self.coordinates)
        self.nodes, self.weights = distribute(
            sim, self.coordinates, direction=direction
        )

    def traces(self, record: cpt.NDArray) -> cpt.NDArray:
        """(N, count * 2**ndim) node record -> (N, count) receiver traces"""
        return (record.reshape(record.shape[0], self.count, -1) * self.weights).sum(2)

    def scatter(self, dphi: cpt.NDArray) -> cpt.NDArray:
        """transpose of `traces`: (N, count) -> (N, count * 2**ndim)"""
        return (dphi[:, :, None] * self.weights).reshape(dphi.shape[0], -1)

    def objective(self, objective: Callable) -> Callable:
        """Lift a receiver-space `objective` into the node space `sensitivity` wants"""

        def wrapped(record):
            cost, dphi = objective(self.traces(record))
            return cost, self.scatter(dphi)

        return wrapped


# ---------------------------------------- fwi ----------------------------------------
def measure(
    sim: Simulation,
    sources: Sequence[Source],
    indicator: cpt.NDArray,
    sensors: Sensors,
    *,
    devices: Sequence[int] | None = None,
) -> list[cpt.NDArray]:
    """Receiver traces per shot: the synthetic experiment an inversion is fitted to.

    `devices` spreads the shots over several GPUs, every `len(devices)`-th on each.
    """
    if devices is not None:
        parts = _spread(
            devices,
            lambda sim, indicator, sensors, share: measure(
                sim, share, indicator, sensors
            ),
            (sim, indicator, sensors),
            sources,
        )
        return [parts[i % len(parts)][i // len(parts)] for i in range(len(sources))]
    return [
        sensors.traces(simulate(sim, source, indicator, sensors=sensors.nodes).traces)
        for source in sources
    ]


def misfit(
    sim: Simulation,
    sources: Sequence[Source],
    indicator: cpt.NDArray,
    sensors: Sensors,
    observed: Sequence[cpt.NDArray],
    *,
    objective: Callable = l2_misfit,
    devices: Sequence[int] | None = None,
) -> float:
    """The cost `misfit_gradient` returns, without its gradient: forward passes only."""
    traces = measure(sim, sources, indicator, sensors, devices=devices)
    return sum(objective(data)(t)[0] for t, data in zip(traces, observed))


def misfit_gradient(
    sim: Simulation,
    sources: Sequence[Source],
    indicator: cpt.NDArray,
    sensors: Sensors,
    observed: Sequence[cpt.NDArray],
    *,
    objective: Callable = l2_misfit,
    adjoint: Callable = sensitivity,
    devices: Sequence[int] | None = None,
) -> CostGradient:
    """Misfit summed over the shots and its derivative with respect to `indicator`.

    Args:
        sim: the simulation each shot is run in.
        sources: the shot list, one adjoint solve each.
        indicator: the design field the gradient is taken with respect to.
        sensors: the receiver array the objective is evaluated on.
        observed: the measured traces, one (N, count) record per shot.
        objective: factory taking one record and returning `objective(traces)`.
        adjoint: which variant computes each shot, `reconstruction_sensitivity`
            where the stored history no longer fits.
        devices: GPUs to spread the shots over, every `len(devices)`-th on each, or
            None for the current one. A GPU listed twice runs two shots at once,
            which pays only while the fields of both fit in its L2 cache together
            and slows a larger grid down.

    Returns:
        the cost and its gradient, reparametrized from (mass, stiff) onto `indicator`.
    """
    if devices is not None:
        parts = _spread(
            devices,
            lambda sim, indicator, sensors, share, data: misfit_gradient(
                sim,
                share,
                indicator,
                sensors,
                data,
                objective=objective,
                adjoint=adjoint,
            ),
            (sim, indicator, sensors),
            sources,
            observed,
        )
        return CostGradient(sum(c for c, _ in parts), sum(g for _, g in parts))
    cost = 0.0
    gradient = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    for source, data in zip(sources, observed):
        shot_cost, grads, _, _ = adjoint(
            sim, source, indicator, sensors.nodes, sensors.objective(objective(data))
        )
        cost += shot_cost
        gradient += _reparametrize(sim, indicator, grads)
    return CostGradient(cost, gradient)


# ---------------------------------------- tato ---------------------------------------
def energy(sim: Simulation) -> Callable:
    """Objective factory: J = 1/2 int_region int_t p^2, the energy reaching the sensors."""
    scale = float(np.prod(sim.dx)) * sim.dt

    def objective(traces):
        return 0.5 * scale * float(cp.sum(traces**2)), scale * traces

    return objective


def response(
    sim: Simulation,
    source: Source,
    indicator: cpt.NDArray,
    sensors: cpt.NDArray[cp.int32],
    objective: Callable,
) -> Response:
    """The cost `response_gradient` returns, without its gradient: one forward pass.

    The wave field comes back too, so the design a cost was read from is plotted
    together with the wave that scored it.
    """
    run = simulate(sim, source, indicator, sensors=sensors)
    return Response(objective(run.traces)[0], run.field)


def response_gradient(
    sim: Simulation,
    source: Source,
    indicator: cpt.NDArray,
    sensors: cpt.NDArray[cp.int32],
    objective: Callable,
    *,
    adjoint: Callable = sensitivity,
) -> CostGradient:
    """Cost of one shot and its derivative with respect to `indicator`.

    Args:
        sim: the simulation the forward and adjoint passes both step.
        source: the shot to differentiate, its position interior nodes only.
        indicator: the design field the gradient is taken with respect to.
        sensors: (ndim, num_sensors) interior grid indices the objective reads.
        objective: takes the (N, num_sensors) record, returns (cost, dcost/dtraces).
        adjoint: which variant computes the gradient, `reconstruction_sensitivity`
            where the stored history no longer fits.

    Returns:
        the cost and its gradient, reparametrized from (mass, stiff) onto `indicator`.
    """
    cost, grads, _, _ = adjoint(sim, source, indicator, sensors, objective)
    return CostGradient(cost, _reparametrize(sim, indicator, grads))


# ---------------------------------------- tpto ---------------------------------------
def intensity(
    sim: Simulation,
    frequencies: npt.ArrayLike,
    *,
    weights: cpt.NDArray | npt.ArrayLike | None = None,
) -> Callable:
    """Objective factory: J = sum |u_hat(f)|**2, the spectral intensity at the sensors.

    Args:
        sim: the simulation the record comes from, whose `dt` and `N` fix the
            transform.
        frequencies: one frequency, or several scored by the same run.
        weights: (num_frequencies, num_sensors), or anything broadcasting to it, so one
            record scores several ports each at its own frequency. Defaults to 1.

    Returns:
        the objective `sensitivity` takes. The transform is linear in the record, so
        its adjoint is the same pair of tables read backwards.
    """
    # the phase reaches 1e5 radians over a long run, so it is built in double
    f = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    t = np.arange(sim.N, dtype=np.float64) * sim.dt
    phase = 2.0 * np.pi * t[:, None] * f[None, :]
    cos = cp.asarray(np.cos(phase), dtype=sim.dtype)
    sin = cp.asarray(np.sin(phase), dtype=sim.dtype)
    scale = sim.dtype(sim.dt)
    w = 1.0 if weights is None else cp.asarray(weights, dtype=sim.dtype)

    # real tables rather than one complex one: half the work, and no conjugate to drop
    def objective(traces):
        re = scale * (cos.T @ traces)
        im = -scale * (sin.T @ traces)
        cost = float(cp.sum(w * (re * re + im * im)))
        return cost, 2.0 * scale * (cos @ (w * re) - sin @ (w * im))

    return objective
