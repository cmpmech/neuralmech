"""The fem models as members of a coupled problem (`cuvox.core.coupling`): solves from inputs whose
application is kernels (an update of the voxel coefficients, a pressure load, a history), outputs
derived by kernels (an energy density, a dilatation).

A member keeps its field in the precision it is given (fp64 from fp32 solves where a coupling
needs the rounding of fp64 below the solver's tolerance) and allocates its buffers once.
"""

import itertools
import math
from collections.abc import Callable

import numpy as np

from ..core.adjoint import Bars
from ..core.backend import cp, cpt, csp, cspla
from ..core.coupling import Input, Member, Output, Reverse
from ..core.grid import Centres, Corners
from ..core.krylov import Linear
from . import volumetric
from .elasticity import Elasticity
from .elements import stiffness as unit_stiffness
from .fracture import Damage
from .generic import GenericElements
from .helmholtz import Helmholtz
from .multigrid import mass_behind
from .newton import newton
from .nonlinear import NonlinearModel
from .space import Values
from .voxels import SPDVoxelModel, fixed_mask, free_mask

_energy_density = cp.ElementwiseKernel(
    "float32 s, float32 minus_kscale, float32 volume",
    "float32 e",
    "e = (-0.5f * (s * minus_kscale)) / volume",
    "energy_density",
)  # u^T K u of a voxel at a unit coefficient to its strain energy density, as fracture2D
_central_difference = cp.ElementwiseKernel(
    "T f, T r, T d, T w, T dt, T beta",
    "T v, T u",
    "v = v + dt * ((f - r - beta * d) * w); u = u + dt * v",
    "central_difference",
)  # v += dt M^-1 (f - R(u) - beta K_t v), u += dt v; w the inverse lumped mass, 0 at the fixed dofs
_dissipation = cp.ElementwiseKernel(
    "float32 mean, complex64 m, float32 scale",
    "float32 q",
    "q = scale * (m.imag() * mean)",
    "dissipation",
)  # 1/2 omega^3 Im(m) times the voxel mean of |u|^2; scale 1/2 omega^3 / h^ndim, m stored times h^ndim


# --------------------------------------- members -------------------------------------
class Static(Member):
    """An `SPDVoxelModel` of any degree as a member: the field `u` of a linear solve from its inputs, warm started.

    Inputs: `stiffness` (the coefficient of the solid voxels at the voxel centres, by
    `update`: a Young's modulus, a conductivity; the void stays void), `load` (the nodal
    loads), `prescribed` (the values at the fixed dofs, set by the driver). Output `u`, at the
    nodes of the model's degree. Its reverse solves K lambda = u_bar by the member's solve
    and stops; a member of `lag` has none.
    """

    def __init__(
        self,
        model: SPDVoxelModel,
        u: cpt.NDArray,
        *,
        load: cpt.NDArray | None = None,
        lag: bool = False,
        etol: float = 5e-6,
        rtol: float | None = None,
        maxiter: int = 1000,
    ) -> None:
        """The member of `model` from the field `u` (`space.shape`, fp32 or fp64, kept), the input `load` starting at `load` (`space.shape`, copied), `lag` for its updates and the stops of `SPDVoxelModel.solve`."""
        shape, dtype = model.space.shape, u.dtype
        if u.shape != shape or dtype not in (cp.float32, cp.float64):
            raise ValueError(f"u must be fp32 or fp64 of shape {shape}, got {u.shape}")
        self.model, self.grid, self.lag = model, model.space.grid, lag
        self.etol, self.rtol, self.maxiter = etol, rtol, maxiter
        nodes, voxels = Corners(model.degree), model.space.grid.voxels

        # the ports
        self.u = Output("u", nodes, cp.ascontiguousarray(u))
        self.stiffness = Input("stiffness", Centres(), cp.zeros(voxels, cp.float32))
        self.prescribed = Input("prescribed", nodes, cp.zeros(shape, cp.float32))
        start = cp.zeros(shape, dtype) if load is None else cp.array(load, dtype)
        self.load = Input("load", nodes, start)

        # the solve's loads, the solid voxels (not the mass behind the coefficients)
        self._loads = None if load is None else self.load.array
        self._loaded = load is not None
        self._solid = model.solid

        # the fp32 solution and coefficients
        same = dtype == cp.float32
        self._solution = self.u.array if same else cp.empty(shape, cp.float32)
        self._coefficient = cp.empty(voxels, cp.float32)
        self.iterations, self.rebuilt = 0, False

    def enter(self, port: Input) -> None:
        """The stiffness as the voxel coefficients (`update`), the load as the solve's."""
        if port is self.stiffness:
            cp.multiply(self.stiffness.array, self._solid, out=self._coefficient)
            self.rebuilt = self.model.update(Values(self._coefficient), lag=self.lag)
        if port is self.load:
            self._loads, self._loaded = self.load.array, True

    def advance(self) -> None:
        """Solve for `u` from its last values."""
        out, u = self._solution, self.u.array
        solution = self.model.solve(
            self._loads,
            prescribed=self.prescribed.array,
            x0=u,
            etol=self.etol,
            rtol=self.rtol,
            maxiter=self.maxiter,
            out=out,
        )
        self.iterations = solution.iterations
        if out is not u:
            cp.copyto(u, out)

    def state(self) -> tuple[cpt.NDArray, ...]:
        """u, the next solve's warm start."""
        return (self.u.array,)

    def reverse(self) -> "_StaticReverse":
        """The solve transposed: one solve of K lambda = u_bar; ValueError for `lag`."""
        return _StaticReverse(self)


class Solid(Static):
    """An `Elasticity` model of degree 1 as a `Static` member, with the ports of its pressure.

    Inputs besides `Static`'s: `pressure` (at the nodes, the stress -pressure I as a load
    besides `load`). Outputs besides `u`: `energy` (the strain energy density at a unit
    modulus, at the voxel centres, fp32), `dilatation` (the integral of N div u at the
    nodes, in the precision of `u`).
    """

    def __init__(
        self,
        model: Elasticity,
        u: cpt.NDArray,
        *,
        load: cpt.NDArray | None = None,
        lag: bool = False,
        etol: float = 5e-6,
        rtol: float | None = None,
        maxiter: int = 1000,
    ) -> None:
        """The member of `model` from the displacement `u` ((ndim, nodes per axis), fp32 or fp64, kept), the input `load` starting at `load` (`space.shape`, copied), `lag` for its updates and the stops of `SPDVoxelModel.solve`."""
        if model.degree != 1:
            raise ValueError(f"a solid member needs degree 1, got {model.degree}")
        super().__init__(
            model, u, load=load, lag=lag, etol=etol, rtol=rtol, maxiter=maxiter
        )
        nodes, voxels, dtype = model.nodes, model.space.grid.voxels, u.dtype

        # the ports of the pressure, the force of the pressure and the load
        self.energy = Output("energy", Centres(), cp.empty(voxels, cp.float32))
        self.dilatation = Output("dilatation", Corners(1), cp.empty(nodes, dtype))
        self.pressure = Input("pressure", Corners(1), cp.zeros(nodes, dtype))
        self._force, self._pressed = cp.empty(model.space.shape, dtype), False

    def enter(self, port: Input) -> None:
        """`Static`'s inputs, the pressure as a load beside the load."""
        super().enter(port)
        self._pressed |= port is self.pressure
        if self._pressed and (port is self.pressure or port is self.load):
            h = self.model.h
            volumetric.pressure_load(self.pressure.array, self._solid, h, self._force)
            if self._loaded:
                self._force += self.load.array
            self._loads = self._force

    def read(self, output: Output) -> cpt.NDArray:
        """The energy density and the dilatation by their kernels, the displacement as it is."""
        model = self.model
        if output is self.energy:
            out = self.energy.array
            model._element_energies(model.generic.vector("u", self.u.array), out)
            volume = np.float32(model.h**model.ndim)
            _energy_density(out, np.float32(-model.kscale), volume, out)
        if output is self.dilatation:
            out = self.dilatation.array
            volumetric.dilatation(self.u.array, self._solid, model.h, out)
        return output.array

    def reverse(self) -> "_SolidReverse":
        """`Static`'s with the ports of the pressure; ValueError for `lag` or a model of labels."""
        return _SolidReverse(self)


class _LinearReverse(Reverse):
    """The reverse of a linear solve of an `SPDVoxelModel`: lambda = A^-1 u_bar at the free dofs (0 at the others), by the member's solve and stops.

    Then `prescribed` u_bar - A lambda at the fixed dofs and the member's other inputs by
    `_inputs`; u's cotangent is consumed.
    """

    def __init__(self, member: "Static | ImplicitEuler") -> None:
        model, u = member.model, member.u.array
        self.member, self._lambda = member, cp.empty(u.shape, cp.float32)
        fixed = fixed_mask(model.free, model.nf)
        self._fixed = fixed.reshape(u.shape).astype(u.dtype)

    def advance(self, bars: Bars) -> None:
        """The cotangents of the inputs from u's, consumed; lambda left in `_lambda`."""
        member, model = self.member, self.member.model
        u_bar = bars[member.u]
        model.solve(
            u_bar,
            etol=member.etol,
            rtol=member.rtol,
            maxiter=member.maxiter,
            out=self._lambda,
        )
        lam = self._lambda.astype(u_bar.dtype)
        self._inputs(bars, lam)
        bars[member.prescribed] += self._fixed * u_bar - model.reaction(lam)
        u_bar.fill(0)

    def _inputs(self, bars: Bars, lam: cpt.NDArray) -> None:
        """The cotangents of the member's inputs but `prescribed` from `lam`, lambda in u's precision."""
        raise NotImplementedError


class _StaticReverse(_LinearReverse):
    """The reverse of a `Static` solve: `_LinearReverse`'s, A the stiffness K.

    Then `load` lambda once the member has a load and `stiffness` -lambda^T (dK/dc_v) u of
    each solid voxel v (`vjp`); the warm start moves no solution. ValueError for `lag`: the
    coarse levels it keeps follow the updates before a checkpoint, so a recomputed step
    differs.
    """

    def __init__(self, member: Static) -> None:
        if member.lag:
            raise ValueError(
                "a member with lag=True has no reverse: its coarse levels follow the "
                "updates before a checkpoint, so a recomputed step differs"
            )
        super().__init__(member)

    def _inputs(self, bars: Bars, lam: cpt.NDArray) -> None:
        """`load` and `stiffness`."""
        member = self.member
        if member._loaded:
            bars[member.load] += lam
        vjp = member.model.vjp(member.u.array, self._lambda)
        vjp *= member._solid
        bars[member.stiffness] += vjp


class _SolidReverse(_StaticReverse):
    """The reverse of a `Solid` solve: `Static`'s, u_bar first taking the cotangents of the derived outputs.

    The dilatation's adds D^T dilatation_bar (`pressure_load`), the energy's its derivative,
    sum_v energy_bar_v kscale / h^d K u_v (a stiffness pass at those coefficients); after
    the solve `pressure` takes D lambda (`dilatation`) once the member has a pressure.
    ValueError for a model of labels, whose kernels read coefficients through its table only.
    """

    def __init__(self, member: Solid) -> None:
        super().__init__(member)
        model, dtype = member.model, member.u.array.dtype
        if model.table is not None:
            raise ValueError(
                "a solid member's reverse needs a model of Values, not Labels"
            )
        K = unit_stiffness(model.ndim, model.material, model.degree)
        self._weights = cp.empty(model.space.grid.voxels, cp.float32)
        self._energy = GenericElements(model.module, model.space, self._weights, K)
        self._scale = np.float32(model.kscale / model.h**model.ndim)
        self._force = cp.empty(model.space.shape, dtype)
        self._pressure = cp.empty(model.nodes, dtype)

    def advance(self, bars: Bars) -> None:
        """The cotangents of the inputs from those of u, the dilatation and the energy, consumed."""
        member, h = self.member, self.member.model.h
        u_bar, dilatation, energy = (
            bars[port] for port in (member.u, member.dilatation, member.energy)
        )

        # the derived outputs' cotangents into u's, consumed
        volumetric.pressure_load(dilatation, member._solid, h, self._force)
        u_bar += self._force
        cp.multiply(energy, self._scale, out=self._weights)
        u_bar += self._energy.apply(member.u.array)
        dilatation.fill(0)
        energy.fill(0)

        # the solve's reverse, then the pressure's
        super().advance(bars)
        if member._pressed:
            lam = self._lambda.astype(self._pressure.dtype)
            volumetric.dilatation(lam, member._solid, h, self._pressure)
            bars[member.pressure] += self._pressure


class Cracking(Member):
    """A `Damage` model as a member: the nodal damage `d` from the history of the energy density it is given.

    Input `energy` (the tensile strain energy density at the voxel centres); the member keeps the
    history H = max(H, energy), its irreversible state, and updates the damage equation by it
    (which drops the void voxels). Output `d` (1, nodes per axis), fp32.
    """

    def __init__(
        self,
        damage: Damage,
        history: cpt.NDArray,
        *,
        lag: bool = False,
        rtol: float = 1e-6,
    ) -> None:
        """The member of `damage` from the `history` (voxels per axis, fp32, copied), `lag` for its updates, `rtol` of its solves."""
        voxels = damage.solid.shape
        if history.shape != voxels:
            raise ValueError(f"history has shape {history.shape}, expected {voxels}")
        self.damage, self.lag, self.rtol = damage, lag, rtol
        self.grid = damage.model.space.grid
        self.history = cp.array(history, cp.float32)
        self.energy = Input("energy", Centres(), cp.zeros(voxels, cp.float32))
        self.d = Output("d", Corners(1), cp.zeros(damage.model.space.shape, cp.float32))
        self.iterations, self.rebuilt = 0, False

    def enter(self, port: Input) -> None:
        """The history of the energy, the damage equation of it."""
        cp.maximum(self.history, self.energy.array, out=self.history)
        self.rebuilt = self.damage.update(self.history, lag=self.lag)

    def advance(self) -> None:
        """The damage of the last history, from the last damage."""
        solution = self.damage.solve(rtol=self.rtol, out=self.d.array)
        self.iterations = solution.iterations


class ImplicitEuler(Member):
    """Backward-Euler steps of a model with a mass term m: (M / dt + K) u_n+1 = M (u_n + dt s) / dt + f.

    The model's mass becomes m / dt in place and its hierarchy is set up again once, so dt is
    stated here alone. Inputs: `source` s (a rate per unit capacity at the nodes: a heat source over rho c),
    `load` f (nodal), `prescribed` (the values at the fixed dofs, set by the driver). Output
    `u`, in the precision of the field it starts from, by fp32 solves; `start` keeps u_n.
    """

    def __init__(
        self,
        model: SPDVoxelModel,
        dt: float,
        u: cpt.NDArray,
        *,
        warm: bool = True,
        etol: float = 5e-6,
        rtol: float | None = None,
        maxiter: int = 1000,
    ) -> None:
        """The steps of `dt` of `model` from `u` (`space.shape`, fp32 or fp64, kept), each solve started from the last `u` if `warm`, else from a full-multigrid correction of zero, to the stops of `SPDVoxelModel.solve`."""
        shape, dtype = model.space.shape, u.dtype
        if not model.has_mass:
            raise ValueError("ImplicitEuler needs a model with a mass term")
        if not (dt > 0 and math.isfinite(dt)):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        if u.shape != shape or dtype not in (cp.float32, cp.float64):
            raise ValueError(f"u must be fp32 or fp64 of shape {shape}, got {u.shape}")

        # the mass over dt
        mass = mass_behind(model.coeff)
        mass[...] = (mass.astype(cp.float64) / dt).astype(cp.float32)
        model.update()
        self.model, self.grid, self.dt, self.warm = model, model.space.grid, dt, warm
        self.etol, self.rtol, self.maxiter = etol, rtol, maxiter

        # the ports, the start of the step and the fp32 solution
        self.u = Output("u", Corners(model.degree), cp.ascontiguousarray(u))
        self.source = Input("source", Corners(model.degree), cp.zeros(shape, dtype))
        self.load = Input("load", Corners(model.degree), cp.zeros(shape, dtype))
        self.prescribed = Input(
            "prescribed", Corners(model.degree), cp.zeros(shape, cp.float32)
        )
        self.u_n, self._from = self.u.array.copy(), cp.empty(shape, dtype)
        self._solution = cp.empty(shape, cp.float32)
        self.iterations = 0

    def start(self) -> None:
        """u_n = u."""
        cp.copyto(self.u_n, self.u.array)

    def advance(self) -> None:
        """u_n+1 from u_n, the source and the load."""
        cp.multiply(self.source.array, self.dt, out=self._from)
        self._from += self.u_n
        rhs = self.model.mass_apply(self._from)
        rhs += self.load.array
        x0 = self.u.array if self.warm else None
        solution = self.model.solve(
            rhs,
            prescribed=self.prescribed.array,
            x0=x0,
            etol=self.etol,
            rtol=self.rtol,
            maxiter=self.maxiter,
            out=self._solution,
        )
        self.iterations = solution.iterations
        cp.copyto(self.u.array, self._solution)

    def state(self) -> tuple[cpt.NDArray, ...]:
        """u, the next step's u_n and warm start."""
        return (self.u.array,)

    def reverse(self) -> "_ImplicitEulerReverse":
        """The step transposed: one solve of (M / dt + K) lambda = u_bar."""
        return _ImplicitEulerReverse(self)


class _ImplicitEulerReverse(_LinearReverse):
    """The reverse of a backward-Euler step: `_LinearReverse`'s, with A = M / dt + K.

    Then u_n_bar += M lambda / dt (the mass the model holds), `source` M lambda, `load`
    lambda.
    """

    def __init__(self, member: ImplicitEuler) -> None:
        super().__init__(member)
        self._u_n = cp.zeros_like(member.u.array)  # the cotangent of u_n

    def _inputs(self, bars: Bars, lam: cpt.NDArray) -> None:
        """u_n's, `source` and `load`."""
        member = self.member
        mass = member.model.mass_apply(lam)  # M lambda / dt
        self._u_n += mass
        bars[member.source] += member.dt * mass
        bars[member.load] += lam

    def start(self, bars: Bars) -> None:
        """u_n's cotangent into u's."""
        bars[self.member.u] += self._u_n
        self._u_n.fill(0)


class CentralDifference(Member):
    """Explicit central-difference steps of a `NonlinearModel` of degree 1 with the lumped mass: M dv/dt = f - R(u) - beta K_t(u) v.

    An advance takes `steps` steps of `dt` from the state at the step's start, the load held:
    v_n+1/2 = v_n-1/2 + dt M^-1 (f - R(u_n) - beta K_t(u_n) v_n-1/2), u_n+1 = u_n + dt
    v_n+1/2; the fixed dofs never move. M is `density` times the row sums of the voxel mass,
    density h^d / 2^d of each solid voxel at its corners; beta, `damping`, the stiffness-
    proportional (Rayleigh) damping, a damping ratio beta omega / 2 at the frequency omega.
    Input `load` f (nodal forces). Outputs `u` and `v`, the velocity of the last half step;
    `start` keeps both, so the passes of a fixed point repeat the step.
    """

    def __init__(
        self,
        model: NonlinearModel,
        dt: float,
        u: cpt.NDArray,
        *,
        density: float,
        v: cpt.NDArray | None = None,
        steps: int = 1,
        damping: float = 0.0,
    ) -> None:
        """The steps of `dt` of `model` from `u` (`space.shape` of the model's dtype, kept) and `v` (the velocity half a step before, copied and zeroed off the free dofs; None for rest)."""
        shape, dtype = model.space.shape, model.dtype
        if model.degree != 1:
            raise ValueError(f"central differences need degree 1, got {model.degree}")
        if not (dt > 0 and math.isfinite(dt)):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        if not (density > 0 and math.isfinite(density)):
            raise ValueError(f"density must be finite and > 0, got {density}")
        if not (isinstance(steps, int) and steps >= 1):
            raise ValueError(f"steps must be an integer >= 1, got {steps}")
        if not (damping >= 0 and math.isfinite(damping)):
            raise ValueError(f"damping must be finite and >= 0, got {damping}")

        # the start, as the model's vectors
        for name, x in (("u", u), ("v", v)):
            if x is not None and (x.shape != shape or x.dtype != dtype):
                raise ValueError(
                    f"{name} must be {dtype} of shape {shape}, got {x.dtype} {x.shape}"
                )
        self.model, self.grid, self.dt, self.steps = model, model.space.grid, dt, steps
        self.damping = damping

        # the ports, the state at the step's start, the internal forces
        self.u = Output("u", Corners(1), cp.ascontiguousarray(u))
        start = cp.zeros(shape, dtype) if v is None else cp.array(v, dtype)
        self.v = Output("v", Corners(1), start)
        self.load = Input("load", Corners(1), cp.zeros(shape, dtype))
        self._u0, self._v0 = self.u.array.copy(), self.v.array.copy()
        self._forces, self._damped = cp.empty(shape, dtype), cp.zeros(shape, dtype)
        self._dt, self._beta = dtype.type(dt), dtype.type(damping)

        # the lumped mass at the nodes, its inverse at the free dofs
        solid, voxels = model.solid, model.space.grid.voxels
        self.mass = cp.zeros(shape[1:], dtype)
        for offset in itertools.product((0, 1), repeat=model.ndim):
            self.mass[tuple(slice(o, o + n) for o, n in zip(offset, voxels))] += solid
        self.mass *= density * model.h**model.ndim / 2**model.ndim
        free = free_mask(model.free, model.nf).reshape(shape).astype(dtype)
        self._inverse = free / cp.where(self.mass > 0, self.mass, 1)
        cp.multiply(self.v.array, free, out=self.v.array)
        cp.copyto(self._v0, self.v.array)

    def start(self) -> None:
        """The state at the step's start."""
        cp.copyto(self._u0, self.u.array)
        cp.copyto(self._v0, self.v.array)

    def advance(self) -> None:
        """`steps` steps from the step's start."""
        u, v = self.u.array, self.v.array
        cp.copyto(u, self._u0)
        cp.copyto(v, self._v0)
        f, r, d = self.load.array, self._forces, self._damped
        for _ in range(self.steps):
            self.model.forces(u, r)
            if self.damping:
                self.model.apply(u, v, d)
            _central_difference(f, r, d, self._inverse, self._dt, self._beta, v, u)

    def critical_dt(self) -> float:
        """The largest stable step at the current `u`, 2 (sqrt(1 + xi^2) - xi) / omega_max: omega_max^2 the largest eigenvalue of M^-1 K_t(u) on the free dofs (the assembled tangent, the sparse eigsh: cupyx's, scipy's on the CPU; reads the host), xi = damping omega_max / 2."""
        model = self.model
        free = model.free_dofs
        if free.size < 2:
            raise ValueError(f"{free.size} free dofs: no critical step")
        scale = 1 / cp.sqrt(cp.tile(self.mass.ravel(), model.nf)[free])
        K = model.assemble(self.u.array.ravel())
        A = csp.diags(scale) @ K @ csp.diags(scale)
        largest = float(cspla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0])
        xi = self.damping * math.sqrt(largest) / 2
        return 2 * (math.sqrt(1 + xi**2) - xi) / math.sqrt(largest)


class TimeHarmonic(Member):
    """A `Helmholtz` model as a member: the complex field of a solve at the angular frequency `omega` from its inputs, as real planes.

    Couplings carry real values, so the complex vectors are the solver's planes, (2 nf, nodes
    per axis) float32: the real parts of the nf components, then the imaginary ones. Inputs:
    `load` (the nodal loads, planes), `prescribed` (planes of the values at the fixed dofs,
    set by the driver), `stiffness` and `mass` (of every voxel at the voxel centres, the mass
    as the planes (2, voxels per axis) of its real and imaginary part; both start at the
    model's values and enter by `update(..., keep_dampings=True)` before the next solve).
    Outputs: `u` (planes), `dissipation` (1/2 omega^3 Im(m) |u|^2 at the voxel centres,
    the voxel mean of |u|^2, fp32: the mean loss density, |J|^2 / 2 sigma of eddy currents).
    Each solve starts BiCGStab from zero. Its reverse solves A lambda = conj(u_bar) by the
    member's solve and stops; a model with a PML has none.
    """

    def __init__(
        self,
        model: Helmholtz,
        omega: float,
        *,
        beta: float | None = None,
        rtol: float = 1e-6,
        maxiter: int = 1000,
    ) -> None:
        """The member of `model` at `omega`, `beta` the shift of its preconditioner (None for `helmholtz.BETA`) and the stops of `Helmholtz.solve`."""
        if not (omega > 0 and math.isfinite(omega)):
            raise ValueError(f"omega must be finite and > 0, got {omega}")
        if model.table is not None:
            raise ValueError(
                "a time-harmonic member needs a model of Values, not labels"
            )
        self.model, self.grid, self.omega = model, model.space.grid, omega
        self.beta, self.rtol, self.maxiter = beta, rtol, maxiter
        nf, nodes, voxels = model.nf, Corners(model.degree), model.space.grid.voxels
        planes = (2 * nf, *model.nodes)

        # the ports, the materials at the model's values
        self.u = Output("u", nodes, cp.zeros(planes, cp.float32))
        self.dissipation = Output(
            "dissipation", Centres(), cp.empty(voxels, cp.float32)
        )
        self.load = Input("load", nodes, cp.zeros(planes, cp.float32))
        self.prescribed = Input("prescribed", nodes, cp.zeros(planes, cp.float32))
        stiffness = model.coeff / model.coeff_scale
        self.stiffness = Input("stiffness", Centres(), stiffness.astype(cp.float32))
        mass = model.mass / model.mass_scale
        mass = cp.stack((mass.real, mass.imag)).astype(cp.float32)
        self.mass = Input("mass", Centres(), mass)

        # 1 at the fixed dofs of the node bits (bit 4 + f), both planes
        fixed = fixed_mask(model.free, nf)
        self._fixed = cp.concatenate((fixed, fixed)).reshape(planes)

        # the complex vectors of a solve, the conjugate planes and the voxel products
        self._lift, self._conjugate = (cp.empty_like(self.u.array) for _ in range(2))
        self._x, self._y, self._F = (
            cp.empty(model.space.shape, cp.complex64) for _ in range(3)
        )
        self._mass = cp.empty(voxels, cp.complex64)
        self._products = cp.empty((3, *voxels), cp.float32)
        self._scale = np.float32(0.5 * omega**3 / float(model.mass_scale))
        self._entered = False
        self.iterations, self.residual = 0, 0.0

    def enter(self, port: Input) -> None:
        """New materials, entered by `update` once before the next solve."""
        self._entered |= port is self.stiffness or port is self.mass

    def advance(self) -> None:
        """The field of the load and the prescribed values, solved from zero."""
        model, nf, u = self.model, self.model.nf, self.u.array
        if self._entered:
            cp.copyto(self._mass.real, self.mass.array[0])
            cp.copyto(self._mass.imag, self.mass.array[1])
            stiffness, mass = Values(self.stiffness.array), Values(self._mass)
            model.update(stiffness, mass=mass, keep_dampings=True)
            self._entered = False

        # the load less A of the prescribed values, which the field takes at the fixed dofs
        cp.multiply(self.prescribed.array, self._fixed, out=self._lift)
        cp.copyto(self._x.real, self._lift[:nf])
        cp.copyto(self._x.imag, self._lift[nf:])
        model.apply(self._x, self._y, self.omega)
        cp.copyto(self._F.real, self.load.array[:nf])
        cp.copyto(self._F.imag, self.load.array[nf:])
        self._F -= self._y
        solution = model.solve(
            self._F, self.omega, beta=self.beta, rtol=self.rtol, maxiter=self.maxiter
        )
        cp.copyto(u[:nf], solution.u.real)
        cp.copyto(u[nf:], solution.u.imag)
        u += self._lift
        self.iterations, self.residual = solution.iterations, solution.residual

    def read(self, output: Output) -> cpt.NDArray:
        """The dissipation by the voxel products of the field and its conjugate, the field as it is."""
        if output is self.dissipation:
            model, nf, u = self.model, self.model.nf, self.u.array
            cp.copyto(self._conjugate[:nf], u[:nf])
            cp.negative(u[nf:], out=self._conjugate[nf:])

            # u^H M u of every unit voxel: the kernel of the sensitivities, the conjugate the adjoint
            model._voxel_products("sensitivity", u, self._conjugate, self._products)
            mean = self._products[1]  # Re(conj(u)^T M u) of a unit voxel
            _dissipation(mean, model.mass, self._scale, self.dissipation.array)
        return output.array

    def state(self) -> tuple[cpt.NDArray, ...]:
        """u, the planes a coupling reads before the next solve."""
        return (self.u.array,)

    def reverse(self) -> "_TimeHarmonicReverse":
        """The solve transposed: one solve of A lambda = conj(u_bar); ValueError for a model with a PML."""
        return _TimeHarmonicReverse(self)


class _TimeHarmonicReverse(Reverse):
    """The reverse of a time-harmonic solve: lambda = A^-1 conj(u_bar) at the free dofs (0 at the others), u_bar the planes' cotangent as a complex vector, by the member's solve and stops.

    A is complex symmetric, so dJ = Re(lambda^T (df - dA u)) at the free dofs: `load` takes
    the planes of conj(lambda), `prescribed` u_bar - conj(A lambda) at the fixed dofs (A at
    every dof by the generic kernels), `stiffness` -Re(lambda_e^T dA/dc_e u_e) and `mass`
    that of the real and the imaginary part of m_e, of each solid voxel. The dissipation's
    cotangent enters u_bar first, 2 s Im(m_e) M_e u_e of each voxel e (s = omega^3 / 2 h^d),
    and its explicit derivative the mass's imaginary part. ValueError for a model with a
    PML, whose stiffness is stretched per axis.
    """

    def __init__(self, member: TimeHarmonic) -> None:
        model = member.model
        if model.product is not None:
            raise ValueError(
                "a time-harmonic member with a PML has no reverse: its stiffness is "
                "stretched per axis"
            )
        self.member, p, voxels = member, model.degree, model.space.grid.voxels

        # the operator at every dof: the generic kernels of the stiffness and the mass
        K = unit_stiffness(model.ndim, model.material, p)
        module = model.multigrid.module
        self._elements = GenericElements(module, model.space, model.coeff, K)
        self._weights = cp.empty((3, *voxels), cp.float32)

        # the planes of lambda and of its conjugate, the voxel products
        self._lambda, self._conjugate = (
            cp.empty_like(member.u.array) for _ in range(2)
        )
        self._products = cp.empty((3, *voxels), cp.float32)
        self._loss = np.float32(0.5 * member.omega**3)

    def advance(self, bars: Bars) -> None:
        """The cotangents of the inputs from those of u and the dissipation, consumed."""
        member, model = self.member, self.member.model
        nf, omega, u = model.nf, member.omega, member.u.array
        lam, conjugate, (w, a, b) = self._lambda, self._conjugate, self._weights
        u_bar, q_bar = bars[member.u], bars[member.dissipation]
        solid = model.coeff > 0

        # the dissipation's cotangent: its derivative in u into u's, the explicit one in Im m
        member.read(member.dissipation)  # the voxel means of |u|^2 into its products
        explicit = q_bar * member._products[1] * self._loss
        cp.multiply(q_bar, model.mass.imag, out=w)
        w *= 2 * member._scale
        self._elements.add_mass(u[:nf], w, u_bar[:nf])
        self._elements.add_mass(u[nf:], w, u_bar[nf:])
        q_bar.fill(0)

        # lambda = A^-1 conj(u_bar) at the free dofs, 0 for a cotangent 0 there
        free = free_mask(model.free, nf).reshape(model.space.shape)
        rhs = (u_bar[:nf] - 1j * u_bar[nf:]) * free
        lam.fill(0)
        if bool(rhs.any()):
            solution = model.solve(
                rhs, omega, beta=member.beta, rtol=member.rtol, maxiter=member.maxiter
            )
            cp.copyto(lam[:nf], solution.u.real)
            cp.copyto(lam[nf:], solution.u.imag)
        cp.copyto(conjugate[:nf], lam[:nf])
        cp.negative(lam[nf:], out=conjugate[nf:])
        bars[member.load] += conjugate

        # the prescribed values: u_bar - conj(A lambda), A = c K - omega^2 m M at every dof
        y = cp.concatenate(
            [self._elements.apply(lam[:nf]), self._elements.apply(lam[nf:])]
        )
        cp.multiply(model.mass.real, np.float32(-(omega**2)), out=a)
        cp.multiply(model.mass.imag, np.float32(-(omega**2)), out=b)
        self._elements.add_mass(lam[:nf], a, y[:nf])
        self._elements.add_mass(conjugate[nf:], b, y[:nf])
        self._elements.add_mass(lam[nf:], a, y[nf:])
        self._elements.add_mass(lam[:nf], b, y[nf:])
        y[nf:] *= -1
        bars[member.prescribed] += member._fixed * (u_bar - y)

        # the materials: -Re(lambda_e^T dA u_e) of each solid voxel, by the sensitivity kernel
        k = self._products
        model._voxel_products("sensitivity", u, lam, k)
        bars[member.stiffness] -= np.float32(model.coeff_scale) * k[0] * solid
        scale = np.float32(omega**2 * model.mass_scale)
        mass = bars[member.mass]
        mass[0] += scale * k[1] * solid
        mass[1] += (explicit - scale * k[2]) * solid
        u_bar.fill(0)


_lift = cp.ElementwiseKernel(
    "T prescribed, T u, raw uint8 bits, int64 N",
    "T lift",
    "lift = (bits[i % N] >> (i / N + 4)) & 1 ? prescribed - u : T(0)",
    "lift",
)  # the prescribed increment at the fixed dofs (bit f + 4 of `SPDVoxelModel.free`), 0 elsewhere


class Quasistatic(Member):
    """Quasi-static equilibria of a `NonlinearModel` of any law by Newton: R(u) = f at the free dofs, u the prescribed values at the fixed ones.

    An advance solves from the state at the step's start by `newton.newton`, the prescribed
    increment lifted through the tangent in its first iteration, and commits the history of
    a law with one (`commit`); `start` keeps u and the history, so the passes of a fixed
    point repeat the step. Inputs: `stiffness` (the coefficients of the solid voxels, by
    `update`; the void stays void), `load` f (nodal forces), `prescribed` (the values at
    the fixed dofs, starting at u's). Output `u`, of the model's dtype. `newton` holds the
    last advance's `Step`. Its reverse solves K_t^T lambda = u_bar; a law with history has
    none.
    """

    def __init__(
        self,
        model: NonlinearModel,
        u: cpt.NDArray,
        *,
        solve: Callable[..., Linear],
        load: cpt.NDArray | None = None,
        rtol: float = 1e-6,
        maxiter: int = 30,
    ) -> None:
        """The member of `model` from `u` (`space.shape` of the model's dtype, kept), the input `load` starting at `load` (copied; None for none), each advance Newton by the linear solver `solve` to `rtol` in at most `maxiter` iterations."""
        shape, dtype = model.space.shape, model.dtype
        if u.shape != shape or u.dtype != dtype:
            raise ValueError(
                f"u must be {dtype} of shape {shape}, got {u.dtype} {u.shape}"
            )
        if not (rtol > 0 and math.isfinite(rtol)):
            raise ValueError(f"rtol must be finite and > 0, got {rtol}")
        if not (isinstance(maxiter, int) and maxiter >= 1):
            raise ValueError(f"maxiter must be an integer >= 1, got {maxiter}")
        self.model, self.grid, self.solve = model, model.space.grid, solve
        self.rtol, self.maxiter = rtol, maxiter
        nodes, voxels = Corners(model.degree), model.space.grid.voxels

        # the ports
        self.u = Output("u", nodes, cp.ascontiguousarray(u))
        self.stiffness = Input("stiffness", Centres(), cp.zeros(voxels, cp.float32))
        start = cp.zeros(shape, dtype) if load is None else cp.array(load, dtype)
        self.load = Input("load", nodes, start)
        self.prescribed = Input("prescribed", nodes, self.u.array.copy())

        # the forces f once given, the state at the step's start, the solid voxels
        self._load = None if load is None else self.load.array
        self._u0, self._state0 = self.u.array.copy(), model.state.copy()
        self._lift, self._advanced = cp.empty(shape, dtype), False
        self._solid, self._coefficient = model.solid, cp.empty(voxels, cp.float32)
        self.newton = None

    def enter(self, port: Input) -> None:
        """The stiffness as the voxel coefficients (`update`), the load as the forces f."""
        if port is self.stiffness:
            if self.model.table is not None:
                raise ValueError(
                    "a stiffness input needs a model of Values, not Labels"
                )
            cp.multiply(self.stiffness.array, self._solid, out=self._coefficient)
            self.model.update(Values(self._coefficient))
        if port is self.load:
            self._load = self.load.array

    def start(self) -> None:
        """u and the history at the step's start."""
        cp.copyto(self._u0, self.u.array)
        cp.copyto(self._state0, self.model.state)
        self._advanced = False

    def advance(self) -> None:
        """The equilibrium of the inputs from the step's start, its history committed."""
        model, u = self.model, self.u.array
        if self._advanced:  # a later pass of the step
            cp.copyto(u, self._u0)
            cp.copyto(model.state, self._state0)
        self._advanced = True
        _lift(self.prescribed.array, u, model.free, np.int64(model.N), self._lift)
        self.newton = newton(
            model,
            u,
            f=self._load,
            lift=self._lift,
            solve=self.solve,
            rtol=self.rtol,
            maxiter=self.maxiter,
        )
        if model.law.state:
            model.commit(u)

    def state(self) -> tuple[cpt.NDArray, ...]:
        """u, the next step's start, and the history (empty for a law without one)."""
        return (self.u.array, self.model.state)

    def reverse(self) -> "_QuasistaticReverse":
        """The equilibrium transposed: one solve of K_t(u)^T lambda = u_bar; ValueError for a law with history or a nonsymmetric tangent without a transposed solver."""
        return _QuasistaticReverse(self)


class _QuasistaticReverse(Reverse):
    """The reverse of an equilibrium: lambda = K_t(u)^-T u_bar at the free dofs (0 at the others), to the member's rtol.

    By `solve.transposed` where the solver has one (`LaggedLU`, `TangentGMRES`), else by
    `solve` (a symmetric tangent). Then `load` lambda once the member has a load,
    `prescribed` u_bar - K_t^T lambda at the fixed dofs, `stiffness` `vjp(u, lambda)` of
    each solid voxel; the equilibrium does not depend on the step's start, so u's cotangent
    is consumed. ValueError for a law with history (`vjp` has no adjoint of its path) and a
    nonsymmetric tangent (`ThirdMedium`) whose solver has no `transposed`; RuntimeError
    where the solve meets negative curvature (no adjoint at an unstable equilibrium).
    """

    def __init__(self, member: Quasistatic) -> None:
        model = member.model
        if model.law.state:
            raise ValueError(
                f"{model.law.source} has history: a quasi-static member of it has no "
                f"reverse (no adjoint of its path)"
            )
        transposed = getattr(member.solve, "transposed", None)
        if transposed is None and not model.symmetric:
            raise ValueError(
                f"{type(model).__name__} has a nonsymmetric tangent: the reverse "
                f"needs a solver with `transposed` (TangentGMRES, LaggedLU)"
            )
        self.member = member
        self._solve = member.solve if transposed is None else transposed
        shape, dtype = model.space.shape, model.dtype
        fixed = fixed_mask(model.free, model.nf)
        self._fixed = fixed.reshape(shape).astype(dtype)
        self._every = cp.full(model.free.shape, 2**model.nf - 1, cp.uint8)  # every dof
        self._lambda, self._b, self._reaction = (
            cp.empty(shape, dtype) for _ in range(3)
        )

    def advance(self, bars: Bars) -> None:
        """The cotangents of the inputs from u's, consumed."""
        member, model = self.member, self.member.model
        u, u_bar, lam = member.u.array, bars[member.u], self._lambda

        # lambda at the free dofs, 0 for a cotangent 0 there
        free = free_mask(model.free, model.nf).reshape(u.shape)
        cp.multiply(u_bar, free, out=self._b)
        lam.fill(0)
        if bool(self._b.any()):
            step = self._solve(model, u.reshape(-1), self._b.reshape(-1), member.rtol)
            if step.negative:
                raise RuntimeError(
                    "the tangent's solve met negative curvature: no adjoint at an "
                    "unstable equilibrium"
                )
            cp.copyto(lam, step.x.reshape(u.shape))
        if member._load is not None:
            bars[member.load] += lam

        # K_t^T lambda at every dof, the fixed ones too, by the transposed pass
        out = self._reaction
        model._transpose(u, lam, out, self._every)
        bars[member.prescribed] += self._fixed * (u_bar - out)
        vjp = model.vjp(u, lam)
        vjp *= member._solid
        bars[member.stiffness] += vjp
        u_bar.fill(0)
