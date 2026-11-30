"""A scalar carried by the lattice Boltzmann flow, whose deviation drives the flow by buoyancy.

The scalar's populations sit on the axis velocities (D2Q5) after the flow's, in the same
two buffers, so `define_simulation` and `march` step both in one kernel. They are stored
as they are, not as their deviation from rest, and relax at two rates, the flow's at two
rates too (`Boussinesq`) or by the cumulant collision (`CumulantBoussinesq`); `moments`
takes the buoyancy the collision added off the velocity, as a constant force.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from ..core.lattice import interior
from .boundary import Outflow, Periodic
from .cumulant import Cumulant
from .simulation import FLUID, LatticeBoltzmann
from .velocities import D2Q5


# -------------------------------- discretization setup -------------------------------
@dataclass(kw_only=True)
class Boussinesq(LatticeBoltzmann):
    """Weakly compressible flow carrying a scalar T, driven by the force `buoyancy * (T - reference)`.

    T is advected by the flow's velocity and diffuses at `diffusivity`, which sets the
    antisymmetric rate, `diffusivity = (1 / omega_s_minus - 1/2) / 3`; `magic` fixes the
    symmetric one as the flow's. Solids and walls hold no flux of T, a face given a value
    in `held` holds T at it (anti-bounce-back halfway). 2D, stored in the compute
    precision, on two buffers or in place.
    """

    diffusivity: float  # of the scalar, lattice units
    buoyancy: tuple[float, ...]  # force per unit volume and unit deviation of T
    reference: float = 0.0  # the T without buoyancy
    held: tuple | None = (
        None  # ((low, high),) per axis: T held on a face, None for no flux
    )

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The flow's flags, `-DSCALAR`, and the mask `-DHELD` of the held faces."""
        held = sum(
            (value is not None) << (2 * d + side)
            for d, pair in enumerate(self.held)
            for side, value in enumerate(pair)
        )
        return super().compile_flags + ("-DSCALAR", f"-DHELD={held}")

    def __post_init__(self) -> None:
        """Check the configuration, make `held` canonical and derive the scalar's two rates."""
        super().__post_init__()
        if self.ndim != 2:
            raise ValueError(f"the scalar runs in 2D, not {self.ndim}D")
        if not self.diffusivity > 0:
            raise ValueError(f"diffusivity must be positive: {self.diffusivity}")
        if len(self.buoyancy) != self.ndim:
            raise ValueError(f"buoyancy needs {self.ndim} components: {self.buoyancy}")
        if self.force is not None:
            raise ValueError(f"the buoyancy is the only force, not {self.force}")
        if self.half_storage:
            raise ValueError(f"the scalar is stored in {self.precision}, not float16")

        # held values per face, on faces whose ghost layer bounces back
        held = ((None, None),) * self.ndim if self.held is None else self.held
        if len(held) != self.ndim:
            raise ValueError(f"held needs one (low, high) pair per axis: {self.held}")
        self.held = tuple(
            (None, None) if pair is None else tuple(pair) for pair in held
        )
        for pair, faces in zip(self.held, self.boundary):
            if len(pair) != 2:
                raise ValueError(f"a held axis is a (low, high) pair: {pair}")
            for value, bc in zip(pair, faces):
                if isinstance(bc, Outflow):
                    raise ValueError("an outflow face refills no scalar")
                if value is not None and isinstance(bc, Periodic):
                    raise ValueError(f"a periodic face holds no value: {value}")

        # the scalar's populations after the flow's, and its two relaxation rates
        self.populations += len(D2Q5.w)
        tau = 3 * self.diffusivity + 0.5
        self.omega_s_minus = 1 / tau
        self.omega_s_plus = 1 / (self.magic / (tau - 0.5) + 0.5)

    @cached_property
    def held_values(self) -> cpt.NDArray:
        """(2 * ndim,) value held per face code 2 * axis + side, zero off the held faces."""
        values = [0.0 if v is None else v for pair in self.held for v in pair]
        return cp.asarray(values, dtype=self.dtype)

    def _body_force(self, f: cpt.NDArray) -> cpt.NDArray:
        """The buoyancy `buoyancy * (T - reference)` per node of the populations `f`."""
        b = cp.asarray(self.buoyancy, dtype=self.dtype).reshape(-1, 1, 1)
        return b * (f[self.q :].sum(0) - self.reference)

    def physics_args(self) -> list:
        """The flow's arguments, then the scalar's rates, buoyancy, reference and held values."""
        args = super().physics_args()
        args += [self.dtype(self.omega_s_plus), self.dtype(self.omega_s_minus)]
        args += [self.dtype(b) for b in self.buoyancy]
        return args + [self.dtype(self.reference), self.held_values]


@dataclass(kw_only=True)
class CumulantBoussinesq(Cumulant, Boussinesq):
    """The flow of `Boussinesq` through the cumulant collision of `Cumulant`, its scalar's two rates kept.

    The buoyancy enters the cumulant collision as the force does, half of it in the
    velocity; the scalar relaxes at the two rates of `Boussinesq`, `magic` (at its
    default) fixing the symmetric one. 2D on D2Q9.
    """

    transposed = False  # the buoyant adjoint transposes the scalar on two rates alone


# -------------------------------- simulation functions -------------------------------
def scalar_equilibrium(
    sim: LatticeBoltzmann, T: npt.ArrayLike, u: npt.ArrayLike | None = None
) -> cpt.NDArray:
    """The scalar's equilibrium populations `w_i T (1 + 3 c_i . u)`, stored after the flow's.

    Args:
        sim: the flow's simulation fixing the grid and the precision.
        T: scalar or padded nodal value of the scalar.
        u: (ndim,) uniform velocity, (ndim, *Nx_padded) field, or None for rest.

    Returns:
        the (5, *Nx_padded) populations, to concatenate after `equilibrium`'s.
    """
    T = cp.asarray(T, dtype=cp.float64)
    u = cp.zeros(sim.ndim) if u is None else cp.asarray(u, dtype=cp.float64)
    u = u.reshape(sim.ndim, *[1] * (sim.ndim - u.ndim + 1), *u.shape[1:])
    h = cp.empty((len(D2Q5.w), *sim.Nx_padded), dtype=sim.dtype)
    for i, (c, w) in enumerate(zip(D2Q5.c, D2Q5.w)):
        cu = 3 * sum(float(c[d]) * u[d] for d in range(sim.ndim))
        h[i] = float(w) * T * (1 + cu)
    return h


def scalar(sim: Boussinesq, f: cpt.NDArray) -> cpt.NDArray:
    """The scalar T of the populations `f` on the interior, NaN off the fluid."""
    inner = interior(sim.Nx)
    T = f[sim.q :].sum(0)[inner]
    return cp.where(sim.flags[inner] == FLUID, T, np.nan)
