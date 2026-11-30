"""Phase-field crack models and the nodal damage they grow from a history of the strain energy.

The damage d of a history H (per voxel, the largest tensile energy so far) solves
`2 (1 - d) H = linear d + threshold - gradient lap(d)` with 0 <= d <= 1, the irreversibility
carried by H: a `Crack` (`cuvox.core.crack`, `at1`, `at2`) holds the three coefficients,
`Damage` solves on the nodes.
"""

import functools

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from ..core.crack import Crack
from .boundary import body_load
from .materials.conduction import isotropic
from .poisson import Poisson
from .space import Space, Values
from .voxels import Solution

SLACK = 1e-6  # a free node below 0 by less stays free, so rounding cannot cycle

_mass = cp.ElementwiseKernel(
    "float32 H, float32 solid, float32 linear",
    "float32 mass",
    "mass = (linear + 2.f * H) * solid",
    "damage_mass",
)
_next_held = cp.ElementwiseKernel(
    "bool held, float32 s, float32 reaction, float32 slack",
    "bool next",
    "next = held ? reaction < 0.f : s > 1.f + slack",
    "next_held",
)  # in s = 1 - d: a held node presses on d = 0 while A s - b < 0


class Damage:
    """The nodal damage of a `Crack` on the solid voxels, the minimizer over d >= 0 of its
    crack energy plus the integral of (1 - d)^2 H.

    Elements of the space's degree: the gradient term the conduction matrix, the others the
    consistent mass and load of the voxel values, solved for s = 1 - d, whose load M
    (linear + threshold) stays fixed. d >= 0 holds by a primal-dual active set, a Dirichlet solve per set: a held node
    stays while it presses on d = 0, a free one below it is held. The set and the damage of
    the last solve start the next, so a stagger usually needs one pass, and AT2 holds none.
    d passes 1 next to a crack by the consistent mass's overshoot (1.0024 in fracture2D),
    which g(d) = (1 - eta) (1 - d)^2 + eta barely feels and a bound would chase with passes.
    """

    def __init__(self, space: Space, solid: npt.ArrayLike, crack: Crack) -> None:
        """The model of `crack` on the voxels where `solid` (voxels per axis, 1 or 0) is 1, no damage yet."""
        if space.nf != 1:
            raise ValueError(f"damage needs one component, got {space}")
        positive = crack.linear > 0 or crack.threshold > 0  # else d is free to drift
        if not (
            crack.gradient > 0 and crack.linear >= 0 <= crack.threshold and positive
        ):
            raise ValueError(
                f"crack needs gradient > 0, linear and threshold >= 0, one > 0: {crack}"
            )
        self.crack = crack
        self.solid = cp.asarray(solid, cp.float32)
        self.model = Poisson(
            space,
            Values(crack.gradient * self.solid),
            isotropic(space.grid.ndim),
            mass=Values(crack.linear * self.solid),
        )
        source = (crack.linear + crack.threshold) * self.solid
        self.load = body_load(space, source[None])
        self.void = self.load == 0  # the nodes without solid, held at s = 1, d = 0
        # s of the last solve, and s = 1 of the held nodes
        self.s, self.ones = (cp.ones(space.shape, cp.float32) for _ in range(2))
        # the nodes held at d = 0, all before the first solve, and whether any is
        self.held, self.holding = cp.ones(space.shape, cp.bool_), True
        self.model.update(fixed=self.held | self.void)

    def update(self, history: cpt.NDArray, *, lag: bool = False) -> bool:
        """The equation of `history` (voxels per axis, >= 0); returns whether the coarse levels were rebuilt (`SPDVoxelModel.update`, its `lag`)."""
        if history.shape != self.solid.shape:
            raise ValueError(
                f"history has shape {history.shape}, expected {self.solid.shape}"
            )
        mass = _mass(history, self.solid, self.crack.linear)
        return self.model.update(mass=Values(mass), lag=lag)

    @functools.cached_property
    def _energy_terms(self) -> tuple[cpt.NDArray, cpt.NDArray]:
        """The fp32 voxel masses linear h^ndim and the nodal integrals of the solid, at first use (`energy`)."""
        space = self.model.space
        linear = cp.asarray(self.crack.linear * self.solid, cp.float32)
        mass = linear * np.float32(space.grid.h**space.grid.ndim)
        return mass, body_load(space, self.solid[None])

    def energy(self, d: cpt.NDArray) -> float:
        """The crack energy of the nodal damage `d` ((1, nodes per axis)), G_c times the regularized crack length: the integral of gradient / 2 |grad d|^2 + linear / 2 d^2 + threshold d over the solid voxels, in fp32."""
        mass, weights = self._energy_terms
        elements = self.model.generic
        d = elements.vector("d", d)
        y, m = elements.apply(d), cp.zeros_like(d)
        elements.add_mass(d, mass, m)
        y += m
        return 0.5 * float(cp.vdot(d, y)) + self.crack.threshold * float(
            cp.vdot(weights, d)
        )

    def solve(
        self, *, rtol: float = 1e-6, passes: int = 50, out: cpt.NDArray | None = None
    ) -> Solution:
        """The damage of the last `update`, (1, nodes per axis) float32, from the last one's, and the CG iterations of all passes.

        Args:
            rtol: residual stop of every Dirichlet solve (`SPDVoxelModel.solve`).
            passes: active sets at most; one that keeps changing raises RuntimeError.
            out: float32 buffer of the damage, overwritten; by default a new one.
        """
        if out is not None and (out.shape != self.s.shape or out.dtype != cp.float32):
            raise ValueError(
                f"out must be float32 of shape {self.s.shape}, got {out.dtype} {out.shape}"
            )
        iterations = 0
        for _ in range(passes):
            s = self.s
            iterations += self.model.solve(
                self.load, prescribed=self.ones, x0=s, rtol=rtol, out=s
            ).iterations

            # the next set from the last: the held nodes that press on 0, the free ones below
            if self.holding:
                reaction = self.model.reaction(s, self.load)
                held = _next_held(self.held, s, reaction, np.float32(SLACK))
                changed = bool((held != self.held).any())
            else:
                held = s > 1 + SLACK
                changed = bool(held.any())
            if not changed:
                return Solution(cp.subtract(1, s, out=out), iterations)
            self.held, self.holding = held, bool(held.any())
            self.model.update(fixed=held | self.void)
        raise RuntimeError(f"the active set still changed after {passes} passes")
