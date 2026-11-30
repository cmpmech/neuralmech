"""Dynamic fracture as members of a coupled problem (`cuvox.core.coupling`): elastodynamics and its damage.

`Damage` lives in the state of its `Elastodynamics`, the displacement, damage and
history of every node in one array: `join` compiles a `Simultaneous` node of the two
into the step and sweep kernels of `Fracture`, taking over the degradation of the
stiffness by the damage and the tensile energy that drives it. Neither steps alone. A
step launches kernels only and depends on its parity alone, so all three are `graphed`:
`Coupled.evolve` replays the steps as CUDA graphs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy.typing as npt

from ....core.backend import cp, cpt
from ....core.coupling import Input, Joined, Map, Member, Output, Simultaneous
from ....core.crack import Crack, at2
from ....core.grid import Centres, Grid
from .fracture import Fracture, at_rest, define_simulation, energies, notch, penny

if TYPE_CHECKING:
    from ....core.coupling import Coupling, Staggered

DEGRADATION = "(1 - RESIDUAL) * ((1 - x) * (1 - x)) + RESIDUAL"  # the map join compiles


# -------------------------------------- helpers --------------------------------------
def degradation(residual: float) -> Map:
    """The map `(1 - residual) (1 - d)^2 + residual` of the damage to the factor of the stiffness, which `join` compiles."""
    return Map(DEGRADATION, RESIDUAL=residual)


def join(node: Simultaneous | Staggered, couplings: tuple[Coupling, ...]) -> Joined:
    """A solid and its damage as one member stepping in the kernels of `Fracture`.

    The node is `Simultaneous`, as the step degrades the stress by the damage it starts
    from and drives the damage by the energy of that stress. The couplings are the
    damage's `d` into the solid's `degradation` through `degradation(residual)` and the
    solid's `energy` into the damage's, unmapped; the kernels take no other.
    """
    solids = [m for m in node.items if isinstance(m, Elastodynamics)]
    damages = [m for m in node.items if isinstance(m, Damage)]
    if not (isinstance(node, Simultaneous) and len(solids) == len(damages) == 1):
        raise ValueError(
            f"a solid joins its damage in Simultaneous(solid, damage), not "
            f"{type(node).__name__} of {len(solids)} solids and {len(damages)} damages"
        )
    (solid,), (damage,) = solids, damages
    if damage.solid is not solid:
        raise ValueError("the damage lives in another solid than the node's")

    # the degradation of the stress and the energy driving the damage, the kernels' own
    into = {id(c.target): c for c in couplings}
    soften, drive = into.get(id(solid.degradation)), into.get(id(damage.energy))
    if soften is None or drive is None:
        raise ValueError(
            "the fracture kernels take the damage's d into the solid's degradation and "
            "the solid's energy into the damage, nothing else"
        )
    if soften.source is not damage.d or drive.source is not solid.energy:
        raise ValueError("the fracture kernels couple a solid and its own damage")
    if drive.map is not None:
        raise ValueError(f"the energy enters unmapped: {drive.map.expression}")
    m = soften.map
    if m is None or m.expression != DEGRADATION or set(m.constants) != {"RESIDUAL"}:
        raise ValueError("the fracture kernels degrade by degradation(residual)")

    # the kernels of both members' fields, the residual stiffness the map's
    if solid._lattice is not None:
        raise ValueError("a solid steps in one coupled problem")
    sim = Fracture(**solid._fields, **damage._fields, residual=m.constants["RESIDUAL"])
    lattice = _Lattice(solid.grid, sim, solid._state)
    solid._lattice = lattice
    return Joined(lattice, tuple(couplings))


class _Lattice(Member):
    """The fracture state stepped in place by the kernels of `sim`, the step alternating on its parity alone."""

    graphed = True

    def __init__(self, grid: Grid, sim: Fracture, state: cpt.NDArray) -> None:
        self.grid, self.sim, self.parity = grid, sim, 0
        self.S, self._step = define_simulation(sim, state, inplace=True)

    def advance(self) -> None:
        self._step(self.parity)
        self.parity ^= 1


# ---------------------------------------- members ------------------------------------
class Elastodynamics(Member):
    """The leapfrog of `rho u'' = div sigma` on the nodes of `grid`, `Fracture`'s staggered grid, from rest.

    Every node is a voxel centre of `grid` (a free axis keeps its outer layers as
    void, the faces pulled by `traction` over `rise`); the input `degradation` is the
    factor of its stiffness and the output `energy` its tensile energy density psi+,
    both coupled to its `Damage` inside the joined kernels alone. The fields as
    `Fracture` names them.
    """

    joiner = staticmethod(join)
    graphed = True

    def __init__(
        self,
        grid: Grid,
        *,
        threads: tuple[int, ...],
        precision: str = "float32",
        dt: float,
        density: float,
        young: float,
        poisson: float,
        split: bool = True,
        traction: tuple[tuple[float, float], ...] | None = None,
        rise: float = 0.0,
    ) -> None:
        self._fields = dict(
            Nx=grid.voxels,
            N=0,
            threads=threads,
            precision=precision,
            dx=grid.h,
            dt=dt,
            density=density,
            young=young,
            poisson=poisson,
            split=split,
            periodic=grid.periodic,
            traction=traction,
            rise=rise,
        )
        # the elastic fields checked by a Fracture of any crack
        sim = self._elastic = Fracture(**self._fields, toughness=1.0, length=1.0)
        self.grid, self._state, self._lattice = grid, at_rest(sim), None
        voxels = grid.voxels
        self.degradation = Input("degradation", Centres(), cp.ones(voxels, sim.dtype))
        self.energy = Output("energy", Centres(), cp.zeros(voxels, sim.dtype))

    @property
    def rayleigh(self) -> float:
        """The Rayleigh wave speed, the limit of a crack tip (`Fracture.rayleigh`)."""
        return self._elastic.rayleigh

    def read(self, output: Output) -> cpt.NDArray:
        raise ValueError("psi+ lives in the fracture kernels; Damage holds its history")

    def energies(self) -> cpt.NDArray:
        """(4,) float64 kinetic, elastic, crack energies and the work of the tractions (`energies`)."""
        lattice = self._stepping()
        S = lattice.S
        return energies(lattice.sim, S[lattice.parity], S[1 - lattice.parity])

    def _stepping(self) -> _Lattice:
        if self._lattice is None:
            raise ValueError("a solid and its damage step once joined in a problem")
        return self._lattice


class Damage(Member):
    """The damage of `solid`'s body, relaxing towards the crack of `model` driven by the history of the input `energy`.

    The output `d` is the damage of every node. `toughness`, `length`, `viscosity`,
    `sweeps` and `model` as `Fracture` names them; it steps joined with its solid.
    """

    joiner = staticmethod(join)
    graphed = True

    def __init__(
        self,
        solid: Elastodynamics,
        *,
        toughness: float,
        length: float,
        viscosity: float = 0.0,
        sweeps: int = 0,
        model: Callable[[float, float], Crack] = at2,
    ) -> None:
        if not isinstance(solid, Elastodynamics):
            raise ValueError(f"a damage lives in an Elastodynamics, not {solid}")
        self._fields = dict(
            toughness=toughness,
            length=length,
            viscosity=viscosity,
            sweeps=sweeps,
            model=model,
        )
        # every field checked by the Fracture it seeds its cracks with
        self._sim = Fracture(**solid._fields, **self._fields)
        self.solid, self.grid = solid, solid.grid
        voxels, dtype = solid.grid.voxels, self._sim.dtype
        self.energy = Input("energy", Centres(), cp.zeros(voxels, dtype))
        self.d = Output("d", Centres(), cp.zeros(voxels, dtype))

    def notch(
        self,
        start: npt.ArrayLike,
        end: npt.ArrayLike,
        *,
        width: float = 1.0,
        strength: float = 1e3,
        through: int | None = None,
    ) -> None:
        """Seed a crack in the history along a segment of nodes, before the first step (`notch`)."""
        notch(
            self._sim,
            self.solid._state,
            start,
            end,
            width=width,
            strength=strength,
            through=through,
        )

    def penny(
        self,
        center: npt.ArrayLike,
        radius: float,
        normal: npt.ArrayLike,
        *,
        width: float = 2.0,
        strength: float = 1e3,
    ) -> None:
        """Seed a disc-shaped crack in the history, 3D, before the first step (`penny`)."""
        penny(
            self._sim,
            self.solid._state,
            center,
            radius,
            normal,
            width=width,
            strength=strength,
        )

    def read(self, output: Output) -> cpt.NDArray:
        """The damage of the current state into `d`."""
        lattice = self.solid._stepping()
        cp.copyto(self.d.array, lattice.S[lattice.parity][..., -2])
        return self.d.array
