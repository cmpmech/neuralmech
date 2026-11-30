"""The finite-volume members of a coupled problem (`cuvox.core.coupling`): a conservation law and a crowd.

Each steps the caller's arrays in place by the closures of its module, which only launch
kernels, so both are `graphed`. The arrays count a ring of cells around the voxels of the
member's grid, their boundary (walls, held and outflow cells, exits), so a port at the
voxel centres is the interior of its array, read as a view. Neither takes an input: the
kernels have no source term.
"""

from ..core.backend import cp, cpt
from ..core.coupling import Member, Output
from ..core.grid import Centres, Grid
from . import crowd
from .conservation import Law, define_heun
from .eikonal import converge, define_relaxation


# ------------------------------------ conservation -----------------------------------
class Conservation(Member):
    """A conservation law stepped by `define_heun`: the output `U`, the states of the cells off the edge of `cells`.

    The cells off the edge are the voxels of `grid`, Grid((nx - 2, ny - 2), h), at their
    centres (i + 1/2) h; the edge is their boundary (walls, held and outflow cells). `U`,
    (components, nx, ny), is stepped in place; the output reads (components, nx - 2, ny - 2)
    of it, a view. `law`, `U`, `cells`, `h` and `dt` as in `define_heun`.
    """

    graphed = True

    def __init__(
        self,
        law: Law,
        U: cpt.NDArray,
        cells: cpt.NDArray[cp.uint8],
        *,
        h: float,
        dt: float,
    ) -> None:
        self.grid = Grid(tuple(n - 2 for n in cells.shape), h)
        self._step = define_heun(law, U, cells, h=h, dt=dt)
        self.U = Output("U", Centres(), None)
        self._inside = U[:, 1:-1, 1:-1]

    def advance(self) -> None:
        """An SSP-RK2 step of `U`."""
        self._step(0)

    def read(self, output: Output) -> cpt.NDArray:
        """The states off the edge, a view of `U`."""
        return self._inside


# ---------------------------------------- crowd --------------------------------------
class Crowd(Member):
    """Hughes' crowd (`cuvox.fvm.crowd`) stepped as hughes2D steps it: outputs the density `rho` and the walking time `phi` off the edge.

    A step: the slowness of the smoothed density, `sweeps` relaxations of `phi` at every cell
    off the edge, the walking direction `d`, a Heun step of `rho`. The cells off the edge are
    the voxels of `grid`, Grid((nx - 2, ny - 2), h); walls are the cells neither room nor exit.
    `d`, (2, nx, ny), keeps the directions of the last step, as `crowd.rate` takes them.

    Args:
        rho: (nx, ny) float64 density, stepped in place.
        phi: (nx, ny) float64 walking time, 0 at the exits, relaxed in place.
        room: (nx, ny) cells the crowd walks in, off the edge.
        exits: (nx, ny) cells on the edge, off its corners, where the crowd leaves.
        h: the cell size.
        dt: the time step.
        width: the standard deviation of the Gaussian smoothing the density.
        least: the least walking speed in the slowness.
        sweeps: relaxations of `phi` a step, even, so they end in `phi`.
    """

    graphed = True

    def __init__(
        self,
        rho: cpt.NDArray,
        phi: cpt.NDArray,
        room: cpt.NDArray[cp.bool_],
        exits: cpt.NDArray[cp.bool_],
        *,
        h: float,
        dt: float,
        width: float,
        least: float,
        sweeps: int,
    ) -> None:
        if not (isinstance(sweeps, int) and sweeps >= 2 and sweeps % 2 == 0):
            raise ValueError(f"sweeps must be even and positive, not {sweeps}")
        self.grid = Grid(tuple(n - 2 for n in rho.shape), h)

        # the closures on their buffers: h times the slowness, the walking directions
        f = cp.empty_like(rho)
        self.d = cp.zeros((2, *rho.shape))  # the directions of the last step
        interior = cp.zeros(rho.shape, cp.bool_)
        interior[1:-1, 1:-1] = True
        self._slowness = crowd.define_slowness(
            rho, room, f, h=h, width=width, least=least
        )
        self._relax = define_relaxation(phi, f, interior)
        self._direction = crowd.define_direction(phi, room, exits, self.d)
        wall = ~(room | exits)
        self._density_step = crowd.define_density_step(
            rho, self.d, wall, room, h=h, dt=dt
        )
        self._phi, self._sweeps = phi, sweeps

        # the ports, views off the edge
        self.rho = Output("rho", Centres(), None)
        self.phi = Output("phi", Centres(), None)
        self._rho_inside, self._phi_inside = rho[1:-1, 1:-1], phi[1:-1, 1:-1]

    def advance(self) -> None:
        """The slowness, the relaxations of `phi`, the direction, a Heun step of `rho`."""
        self._slowness()
        for k in range(self._sweeps):
            self._relax(k)
        self._direction()
        self._density_step(0)

    def read(self, output: Output) -> cpt.NDArray:
        """The density or the walking time off the edge, a view."""
        return self._phi_inside if output is self.phi else self._rho_inside

    def converge(self, *, limit: int) -> int:
        """`phi` converged at the current density, in batches of `sweeps`, at most `limit` sweeps (`eikonal.converge`); the sweeps run."""
        self._slowness()
        return converge(self._relax, self._phi, batch=self._sweeps, limit=limit)
