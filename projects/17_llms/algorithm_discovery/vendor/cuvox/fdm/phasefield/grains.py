"""Grain growth by curvature as rates: the multi-order-parameter Allen-Cahn model of Chen and Yang.

`grains` returns the `Rates` of the order parameters `eta0`, `eta1`, ..., which a `Model`
on a `Lattice` steps (`cuvox.fdm.members`): order parameter i is 1 inside the grains that
carry it and 0 elsewhere. A grain takes one order parameter, and grains that touch never
share one, so a few tens of them cover thousands of grains (`voronoi` colors them).
"""

import numpy as np

from ...core.backend import cp, cpt, ndi
from ..members import Model
from ..rates import Rates


# -------------------------------- discretization setup -------------------------------
def grains(
    dx: tuple[float, ...],
    dt: float,
    orders: int,
    *,
    mobility: float = 1.0,
    kappa: float = 4.0,
    gamma: float = 1.5,
    isotropic: bool = True,
) -> Rates:
    """Curvature-driven grain growth: `eta_i' = -L (eta_i^3 - eta_i + 2 gamma eta_i sum_{j != i} eta_j^2 - kappa lap(eta_i))`.

    A `gamma` of 3/2 makes the boundary energy independent of the inclination to first
    order. `isotropic` takes the 9- or 19-point `isolap` (the lattice needs
    `diagonals`), else the 5- or 7-point `lap`. Raises ValueError for fewer than two
    orders, an isotropic stencil on a spacing that differs between axes, or a `dt` past the
    explicit stability limit.
    """
    if orders < 2:
        raise ValueError(f"grains need at least two order parameters: {orders}")
    if isotropic and len(set(dx)) > 1:
        raise ValueError(f"the isotropic stencil needs a uniform spacing: {dx}")
    # the Laplacian's largest eigenvalue, and the well's curvature at a triple junction
    curvature = 2 + 4 * gamma
    limit = 2 / (mobility * (4 * kappa * sum(h**-2 for h in dx) + curvature))
    if not 0 < dt <= limit:
        raise ValueError(f"dt {dt} exceeds the explicit stability limit {limit:.3g}")

    # the squares summed once, then each order's rate from them
    names = tuple(f"eta{i}" for i in range(orders))
    laplacian = "isolap" if isotropic else "lap"
    squares = " + ".join(f"{e} * {e}" for e in names)
    body = [f"const rate_t squares = {squares}"]
    body += [
        f"d{e} = -MOBILITY * ({e} * ({e} * {e} - 1 + 2 * GAMMA * (squares - {e} * {e})) "
        f"- KAPPA * {laplacian}({e}))"
        for e in names
    ]
    constants = {"MOBILITY": mobility, "KAPPA": kappa, "GAMMA": gamma}
    return Rates(names, "; ".join(body), constants)


# -------------------------------------- helpers --------------------------------------
def _stack(polycrystal: Model) -> cpt.NDArray:
    """A view of the order parameters in the lattice's current state on the voxels, (*voxels, orders)."""
    lattice, names = polycrystal.lattice, polycrystal.rates.fields
    k = lattice.fields.index(names[0])
    return lattice.state[lattice.inside][..., k : k + len(names)]


def voronoi(
    polycrystal: Model, count: int, rng: np.random.Generator
) -> cpt.NDArray[cp.int32]:
    """Set the order parameters of `polycrystal` to `count` Voronoi grains around random points; the grain of every voxel, (*voxels).

    Grains that touch, corners included, get different order parameters, greedily from the
    most to the least connected one.
    """
    # every voxel to its nearest point, periodic axes wrapped
    grid = polycrystal.grid
    extent = grid.voxels
    points = rng.uniform(size=(count, grid.ndim)) * np.asarray(extent)
    axes = [cp.arange(n, dtype=polycrystal.lattice.dtype) for n in extent]
    grids = cp.meshgrid(*axes, indexing="ij", sparse=True)
    best = cp.full(extent, cp.inf, dtype=polycrystal.lattice.dtype)
    label = cp.zeros(extent, dtype=cp.int32)

    # the distance to each point, the nearest kept
    for k, point in enumerate(points):
        dist = 0
        for g, a, n, wrap in zip(grids, point, extent, grid.periodic):
            d = cp.abs(g - a)
            dist = dist + (cp.minimum(d, n - d) if wrap else d) ** 2
        closer = dist < best
        best = cp.where(closer, dist, best)
        label[closer] = k

    # grains that share a node, a face or a corner
    pairs = set()
    for offset in np.ndindex(*(3,) * grid.ndim):
        shift = np.array(offset) - 1
        if not shift.any():
            continue
        other = cp.roll(label, tuple(-shift), tuple(range(grid.ndim)))
        differ = label != other
        both = cp.stack([label[differ], other[differ]], 1)
        pairs |= set(map(tuple, cp.asnumpy(both).tolist()))
    neighbors = [set() for _ in range(count)]
    for i, j in pairs:
        neighbors[i].add(j)

    # greedy coloring, the most connected grain first
    stack = _stack(polycrystal)
    orders_ = stack.shape[-1]
    color = np.full(count, -1)
    for k in sorted(range(count), key=lambda k: -len(neighbors[k])):
        taken = {color[j] for j in neighbors[k]}
        color[k] = next((c for c in range(orders_) if c not in taken), -1)
        if color[k] < 0:
            raise ValueError(f"{count} grains need more than {orders_} orders")
    order = cp.asarray(color)[label]
    for k in range(orders_):
        stack[..., k] = order == k
    return label


def orders(polycrystal: Model) -> cpt.NDArray[cp.int32]:
    """The order parameter that is largest at each voxel, (*voxels)."""
    return _stack(polycrystal).argmax(axis=-1).astype(cp.int32)


def grain_count(polycrystal: Model) -> int:
    """The number of connected regions where an order parameter exceeds one half.

    A grain cut by a periodic face counts once per piece.
    """
    stack = _stack(polycrystal)
    return sum(ndi.label(stack[..., k] > 0.5)[1] for k in range(stack.shape[-1]))


def energy(polycrystal: Model) -> float:
    """The free energy per voxel of `grains`' constants, the gradient taken as forward differences.

    That is the energy the five-point Laplacian is the gradient flow of, and it is
    proportional to the boundary length per area, so a mean grain size goes as its inverse.
    """
    kappa, gamma = (polycrystal.rates.constants[k] for k in ("KAPPA", "GAMMA"))
    grid = polycrystal.grid
    eta = _stack(polycrystal)
    eta2 = eta**2
    squares = eta2.sum(axis=-1)
    overlap = gamma * ((squares**2 - (eta2**2).sum(axis=-1)) / 2)
    local = (eta2**2 / 4 - eta2 / 2).sum(axis=-1) + 0.25 + overlap

    # forward differences, none across a closed face
    gradient = 0
    for d in range(grid.ndim):
        step = cp.roll(eta, -1, d) - eta
        if not grid.periodic[d]:
            step = step[(slice(None),) * d + (slice(-1),)]
        gradient = gradient + (step**2).sum() / grid.h**2
    return float((local.sum() + kappa / 2 * gradient) / squares.size)
