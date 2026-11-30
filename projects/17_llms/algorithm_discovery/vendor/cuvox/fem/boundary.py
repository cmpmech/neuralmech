"""Conditions on the faces of the voxel box, loads inside it, and absorbing layers behind them.

A face is `2 * axis + side` (side 0 low, 1 high). A boundary gives each axis one entry for
both sides or a `(low, high)` pair, each side `None` (natural: traction free, insulated,
sound hard), a marker or a tuple of markers; `assemble` turns it into the arrays the models
take, which also hold fixed nodes off the faces (a CT mask). A layer is no marker: `sponge`.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from .elements import basis
from .space import Space


# ------------------------------------- conditions ------------------------------------
@dataclass(frozen=True)
class Dirichlet:
    """The field held at `value` on the face, on `components` (all if empty), on the face
    nodes inside `box` (per axis a (low, high) coordinate range, None for all) if given."""

    value: float = 0.0
    components: tuple[int, ...] = ()
    box: tuple[tuple[float, float] | None, ...] | None = None


@dataclass(frozen=True)
class Neumann:
    """The flux (C B u) n through the solid voxels of the face, one value per component:
    the traction in elasticity, k du/dn (the heat flowing in) in conduction."""

    flux: tuple[float, ...]


@dataclass(frozen=True)
class Robin:
    """A flux alpha (value - u) through the solid voxels of the face, on `components` (all if
    empty): an elastic foundation in elasticity, convection to `value` in conduction."""

    alpha: float
    value: float = 0.0
    components: tuple[int, ...] = ()


_MARKERS = (Dirichlet, Neumann, Robin)


class Boundary(NamedTuple):
    """The arrays of a boundary, as the models and their `solve` take them."""

    fixed: cpt.NDArray  # (nf, nodes per axis) bool, the Dirichlet dofs
    prescribed: cpt.NDArray  # (nf, nodes per axis) float32, the values held at them
    load: cpt.NDArray  # (nf, nodes per axis) float32, the nodal loads of the fluxes
    robin: cpt.NDArray | None  # (nf, nodes per axis) float32, alpha times the weights


# -------------------------------------- helpers --------------------------------------
def _canonical(boundary: object, ndim: int) -> tuple[tuple[tuple, tuple], ...]:
    """((low, high),) per axis, each side a tuple of markers; a single marker on every face."""
    if boundary is None or isinstance(boundary, _MARKERS):
        boundary = (boundary,) * ndim
    if len(boundary) != ndim:
        raise ValueError(f"boundary needs {ndim} axis entries, got {boundary}")

    # per axis a (low, high) pair, or one entry for both sides
    pairs = []
    for axis in boundary:
        pair = axis if isinstance(axis, Sequence) and len(axis) == 2 else (axis, axis)
        sides = []
        for side in pair:
            side = () if side is None else side
            side = (side,) if isinstance(side, _MARKERS) else tuple(side)
            if not all(isinstance(m, _MARKERS) for m in side):
                raise ValueError(
                    f"a face holds Dirichlet, Neumann or Robin, got {side}"
                )
            sides.append(side)
        pairs.append(tuple(sides))
    return tuple(pairs)


def face_weights(
    solid: npt.ArrayLike, axis: int, side: int, degree: int = 1, h: float = 1.0
) -> npt.NDArray[np.float64]:
    """The integral of every face node's shape function over the solid voxels of the face `axis`, `side`.

    Args:
        solid: (voxels per axis) booleans, the voxels with material.
        axis: the axis normal to the face.
        side: 0 low, 1 high.
        degree: element degree p of a voxel.
        h: voxel edge length.

    Returns:
        (nodes per axis of the face) the weights, p * voxels + 1 per axis.
    """
    face = np.asarray(cp.asnumpy(solid)).take(-1 if side else 0, axis=axis)
    return _node_integrals(face.astype(np.float64), degree, h)


def _node_integrals(values, degree: int, h: float):
    """The integral of every node's shape function times `values`, one per voxel, numpy or cupy in their dtype."""
    xp = cp.get_array_module(values)
    p = degree
    w = basis(p).weights @ basis(p).values  # per node of a unit element edge
    out = xp.zeros([p * n + 1 for n in values.shape], values.dtype)
    for a in itertools.product(range(p + 1), repeat=values.ndim):
        nodes = tuple(slice(o, o + p * n, p) for o, n in zip(a, values.shape))
        out[nodes] += values * float(math.prod(w[list(a)]))
    return out * h**values.ndim


def _box_nodes(
    box: tuple, voxels: tuple[int, ...], axis: int, side: int, p: int, h: float
):
    """Index of the face `axis`, `side` nodes inside `box`, on degree-p voxels of edge `h`."""
    if len(box) != len(voxels):
        raise ValueError(f"a box needs one (low, high) per axis, got {box}")
    gll, inside = basis(p).nodes, []
    for n, extent in zip(voxels, box):
        k, tol = np.arange(p * n + 1), 1e-9 * n * h
        x, (lo, hi) = h * (k // p + gll[k % p]), extent or (-np.inf, np.inf)
        inside.append(np.flatnonzero((x >= lo - tol) & (x <= hi + tol)))
    inside[axis] = np.intersect1d(inside[axis], [side * p * voxels[axis]])
    if any(i.size == 0 for i in inside):
        raise ValueError(f"box {box} holds no node of face {2 * axis + side}")
    return np.ix_(*inside)


# ------------------------------------- assembly --------------------------------------
def assemble(boundary: object, solid: npt.ArrayLike, space: Space) -> Boundary:
    """The fixed dofs, prescribed values, nodal loads and Robin coefficients of the face markers of `boundary`, each `space.shape`.

    Args:
        boundary: markers per face (module docstring), None for natural faces only.
        solid: (voxels per axis) booleans, the voxels with material; fluxes act on these.
        space: the grid, element degree and components per node of the model.
    """
    solid = cp.asnumpy(solid)
    if solid.dtype != np.bool_:
        raise ValueError(f"solid must be booleans, got {solid.dtype}")
    if solid.shape != space.grid.voxels:
        raise ValueError(f"solid has shape {solid.shape}, expected {space.grid.voxels}")

    # every marker into the arrays, in order: a later value wins on shared nodes
    p, nf, h = space.degree, space.nf, space.grid.h
    shape = space.nodes
    fixed = np.zeros((nf, *shape), bool)
    prescribed, load, robin = np.zeros((nf, *shape)), np.zeros((nf, *shape)), None
    for d, pair in enumerate(_canonical(boundary, solid.ndim)):
        for side, markers in enumerate(pair):
            face = (slice(None),) * d + (-side,)
            for m in markers:
                # a flux: the weights of the solid face voxels, per component
                if isinstance(m, Neumann):
                    flux = np.atleast_1d(np.asarray(m.flux, np.float64))
                    if flux.shape != (nf,):
                        raise ValueError(f"flux needs {nf} values, got {m.flux}")
                    weights = face_weights(solid, d, side, p, h)
                    for f in range(nf):
                        load[(f, *face)] += flux[f] * weights
                    continue
                components = m.components or tuple(range(nf))
                if not all(c in range(nf) for c in components):
                    raise ValueError(f"components lie in [0, {nf}), got {components}")

                # alpha (value - u): a diagonal and a load on the solid face voxels
                if isinstance(m, Robin):
                    if not m.alpha >= 0:
                        raise ValueError(f"alpha must be >= 0, got {m.alpha}")
                    robin = np.zeros((nf, *shape)) if robin is None else robin
                    weights = m.alpha * face_weights(solid, d, side, p, h)
                    for c in components:
                        robin[(c, *face)] += weights
                        load[(c, *face)] += m.value * weights
                    continue

                # a held value: its components on the face, or on its box
                nodes = (
                    face
                    if m.box is None
                    else _box_nodes(m.box, solid.shape, d, side, p, h)
                )
                for c in components:
                    fixed[c][nodes] = True
                    prescribed[c][nodes] = m.value
    robin = None if robin is None else cp.asarray(robin, cp.float32)
    return Boundary(
        cp.asarray(fixed),
        cp.asarray(prescribed, cp.float32),
        cp.asarray(load, cp.float32),
        robin,
    )


# --------------------------------------- loads ---------------------------------------
def body_load(space: Space, source: npt.ArrayLike) -> cpt.NDArray:
    """The nodal loads of a source constant on each voxel: every shape function's integral times it, `space.shape` in the dtype of `source`.

    Args:
        space: the grid, element degree and components per node of the model.
        source: (nf, voxels per axis) floats, the source per component and voxel, 0 in void.
    """
    source = cp.asarray(source)
    if source.shape != (space.nf, *space.grid.voxels):
        raise ValueError(
            f"source has shape {source.shape}, expected {(space.nf, *space.grid.voxels)}"
        )
    if source.dtype.kind != "f":
        raise ValueError(f"source must be floats, got {source.dtype}")
    return cp.stack([_node_integrals(s, space.degree, space.grid.h) for s in source])


# --------------------------------------- layers --------------------------------------
def sponge(
    shape: tuple[int, ...],
    h: float,
    width: float,
    peak: float,
    faces: Sequence[int] | None = None,
) -> cpt.NDArray:
    """Damping gamma per voxel, `peak` at the lined faces, falling quadratically to 0 at `width` inside.

    Args:
        shape: voxels per axis.
        h: voxel edge length.
        width: layer depth, in the units of `h`.
        peak: gamma at the faces.
        faces: the `2 * axis + side` codes to line, None for every face.
    """
    faces = range(2 * len(shape)) if faces is None else faces
    if not all(f in range(2 * len(shape)) for f in faces):
        raise ValueError(f"faces lie in [0, {2 * len(shape)}), got {faces}")
    if not (width > 0 and peak >= 0):
        raise ValueError(f"width must be > 0 and peak >= 0, got {width}, {peak}")

    # the distance of the voxel centres to the nearest lined face
    distance = cp.full(shape, cp.inf, cp.float32)
    for d, n in enumerate(shape):
        x = ((cp.arange(n, dtype=cp.float32) + 0.5) * h).reshape(
            (-1,) + (1,) * (len(shape) - d - 1)
        )
        for side in (0, 1):
            if 2 * d + side in faces:
                distance = cp.minimum(distance, n * h - x if side else x)
    depth = cp.maximum(width - distance, 0)
    return peak * (depth / width) ** 2


def pml(
    shape: tuple[int, ...],
    h: float,
    width: float,
    strength: float,
    faces: Sequence[int] | None = None,
) -> cpt.NDArray:
    """Complex coordinate stretch s_d = 1 + i strength (depth_d / width)^2 per voxel of a perfectly matched layer, 1 outside it (`Helmholtz(stretch=)`).

    Args:
        shape: voxels per axis.
        h: voxel edge length.
        width: layer depth, in the units of `h`.
        strength: the imaginary part at the lined faces, dimensionless: 1 to 1.5 for a
            layer of 1 wavelength (stronger stretching costs iterations, 2 breaks down in 3D).
        faces: the `2 * axis + side` codes to line, None for every face.

    Returns:
        (ndim, voxels per axis) complex64, depth_d the depth of a voxel centre into the
        layer along axis d.
    """
    faces = range(2 * len(shape)) if faces is None else faces
    if not all(f in range(2 * len(shape)) for f in faces):
        raise ValueError(f"faces lie in [0, {2 * len(shape)}), got {faces}")
    if not (width > 0 and strength >= 0):
        raise ValueError(
            f"width must be > 0 and strength >= 0, got {width}, {strength}"
        )

    # per axis the depth into its lined faces, the stretch across the other axes alike
    s = cp.ones((len(shape), *shape), cp.complex64)
    for d, n in enumerate(shape):
        x = (cp.arange(n, dtype=cp.float32) + 0.5) * h
        depth = cp.zeros(n, cp.float32)
        for side in (0, 1):
            if 2 * d + side in faces:
                depth = cp.maximum(depth, width - (n * h - x if side else x))
        ramp = 1 + 1j * strength * (cp.maximum(depth, 0) / width) ** 2
        s[d] = ramp.reshape((-1,) + (1,) * (len(shape) - d - 1))
    return s
