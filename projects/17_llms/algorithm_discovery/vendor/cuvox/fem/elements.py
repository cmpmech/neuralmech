import itertools
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt


# -------------------------------------- physics --------------------------------------
class Material(NamedTuple):
    """The physics of a unit coefficient: B of `kinematics` and the flux C B of `nf` fields per node."""

    nf: int  # components per node: ndim (displacement) or 1 (a scalar field)
    kinematics: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]  # B
    C: tuple[tuple[float, ...], ...]  # (rows of B,)^2


class Law(NamedTuple):
    """A nonlinear pointwise law of a unit coefficient: the energy density W(G) of the gradient G = grad u (nf, ndim), its stress dW/dG and their linearization, CUDA device functions compiled into the voxel kernels (`kernels/laws`); with `state` > 0 also of the committed history of each Gauss point, which only `law_commit` advances."""

    ndim: int
    source: (
        str  # .cuh of law_stress and law_increment: a path, or a file of kernels/laws
    )
    constants: tuple[tuple[str, float], ...]  # (name, value) defined before it
    linear: Material  # the law at G = 0, of the preconditioner
    state: int = 0  # history values per Gauss point, 0 for a law without history


# ------------------------------------- kinematics ------------------------------------
def gradient_matrix(gradients: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """B of one scalar field, (ndim, nodes), from the (nodes, ndim) shape function gradients."""
    return gradients.T.copy()


def strain_matrix(gradients: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Voigt strain-displacement matrix from the (nodes, ndim) shape function gradients."""
    nodes, ndim = gradients.shape
    pairs = [(d, d) for d in range(ndim)]
    pairs += [(0, 1)] if ndim == 2 else [(1, 2), (0, 2), (0, 1)]
    B = np.zeros((len(pairs), ndim * nodes))
    for row, (a, b) in enumerate(pairs):
        B[row, a::ndim] += gradients[:, b]
        if a != b:
            B[row, b::ndim] += gradients[:, a]
    return B


class OffAxis(NamedTuple):
    """The off-axis element's B: 3 displacement components on a 2D grid (x, y), nothing varying along the direction (cos, 0, sin) of an angle to x, so d/dz = -cot(angle) d/dx; at pi / 2 generalized plane strain."""

    cot: float  # cot of the angle between the invariant direction and x

    def __call__(self, gradients: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The Voigt strain-displacement matrix from the (nodes, 2) shape function gradients."""
        return strain_matrix(np.c_[gradients, -self.cot * gradients[:, 0]])


def gradient_flux(material: Material, ndim: int) -> npt.NDArray[np.float64]:
    """The flux of a unit coefficient from the field gradients, (nf ndim)^2: field f along axis d at f * ndim + d."""
    B = np.asarray(material.kinematics(np.eye(ndim)))  # node d's dof f at d * nf + f
    S = B.reshape(len(B), ndim, material.nf).transpose(0, 2, 1).reshape(len(B), -1)
    return S.T @ np.array(material.C) @ S


# -------------------------------------- element --------------------------------------
def corners(ndim: int) -> npt.NDArray[np.int64]:
    """(2**ndim, ndim) corner offsets of an element, axis 0 the most significant bit."""
    return np.array(list(itertools.product((0, 1), repeat=ndim)))


class Basis(NamedTuple):
    """The 1D Lagrange basis of a degree-p element on [0, 1] at its p + 1 Gauss points."""

    nodes: npt.NDArray[np.float64]  # (p + 1) Gauss-Lobatto-Legendre nodes
    weights: npt.NDArray[np.float64]  # (p + 1) Gauss weights
    values: npt.NDArray[np.float64]  # (points, nodes)
    derivatives: npt.NDArray[np.float64]  # (points, nodes)


def _lagrange(
    nodes: npt.NDArray[np.float64], points: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Values and derivatives of the Lagrange basis of `nodes` at `points`, each (points, nodes)."""
    n = nodes.size
    diff = points[:, None, None] - nodes[None, None, :]  # (point, node a, node b)
    span = nodes[:, None] - nodes[None, :] + np.eye(n)
    factors = np.where(np.eye(n, dtype=bool), 1.0, diff / span)
    values = np.prod(factors, axis=2)
    # their derivatives by the product rule, factor c differentiated
    derivatives = np.zeros_like(values)
    for c in range(n):
        rest = np.prod(np.delete(factors, c, axis=2), axis=2)
        derivatives += np.where(np.arange(n) != c, rest / span[:, c], 0.0)
    return values, derivatives


def basis(p: int) -> Basis:
    """The basis of degree `p` on Gauss-Lobatto-Legendre nodes, Gauss points exact for its stiffness."""
    inner = np.polynomial.legendre.Legendre.basis(p).deriv().roots().real
    nodes = (1 + np.concatenate([[-1.0], np.sort(inner), [1.0]])) / 2
    t, w = np.polynomial.legendre.leggauss(p + 1)
    points, weights = (1 + t) / 2, w / 2
    return Basis(nodes, weights, *_lagrange(nodes, points))


class Shapes(NamedTuple):
    """The tensor-product shape functions of an element's nodes at one point (`shape_functions`)."""

    values: npt.NDArray[np.float64]  # (nodes,)
    gradients: npt.NDArray[np.float64]  # (nodes, ndim), of a unit element


def shape_functions(
    a: npt.NDArray[np.int64],
    phi: npt.NDArray[np.float64],
    dphi: npt.NDArray[np.float64],
) -> Shapes:
    """The tensor-product shape functions of the nodes `a` at one point, from the 1D basis there.

    Args:
        a: (nodes, ndim) node indices per axis.
        phi: (ndim, 1D nodes) the 1D basis along each axis at the point's coordinate.
        dphi: (ndim, 1D nodes) its derivatives.
    """
    ndim = a.shape[1]
    factors = np.stack([phi[d, a[:, d]] for d in range(ndim)], axis=1)
    gradients = np.empty_like(factors)
    for d in range(ndim):
        others = np.prod(np.delete(factors, d, axis=1), axis=1)
        gradients[:, d] = dphi[d, a[:, d]] * others
    return Shapes(factors.prod(axis=1), gradients)


def centre_gradients(ndim: int, p: int) -> npt.NDArray[np.float64]:
    """Gradients of the degree-`p` shape functions at the centre of a unit voxel, (nodes, ndim), nodes as in `stiffness`."""
    phi, dphi = _lagrange(basis(p).nodes, np.full(ndim, 0.5))
    a = np.array(list(itertools.product(range(p + 1), repeat=ndim)))
    return shape_functions(a, phi, dphi).gradients


def interpolation(p: int, q: int) -> npt.NDArray[np.float64]:
    """The degree-`q` basis at the nodes of degree `p` (GLL), node a and basis b at [a, b]."""
    return _lagrange(basis(q).nodes, basis(p).nodes)[0]


def stiffness(ndim: int, material: Material, p: int) -> npt.NDArray[np.float64]:
    """Stiffness of a unit cube element of degree `p` and unit coefficient, h^(ndim - 2) for edge h.

    Rows and columns are nf * node + component, (p + 1)^ndim nodes with axis 0 slowest
    (at p = 1 the corners as in `corners`).
    """
    b = basis(p)
    a = np.array(list(itertools.product(range(p + 1), repeat=ndim)))
    C, nf = np.array(material.C), material.nf
    # the sum of B^T C B over the Gauss points q, weighted
    K = np.zeros((nf * len(a),) * 2)
    for q in itertools.product(range(p + 1), repeat=ndim):
        shapes = shape_functions(a, b.values[list(q)], b.derivatives[list(q)])
        B = material.kinematics(shapes.gradients)
        K += B.T @ C @ B * np.prod(b.weights[list(q)])
    return K


def mass(ndim: int, p: int) -> npt.NDArray[np.float64]:
    """Consistent mass of one field on a unit cube element of degree `p`, h^ndim for edge h; nodes as in `stiffness`."""
    b = basis(p)
    M = M1 = b.values.T @ (b.weights[:, None] * b.values)
    for _ in range(ndim - 1):
        M = np.kron(M, M1)  # axis 0 slowest
    return M


def jacobi_bound(K: npt.NDArray[np.float64]) -> float:
    """Largest eigenvalue of diag(K)^-1 K, a bound for D^-1 A of any assembly of K."""
    d = 1 / np.sqrt(K.diagonal())
    return float(np.linalg.eigvalsh(d[:, None] * K * d).max())


def voxel_bound(K: npt.NDArray[np.float64]) -> float:
    """Largest eigenvalue of K over its largest diagonal entry, a bound for D^-1 A of any assembly of K, D that entry times the coefficients at a node (the voxel level's diagonal)."""
    return float(np.linalg.eigvalsh(K).max() / K.diagonal().max())
