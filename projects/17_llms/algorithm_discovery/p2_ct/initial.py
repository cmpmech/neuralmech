import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


# EVOLVE-BLOCK-START
P = 3  # polynomial degree per pixel
NODES = np.array([0.0, 0.5 - 0.5 / math.sqrt(5), 0.5 + 0.5 / math.sqrt(5), 1.0])  # Gauss-Lobatto


def lagrange(x):
    """values and derivatives of the 1D Lagrange basis on NODES at the points x."""
    n = len(NODES)
    values, derivatives = np.ones((len(x), n)), np.zeros((len(x), n))
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            values[:, i] *= (x - NODES[j]) / (NODES[i] - NODES[j])
            term = np.ones(len(x)) / (NODES[i] - NODES[j])
            for k in range(n):
                if k not in (i, j):
                    term *= (x - NODES[k]) / (NODES[i] - NODES[k])
            derivatives[:, i] += term
    return values, derivatives


def element_stiffness(nu):
    """stiffness of a unit-modulus square element in plane strain, dofs (node, component)."""
    g, w = np.polynomial.legendre.leggauss(P + 1)
    g, w = (g + 1) / 2, w / 2
    N, dN = lagrange(g)
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    D = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    n = P + 1
    K = np.zeros((2 * n * n, 2 * n * n))
    for a in range(n):
        for b in range(n):
            dx = np.outer(dN[a], N[b]).ravel()  # d/dx of all nodes (i, j) at point (a, b)
            dy = np.outer(N[a], dN[b]).ravel()
            B = np.zeros((3, 2 * n * n))
            B[0, 0::2], B[1, 1::2] = dx, dy
            B[2, 0::2], B[2, 1::2] = dy, dx
            K += w[a] * w[b] * B.T @ D @ B
    return K


def assemble(E, nu):
    """global stiffness on all (P R + 1)^2 nodes, dof 2 node + component, node = i M + j."""
    R = E.shape[0]
    M = P * R + 1
    n = P + 1
    Ke = element_stiffness(nu)
    ex, ey = np.meshgrid(np.arange(R), np.arange(R), indexing="ij")
    local = (P * ex.ravel()[:, None, None] + np.arange(n)[None, :, None]) * M + (
        P * ey.ravel()[:, None, None] + np.arange(n)[None, None, :]
    )
    dofs = (2 * local.reshape(R * R, -1)[:, :, None] + np.arange(2)).reshape(R * R, -1)
    rows = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
    cols = np.tile(dofs, dofs.shape[1]).ravel()
    values = (E.ravel()[:, None, None] * Ke[None]).ravel()
    return sp.coo_matrix((values, (rows, cols)), shape=(2 * M * M, 2 * M * M)).tocsr()


def periodic_map(R):
    """sparse map from the periodic dofs (node M - 1 is node 0 per axis) to all dofs."""
    M, Mp = P * R + 1, P * R
    i, j = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    node = ((i % Mp) * Mp + (j % Mp)).ravel()
    full = np.arange(2 * M * M)
    reduced = (2 * node[:, None] + np.arange(2)).ravel()
    return sp.csr_matrix((np.ones(len(full)), (full, reduced)), shape=(2 * M * M, 2 * Mp * Mp))


def affine(R, strain):
    """nodal displacements of the macroscopic strain [e11, e22, gamma12] on all nodes."""
    coords = np.concatenate([np.arange(R)[:, None] + NODES[None, :-1], [[R]]], axis=None) / R
    x, y = np.meshgrid(coords, coords, indexing="ij")
    e11, e22, g12 = strain
    u = np.stack([e11 * x + 0.5 * g12 * y, 0.5 * g12 * x + e22 * y], -1)
    return u.ravel()


def solve(inst, tol):
    """effective plane strain stiffness [[C11, C12, C16], ...] of the periodic cell, Voigt
    notation with engineering shear, from the three unit macroscopic strains."""
    E, nu = inst["E"], inst["nu"]
    R = E.shape[0]
    K = assemble(E, nu)
    T = periodic_map(R)
    Kr = (T.T @ K @ T).tocsc()
    free = np.arange(2, Kr.shape[0])  # the first node is held, removing the rigid translations
    lu = splu(Kr[free][:, free].tocsc())
    U = []
    for strain in np.eye(3):
        ua = affine(R, strain)
        fluctuation = np.zeros(Kr.shape[0])
        fluctuation[free] = lu.solve(-(T.T @ (K @ ua))[free])
        U.append(ua + T @ fluctuation)
    U = np.stack(U, 1)
    return U.T @ (K @ U)


# EVOLVE-BLOCK-END
