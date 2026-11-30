import math

import numpy as np
from scipy import special


def network(inst, x):
    """u and its gradient (N, m, dim) at the points x (N, dim), forward-mode."""
    dim = x.shape[1]
    if dim == 2:
        z = 2 * math.pi * x @ inst["B"]
        dz = 2 * math.pi * inst["B"][None, :, :]
        h = np.concatenate([np.sin(z), np.cos(z)], 1)
        dh = np.concatenate([np.cos(z)[:, None, :] * dz, -np.sin(z)[:, None, :] * dz], 2)
    else:
        h, dh = x, np.ones((len(x), 1, 1))
    layers = inst["layers"]
    for k in range(layers):
        a, da = h @ inst[f"W{k}"].T + inst[f"b{k}"], dh @ inst[f"W{k}"].T
        if k == layers - 1:
            h, dh = a, da
        elif inst["activation"] == "tanh":
            h = np.tanh(a)
            dh = (1 - h**2)[:, None, :] * da
        elif inst["activation"] == "sin":
            h, dh = np.sin(a), np.cos(a)[:, None, :] * da
        else:
            cdf = 0.5 * (1 + special.erf(a / math.sqrt(2)))
            pdf = np.exp(-0.5 * a**2) / math.sqrt(2 * math.pi)
            h, dh = a * cdf, (cdf + a * pdf)[:, None, :] * da
    return h, dh


def density(inst, x):
    """strain energy density divided by the modulus (2D) or with EA (1D)."""
    h, dh = network(inst, x)
    if x.shape[1] == 1:
        du = h[:, 0] + x[:, 0] * dh[:, 0, 0]
        return 0.5 * (np.cos(2 * math.pi * x[:, 0]) + 3) / 4 * du**2
    grad = x[:, 0, None, None] * dh.transpose(0, 2, 1)
    grad[:, :, 0] += h
    nu = inst["nu"]
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    exx, eyy, exy = grad[:, 0, 0], grad[:, 1, 1], 0.5 * (grad[:, 0, 1] + grad[:, 1, 0])
    return 0.5 * lam * (exx + eyy) ** 2 + mu * (exx**2 + eyy**2 + 2 * exy**2)


def moments(b, n):
    """M[k, q]: integral over [k, k+1] of the Lagrange polynomial on the n Gauss nodes of [0, b]."""
    nodes = b * (np.polynomial.legendre.leggauss(n)[0] + 1) / 2
    g, w = np.polynomial.legendre.leggauss(n)
    t = (np.arange(b)[:, None] + (g + 1) / 2).ravel()
    L = np.ones((len(t), n))
    for q in range(n):
        for r in range(n):
            if r != q:
                L[:, q] *= (t - nodes[r]) / (nodes[q] - nodes[r])
    return (L * np.tile(w / 2, b)[:, None]).reshape(b, n, n).sum(1), nodes


def cells(inst, corners, size, n):
    """integrals of E w over square cells (pixel units) of one size, Gauss order n per axis."""
    R = inst["E"].shape[0]
    M, nodes = moments(max(int(size), 1), n)
    if size < 1:
        M, nodes = M * size, nodes * size
    x = (corners[:, None, None, :] + np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1)[None]) / R
    x = x.reshape(-1, 2)
    w = np.concatenate([density(inst, x[i : i + 2**16]) for i in range(0, len(x), 2**16)])
    w = w.reshape(len(corners), n, n)
    pixel = M @ w @ M.T  # (K, b, b) integrals over the pixels of each cell
    b = pixel.shape[1]
    i = np.floor(corners[:, 0])[:, None, None].astype(int) + np.arange(b)[None, :, None]
    j = np.floor(corners[:, 1])[:, None, None].astype(int) + np.arange(b)[None, None, :]
    return (inst["E"][i, j] * pixel).sum((1, 2)) / R**2


def solve2d(inst, tol):
    R = inst["E"].shape[0]
    size = float(min(R, 16))
    corners = np.stack(np.meshgrid(*[np.arange(0, R, size)] * 2, indexing="ij"), -1).reshape(-1, 2)
    total, scale, n = 0.0, None, 8
    while len(corners):
        coarse, fine = cells(inst, corners, size, n), cells(inst, corners, size, n + 4)
        scale = scale or abs(fine.sum())
        ok = np.abs(fine - coarse) <= 0.1 * tol * scale * (size / R) ** 2
        total += fine[ok].sum()
        half = size / 2
        corners = (corners[~ok][:, None, :] + half * np.array([[0, 0], [0, 1], [1, 0], [1, 1]])[None]).reshape(-1, 2)
        size = half
    return total


def solve1d(inst, tol):
    g, w = np.polynomial.legendre.leggauss(10)
    a, h = np.linspace(0, 1, 32, endpoint=False), np.full(32, 1 / 32)
    total, scale = 0.0, None
    while len(a):
        x = (a[:, None] + h[:, None] * np.concatenate([(g + 1) / 4, 0.5 + (g + 1) / 4])[None]).ravel()
        f = density(inst, x[:, None]).reshape(len(a), 2, -1)
        halves = (f * (w / 2)[None, None]).sum(2) * h[:, None] / 2
        xw = (a[:, None] + h[:, None] * (g + 1) / 2).ravel()
        whole = (density(inst, xw[:, None]).reshape(len(a), -1) * (w / 2)[None]).sum(1) * h
        fine = halves.sum(1)
        scale = scale or abs(fine.sum())
        ok = np.abs(fine - whole) <= 0.1 * tol * scale * h
        total += fine[ok].sum()
        a = np.concatenate([a[~ok], a[~ok] + h[~ok] / 2])
        h = np.concatenate([h[~ok], h[~ok]]) / 2
    return total


def solve(inst, tol):
    """adaptive quadrature; in 2D the pixel modulus is factored out of the smooth integrand."""
    return float(solve2d(inst, tol) if inst["dim"] == 2 else solve1d(inst, tol))
