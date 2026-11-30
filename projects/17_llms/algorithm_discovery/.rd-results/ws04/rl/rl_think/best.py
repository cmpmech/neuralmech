import math

import numpy as np
from scipy import special


# EVOLVE-BLOCK-START
def density(inst, x):
    """strain energy density at the points x (N, dim), forward-mode derivatives."""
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
    if dim == 1:
        du = h[:, 0] + x[:, 0] * dh[:, 0, 0]
        EA = (np.cos(2 * math.pi * x[:, 0]) + 3) / 4
        return 0.5 * EA * du**2
    grad = x[:, 0, None, None] * dh.transpose(0, 2, 1)  # grad[n, i, j] = du_i / dx_j
    grad[:, :, 0] += h
    R = inst["E"].shape[0]
    idx = np.clip((x * R).astype(int), 0, R - 1)
    E = inst["E"][idx[:, 0], idx[:, 1]]
    nu = inst["nu"]
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    exx, eyy = grad[:, 0, 0], grad[:, 1, 1]
    exy = 0.5 * (grad[:, 0, 1] + grad[:, 1, 0])
    return 0.5 * lam * (exx + eyy) ** 2 + mu * (exx**2 + eyy**2 + 2 * exy**2)


def integrate(inst, cells, chunk=2**16):
    """two-point Gauss rule on a uniform grid of cells^dim in [0, 1]^dim."""
    dim = inst["dim"]
    p = np.array([-1, 1]) / math.sqrt(3)
    x1 = ((np.arange(cells)[:, None] + (p + 1) / 2) / cells).ravel()
    w1 = np.full(len(x1), 0.5 / cells)
    if dim == 1:
        x, w = x1[:, None], w1
    else:
        x = np.stack(np.meshgrid(x1, x1, indexing="ij"), -1).reshape(-1, 2)
        w = np.outer(w1, w1).ravel()
    return sum(
        np.sum(w[i : i + chunk] * density(inst, x[i : i + chunk]))
        for i in range(0, len(x), chunk)
    )


def solve(inst, tol):
    """halve the cells until two successive estimates agree to a tenth of tol."""
    cells = inst["E"].shape[0] if inst["dim"] == 2 else 1
    previous = integrate(inst, cells)
    while cells < 2**22:
        cells *= 2
        current = integrate(inst, cells)
        if abs(current - previous) <= 0.1 * tol * abs(current):
            return float(current)
        previous = current
    return float(current)


# EVOLVE-BLOCK-END
