# Optimised solver that precisely follows the reference implementation,
# with a few micro‑optimisations for speed.

import math
from typing import Any

import numpy as np
from scipy import special

# -----------------------------------------------------------------
# density
# -----------------------------------------------------------------

def density_fast(inst: Any, x: np.ndarray) -> np.ndarray:
    dim = x.shape[1]
    layers = int(inst["layers"])
    activation = inst["activation"]

    # ----- initial encoding -----
    if dim == 2:
        B = inst["B"]  # (2, 8)
        z = 2 * math.pi * x @ B  # (N, 8)
        sinz = np.sin(z)
        cosz = np.cos(z)
        dz_dx = 2 * math.pi * B.T  # (8, 2)
        # forward pass for sin and cos
        h = np.concatenate([sinz, cosz], 1)  # (N, 16)
        # Jacobian of sin and cos w.r.t x
        dh_part1 = cosz[:, :, None] * dz_dx[None, :, :]
        dh_part2 = -sinz[:, :, None] * dz_dx[None, :, :]
        dh = np.concatenate([dh_part1, dh_part2], 1)  # (N, 16, 2)
    else:  # dim == 1
        h = x
        dh = np.ones((len(x), 1, 1), dtype=np.float64)

    # ----- network layers -----
    for k in range(layers):
        Wk = inst[f"W{k}"]
        bk = inst[f"b{k}"]
        a = h @ Wk.T + bk  # (N, out_dim)
        # Jacobian of linear map
        da = np.tensordot(dh, Wk.T, axes=([1], [0]))  # (N, dim, out_dim)
        da = np.transpose(da, (0, 2, 1))  # (N, out_dim, dim)
        if k == layers - 1:
            h, dh = a, da
            continue
        if activation == "tanh":
            h = np.tanh(a)
            factor = 1 - h**2
            dh = factor[:, :, None] * da
        elif activation == "sin":
            h = np.sin(a)
            factor = np.cos(a)
            dh = factor[:, :, None] * da
        else:  # gelu
            cdf = 0.5 * (1 + special.erf(a / math.sqrt(2)))
            pdf = np.exp(-0.5 * a**2) / math.sqrt(2 * math.pi)
            h = a * cdf
            factor = cdf + a * pdf
            dh = factor[:, :, None] * da

    # ----- plates / bar -----
    if dim == 1:
        du = h[:, 0] + x[:, 0] * dh[:, 0, 0]
        EA = (np.cos(2 * math.pi * x[:, 0]) + 3) / 4
        return 0.5 * EA * du**2

    # same as reference for 2‑D plates
    grad = x[:, 0, None, None] * dh.transpose(0, 2, 1)
    grad[:, :, 0] += h
    exx = grad[:, 0, 0]
    eyy = grad[:, 1, 1]
    exy = 0.5 * (grad[:, 0, 1] + grad[:, 1, 0])

    R = inst["E"].shape[0]
    idx = np.clip((x * R).astype(int), 0, R - 1)
    E = inst["E"][idx[:, 0], idx[:, 1]]
    nu = inst["nu"]
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return 0.5 * lam * (exx + eyy) ** 2 + mu * (exx**2 + eyy**2 + 2 * exy**2)

# -----------------------------------------------------------------
# integration
# -----------------------------------------------------------------

def integrate(inst: Any, cells: int, chunk: int = 2**16) -> float:
    dim = inst["dim"]
    p = np.array([-1, 1]) / math.sqrt(3)
    x1 = ((np.arange(cells)[:, None] + (p + 1) / 2) / cells).ravel()
    w1 = np.full(len(x1), 0.5 / cells)
    if dim == 1:
        x, w = x1[:, None], w1
    else:
        grid = np.stack(np.meshgrid(x1, x1, indexing="ij"), -1)
        x = grid.reshape(-1, 2)
        w = np.outer(w1, w1).ravel()
    # single shot for moderate size grids
    if len(x) <= 10_000_000:
        dens = density_fast(inst, x)
        return float(np.sum(w * dens))
    total = 0.0
    for i in range(0, len(x), chunk):
        total += np.sum(w[i:i + chunk] * density_fast(inst, x[i:i + chunk]))
    return float(total)

# -----------------------------------------------------------------
# solver
# -----------------------------------------------------------------

def solve(inst: Any, tol: float) -> float:
    cells = inst["E"].shape[0] if inst["dim"] == 2 else 1
    prev = integrate(inst, cells)
    while cells < 2**22:
        cells *= 2
        cur = integrate(inst, cells)
        if abs(cur - prev) <= 0.1 * tol * abs(cur):
            return float(cur)
        prev = cur
    return float(cur)

# alias expected by harness
density = density_fast
