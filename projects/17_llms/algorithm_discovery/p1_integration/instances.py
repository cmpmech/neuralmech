import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import special
from torch import nn

BASE_DIR = Path(__file__).parent
DATA_DIR = (BASE_DIR / "../data").resolve()

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
parser.add_argument("--seed", type=int, default=0)  # secret seed of the test split
parser.add_argument("--out", type=Path, default=BASE_DIR / "instances")
args = parser.parse_args()

# -------------------------------------- settings -------------------------------------
# physics
NU = 0.3  # plane strain
E_MIN, E_MAX = 0.1, 1.0

# references
AGREEMENT = 1e-10  # relative, between the two independent integrators

# splits: (kind, dict) per instance; CT sources are disjoint between the splits
SPLITS = {
    "train": dict(
        seed=1,
        sources=["B_HAI", "BM", "BO", "DD"],
        specs=[
            ("bar", dict(activation="tanh", samples=20, epochs=3000)),
            ("bar", dict(activation="tanh", samples=20, epochs=6000)),
            ("bar", dict(activation="gelu", samples=100, epochs=5000)),
            ("random1d", dict(activation="tanh", scale=3.0, width=32, depth=2)),
            ("random1d", dict(activation="sin", scale=2.0, width=24, depth=2)),
            ("random1d", dict(activation="gelu", scale=5.0, width=48, depth=3)),
            ("plate", dict(R=16, features=8, sigma=1.0, hidden=[32, 32], epochs=0)),
            ("plate", dict(R=16, features=16, sigma=2.0, hidden=[64, 64], epochs=300)),
            ("plate", dict(R=32, features=16, sigma=2.0, hidden=[64] * 3, epochs=500)),
            ("plate", dict(R=32, features=8, sigma=1.0, hidden=[32] * 3, epochs=0)),
        ],
    ),
    "val": dict(
        seed=2,
        sources=["PFD", "WD"],
        specs=[
            ("bar", dict(activation="tanh", samples=20, epochs=8000)),
            ("bar", dict(activation="gelu", samples=20, epochs=6000)),
            ("bar", dict(activation="tanh", samples=100, epochs=2000)),
            ("random1d", dict(activation="tanh", scale=6.0, width=64, depth=3)),
            ("random1d", dict(activation="sin", scale=4.0, width=32, depth=3)),
            ("random1d", dict(activation="gelu", scale=2.0, width=16, depth=2)),
            ("plate", dict(R=32, features=32, sigma=4.0, hidden=[64, 64], epochs=1000)),
            ("plate", dict(R=64, features=16, sigma=2.0, hidden=[64] * 3, epochs=0)),
            ("plate", dict(R=64, features=32, sigma=2.0, hidden=[64] * 3, epochs=500)),
            ("plate", dict(R=32, features=32, sigma=6.0, hidden=[64, 64], epochs=0)),
        ],
    ),
    "test": dict(
        seed=None,
        sources=["5691b1", "TUM"],
        specs=[
            ("bar", dict(activation="tanh", samples=20, epochs=5500)),
            ("bar", dict(activation="tanh", samples=20, epochs=10000)),
            ("bar", dict(activation="gelu", samples=40, epochs=8000)),
            ("bar", dict(activation="sin", samples=20, epochs=6000)),
            ("bar", dict(activation="tanh", samples=100, epochs=5000)),
            ("random1d", dict(activation="tanh", scale=10.0, width=64, depth=4)),
            ("random1d", dict(activation="sin", scale=8.0, width=64, depth=3)),
            ("random1d", dict(activation="gelu", scale=8.0, width=128, depth=2)),
            ("random1d", dict(activation="tanh", scale=1.0, width=8, depth=2)),
            ("random1d", dict(activation="sin", scale=1.0, width=128, depth=4)),
            ("plate", dict(R=256, features=64, sigma=4.0, hidden=[128] * 4, epochs=3000)),
            ("plate", dict(R=256, features=64, sigma=4.0, hidden=[128] * 4, epochs=0)),
            ("plate", dict(R=128, features=64, sigma=4.0, hidden=[128] * 4, epochs=1000)),
            ("plate", dict(R=256, features=32, sigma=1.0, hidden=[64] * 2, epochs=1000)),
            ("plate", dict(R=128, features=128, sigma=8.0, hidden=[128] * 2, epochs=500)),
            ("plate", dict(R=256, features=16, sigma=2.0, hidden=[256] * 3, epochs=300)),
        ],
    ),
}


# --------------------------------------- helper --------------------------------------
class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


ACTIVATIONS = {"tanh": nn.Tanh, "gelu": nn.GELU, "sin": Sine}


def mlp(layers, activation):
    """plain MLP in float64, xavier initialization with the tanh gain."""
    modules = []
    for i in range(len(layers) - 1):
        linear = nn.Linear(layers[i], layers[i + 1])
        nn.init.xavier_uniform_(linear.weight, gain=5 / 3)
        nn.init.zeros_(linear.bias)
        modules.append(linear)
        if i < len(layers) - 2:
            modules.append(ACTIVATIONS[activation]())
    return nn.Sequential(*modules).double().to(device)


def record(model, activation, **extra):
    """instance dict of numpy arrays: weights W{k} (out, in), biases b{k}."""
    linears = [m for m in model if isinstance(m, nn.Linear)]
    inst = dict(activation=np.array(activation), layers=np.array(len(linears)), **extra)
    for k, linear in enumerate(linears):
        inst[f"W{k}"] = linear.weight.detach().double().cpu().numpy()
        inst[f"b{k}"] = linear.bias.detach().double().cpu().numpy()
    return inst


def gauss(cells, order, dim):
    """Gauss-Legendre points and weights on a uniform grid of cells^dim in [0, 1]^dim."""
    p, w = np.polynomial.legendre.leggauss(order)
    h = 1.0 / cells
    x1 = ((np.arange(cells)[:, None] + (p + 1) / 2) * h).ravel()
    w1 = np.tile(w * h / 2, cells)
    if dim == 1:
        return x1[:, None], w1
    x = np.stack(np.meshgrid(x1, x1, indexing="ij"), -1).reshape(-1, 2)
    return x, np.outer(w1, w1).ravel()


def load_E(sources, R, rng, used):
    """binary pixel moduli E[i, j] at (x_i, y_j) from a random two-phase crop (10 to 90 %
    soft) of a 256^2 slice, never the same crop twice."""
    ct = np.load(DATA_DIR / "ctscans.npz")
    for _ in range(5000):
        source = sources[rng.integers(len(sources))]
        slices = ct[f"{source}_256"]
        k, i, j = rng.integers(len(slices)), *rng.integers(256 - R + 1, size=2)
        g = slices[k][i : i + R, j : j + R] / 255.0
        if (source, k, i, j) not in used and 0.1 <= np.mean(g < 0.5) <= 0.9:
            used.add((source, k, i, j))
            return np.where(g >= 0.5, E_MAX, E_MIN)
    raise RuntimeError(f"no new two-phase crop of {R} in {sources}")


def train_bar(activation, samples, epochs, rng):
    """deep energy method for the smooth bar of Chapter 13 on `samples` Gauss points."""
    torch.manual_seed(int(rng.integers(2**31)))
    model = mlp([1, 32, 32, 1], activation)
    x, w = gauss(samples // 4, 4, 1)
    x = torch.tensor(x, device=device, requires_grad=True)
    w = torch.tensor(w, device=device)[:, None]
    EA = (torch.cos(2 * math.pi * x) + 3) / 4
    u_exact = torch.cos(2 * math.pi * x)
    du_exact = torch.autograd.grad(u_exact.sum(), x, create_graph=True)[0]
    p = -torch.autograd.grad((EA * du_exact).sum(), x)[0].detach()
    EA = EA.detach()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        optimizer.zero_grad()
        u = 1 + x * model(x)
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        cost = torch.sum(w * (0.5 * EA * du**2 - p * u))
        cost.backward()
        optimizer.step()
    return record(model, activation, dim=np.array(1), g=np.array(1.0))


def random1d(activation, scale, width, depth, rng):
    """random network whose first layer is scaled by `scale` for steeper features."""
    torch.manual_seed(int(rng.integers(2**31)))
    model = mlp([1] + [width] * depth + [1], activation)
    with torch.no_grad():
        model[0].weight *= scale
        model[0].bias.uniform_(-scale, scale)
    return record(model, activation, dim=np.array(1), g=np.array(float(rng.normal())))


def train_plate(R, features, sigma, hidden, epochs, sources, rng, used):
    """deep energy method on a CT slice, clamped left, unit traction right (Chapter 13)."""
    torch.manual_seed(int(rng.integers(2**31)))
    E = load_E(sources, R, rng, used)
    B = torch.randn(2, features, dtype=torch.float64, device=device) * sigma
    model = mlp([2 * features] + hidden + [2], "tanh")
    if epochs:  # trained in float32 for speed, stored in float64
        model.float()
        Bf = B.float()
        Et = torch.tensor(E, device=device, dtype=torch.float32)
        lam = Et * NU / ((1 + NU) * (1 - 2 * NU))
        mu = Et / (2 * (1 + NU))
        x, w = gauss(R, 1, 2)
        x = torch.tensor(x, device=device, dtype=torch.float32, requires_grad=True)
        w = torch.tensor(w, device=device, dtype=torch.float32)
        xr = torch.stack([torch.ones(R), (torch.arange(R) + 0.5) / R], 1).to(device)
        embed = lambda x: torch.cat([torch.sin(2 * math.pi * x @ Bf), torch.cos(2 * math.pi * x @ Bf)], 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(epochs):
            optimizer.zero_grad()
            u = x[:, 0:1] * model(embed(x))
            g0 = torch.autograd.grad(u[:, 0].sum(), x, create_graph=True)[0]
            g1 = torch.autograd.grad(u[:, 1].sum(), x, create_graph=True)[0]
            exx, eyy, exy = g0[:, 0], g1[:, 1], 0.5 * (g0[:, 1] + g1[:, 0])
            W = 0.5 * lam.ravel() * (exx + eyy) ** 2 + mu.ravel() * (exx**2 + eyy**2 + 2 * exy**2)
            cost = torch.sum(w * W) - torch.sum(xr[:, 0:1] * model(embed(xr))[:, 0:1]) / R
            cost.backward()
            optimizer.step()
        model.double()
    return record(
        model, "tanh", dim=np.array(2), B=B.cpu().numpy(), E=E, nu=np.array(NU)
    )


def integrand_torch(inst, x):
    """reference A: strain energy density by autograd in float64."""
    x = torch.tensor(x, device=device, requires_grad=True)
    act = {"tanh": torch.tanh, "gelu": nn.functional.gelu, "sin": torch.sin}[str(inst["activation"])]
    L = int(inst["layers"])
    h = x
    if int(inst["dim"]) == 2:
        B = torch.tensor(inst["B"], device=device)
        h = torch.cat([torch.sin(2 * math.pi * x @ B), torch.cos(2 * math.pi * x @ B)], 1)
    for k in range(L):
        h = h @ torch.tensor(inst[f"W{k}"], device=device).T + torch.tensor(inst[f"b{k}"], device=device)
        if k < L - 1:
            h = act(h)
    if int(inst["dim"]) == 1:
        u = float(inst["g"]) + x * h
        du = torch.autograd.grad(u.sum(), x)[0]
        EA = (torch.cos(2 * math.pi * x) + 3) / 4
        return (0.5 * EA * du**2).detach().cpu().numpy().ravel()
    u = x[:, 0:1] * h
    g0 = torch.autograd.grad(u[:, 0].sum(), x, retain_graph=True)[0]
    g1 = torch.autograd.grad(u[:, 1].sum(), x)[0]
    R = inst["E"].shape[0]
    idx = np.clip((x.detach().cpu().numpy() * R).astype(int), 0, R - 1)
    E = torch.tensor(inst["E"][idx[:, 0], idx[:, 1]], device=device)
    nu = float(inst["nu"])
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    exx, eyy, exy = g0[:, 0], g1[:, 1], 0.5 * (g0[:, 1] + g1[:, 0])
    W = 0.5 * lam * (exx + eyy) ** 2 + mu * (exx**2 + eyy**2 + 2 * exy**2)
    return W.detach().cpu().numpy()


def integrand_numpy(inst, x):
    """reference B: strain energy density by forward-mode derivatives in numpy."""
    d = x.shape[1]
    L = int(inst["layers"])
    name = str(inst["activation"])
    if d == 2:
        z = 2 * math.pi * x @ inst["B"]
        dz = 2 * math.pi * inst["B"][None, :, :]  # (1, 2, F)
        h = np.concatenate([np.sin(z), np.cos(z)], 1)
        dh = np.concatenate([np.cos(z)[:, None, :] * dz, -np.sin(z)[:, None, :] * dz], 2)
    else:
        h, dh = x, np.ones((len(x), 1, 1))
    for k in range(L):
        W, b = inst[f"W{k}"], inst[f"b{k}"]
        a, da = h @ W.T + b, dh @ W.T
        if k == L - 1:
            h, dh = a, da
        elif name == "tanh":
            h = np.tanh(a)
            h, dh = h, (1 - h**2)[:, None, :] * da
        elif name == "sin":
            h, dh = np.sin(a), np.cos(a)[:, None, :] * da
        else:
            cdf = 0.5 * (1 + special.erf(a / math.sqrt(2)))
            pdf = np.exp(-0.5 * a**2) / math.sqrt(2 * math.pi)
            h, dh = a * cdf, (cdf + a * pdf)[:, None, :] * da
    if d == 1:
        du = h[:, 0] + x[:, 0] * dh[:, 0, 0]
        EA = (np.cos(2 * math.pi * x[:, 0]) + 3) / 4
        return 0.5 * EA * du**2
    grad = np.zeros((len(x), 2, 2))  # grad[n, i, j] = d u_i / d x_j
    grad[:, :, 0] = h
    grad += x[:, 0, None, None] * dh.transpose(0, 2, 1)
    R = inst["E"].shape[0]
    idx = np.clip((x * R).astype(int), 0, R - 1)
    E = inst["E"][idx[:, 0], idx[:, 1]]
    nu = float(inst["nu"])
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    exx, eyy, exy = grad[:, 0, 0], grad[:, 1, 1], 0.5 * (grad[:, 0, 1] + grad[:, 1, 0])
    return 0.5 * lam * (exx + eyy) ** 2 + mu * (exx**2 + eyy**2 + 2 * exy**2)


def integrate(integrand, inst, cells, order, chunk=2**16):
    x, w = gauss(cells, order, int(inst["dim"]))
    return sum(
        float(np.sum(w[i : i + chunk] * integrand(inst, x[i : i + chunk])))
        for i in range(0, len(x), chunk)
    )


def reference(inst):
    """integrator A, halving the cells until converged; B checks A pointwise on samples.

    Networks trained on one point per cell can be steep between the points, so the
    cells are refined rather than the order.
    """
    base = 512 if int(inst["dim"]) == 1 else inst["E"].shape[0]
    previous = integrate(integrand_torch, inst, base, 8)
    for s in [2, 4, 8, 16, 32]:
        if (base * s * 8) ** int(inst["dim"]) > 3e8:
            break  # too costly in float64, instance gets flagged as not converged
        value = integrate(integrand_torch, inst, base * s, 8)
        converged = abs(value - previous) / abs(value)
        if converged <= 1e-11:
            break
        previous = value
    x = np.random.default_rng(0).random((2**16, int(inst["dim"])))
    a, b = integrand_torch(inst, x), integrand_numpy(inst, x)
    return value, converged, np.max(np.abs(a - b)) / np.max(np.abs(a))


# -------------------------------------- create data ----------------------------------
for split in args.splits:
    setting = SPLITS[split]
    rng = np.random.default_rng(args.seed if setting["seed"] is None else setting["seed"])
    split_dir = args.out / split
    split_dir.mkdir(parents=True, exist_ok=True)
    references, used = {}, set()
    for n, (kind, spec) in enumerate(setting["specs"]):
        tic = time.time()
        if kind == "bar":
            inst = train_bar(**spec, rng=rng)
        elif kind == "random1d":
            inst = random1d(**spec, rng=rng)
        else:
            inst = train_plate(**spec, sources=setting["sources"], rng=rng, used=used)
        value, converged, agreement = reference(inst)
        name = f"{split}_{n:02d}_{kind}"
        np.savez(split_dir / f"{name}.npz", **inst)
        references[name] = value
        flag = "" if max(converged, agreement) < AGREEMENT else "  NOT CONVERGED"
        print(
            f"{name} {spec} I={value:.15e} converged {converged:.1e} "
            f"agreement {agreement:.1e} ({time.time() - tic:.1f} s){flag}",
            flush=True,
        )
    with open(args.out / f"references_{split}.json", "w") as f:
        json.dump(references, f, indent=1)
