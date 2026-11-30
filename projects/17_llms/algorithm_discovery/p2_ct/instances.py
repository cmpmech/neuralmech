import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pypardiso

BASE_DIR = Path(__file__).parent
DATA_DIR = (BASE_DIR / "../data").resolve()
sys.path.insert(0, str(BASE_DIR))

import initial  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
parser.add_argument("--seed", type=int, default=0)  # secret seed of the test split
parser.add_argument("--out", type=Path, default=BASE_DIR / "instances")
parser.add_argument("--check", type=int, default=128)  # largest R cross-checked with initial.py
args = parser.parse_args()

# -------------------------------------- settings -------------------------------------
# physics
NU = 0.3  # plane strain
E_MIN, E_MAX = 0.1, 1.0

SPLITS = {
    "smoke": dict(seed=0, sources=["B_HAI"], sizes=[16, 32]),
    "train": dict(seed=1, sources=["DD", "BM", "BO", "PFD"], sizes=[32, 32, 64, 64, 128, 128]),
    "val": dict(seed=2, sources=["WD"], sizes=[64, 64, 128, 128, 128, 128]),
    "test": dict(seed=None, sources=["B_HAI", "5691b1"],
                 sizes=[128, 128, 256, 256, 256, 256, 512, 512]),
}


# --------------------------------------- helper --------------------------------------
def load_E(sources, R, rng, used):
    """binary pixel moduli E[i, j] at (x_i, y_j) from random two-phase crops (10 to 90 %
    soft) of the 256^2 slices, never the same crop twice; 512^2 as a 2 x 2 mosaic."""
    ct = np.load(DATA_DIR / "ctscans.npz")

    def tile(crop):
        for _ in range(5000):
            source = sources[rng.integers(len(sources))]
            slices = ct[f"{source}_256"]
            k, i, j = rng.integers(len(slices)), *rng.integers(256 - crop + 1, size=2)
            g = slices[k][i : i + crop, j : j + crop] / 255.0
            if (source, k, i, j) not in used and 0.1 <= np.mean(g < 0.5) <= 0.9:
                used.add((source, k, i, j))
                return g
        raise RuntimeError(f"no new two-phase crop of {crop} in {sources}")

    g = np.block([[tile(256), tile(256)], [tile(256), tile(256)]]) if R == 512 else tile(R)
    return np.where(g >= 0.5, E_MAX, E_MIN)


def reference(E):
    """effective stiffness of the periodic Q3 problem by a float64 PARDISO solve; also
    returns the relative residual."""
    R = E.shape[0]
    K = initial.assemble(E, NU)
    T = initial.periodic_map(R)
    Kr = (T.T @ K @ T).tocsr()
    free = np.arange(2, Kr.shape[0])
    A = Kr[free][:, free].tocsr()
    Ua = np.stack([initial.affine(R, s) for s in np.eye(3)], 1)
    rhs = -(T.T @ (K @ Ua))[free]
    X = pypardiso.spsolve(A, rhs)
    residual = np.linalg.norm(A @ X - rhs) / np.linalg.norm(rhs)
    fluctuation = np.zeros((Kr.shape[0], 3))
    fluctuation[free] = X
    U = Ua + T @ fluctuation
    return U.T @ (K @ U), residual


def laminate(E):
    """exact plane strain stiffness of layers normal to x with moduli E (all the same nu)."""
    lam, mu = NU / ((1 + NU) * (1 - 2 * NU)), 1 / (2 * (1 + NU))
    c11, c12, c66 = E * (lam + 2 * mu), E * lam, E * mu
    C11 = 1 / np.mean(1 / c11)
    C12 = np.mean(c12 / c11) * C11
    C22 = np.mean(c11 - c12**2 / c11) + C12**2 / C11
    return np.array([[C11, C12, 0], [C12, C22, 0], [0, 0, 1 / np.mean(1 / c66)]])


# ------------------------------------- verification ----------------------------------
layers = np.where(np.arange(8) % 3 == 0, E_MAX, E_MIN)
for name, E, exact in [
    ("homogeneous", np.ones((8, 8)), laminate(np.ones(8))),
    ("laminate", np.repeat(layers[:, None], 8, 1), laminate(layers)),
]:
    C, _ = reference(E)
    error = np.linalg.norm(C - exact) / np.linalg.norm(exact)
    print(f"check {name}: relative error {error:.1e}", flush=True)
    assert error < 1e-10, name

# -------------------------------------- create data ----------------------------------
for split in args.splits:
    setting = SPLITS[split]
    rng = np.random.default_rng(args.seed if setting["seed"] is None else setting["seed"])
    split_dir = args.out / split
    split_dir.mkdir(parents=True, exist_ok=True)
    used = set()
    E = load_E(setting["sources"], 16, np.random.default_rng(0), used)
    np.savez(split_dir / "_warmup.npz", E=E, nu=np.array(NU))
    references = {}
    for n, R in enumerate(setting["sizes"]):
        tic = time.time()
        E = load_E(setting["sources"], R, rng, used)
        C, residual = reference(E)
        name = f"{split}_{n:02d}_{R}"
        np.savez(split_dir / f"{name}.npz", E=E, nu=np.array(NU))
        references[name] = C.tolist()
        line = f"{name} soft {np.mean(E == E_MIN):.2f} C11 {C[0, 0]:.6f} C22 {C[1, 1]:.6f} C66 {C[2, 2]:.6f} residual {residual:.1e}"
        line += f" asymmetry {np.abs(C - C.T).max() / np.abs(C).max():.1e}"
        if R <= args.check:
            naive = np.asarray(initial.solve(dict(E=E, nu=NU), 1e-4))
            line += f" splu vs pardiso {np.linalg.norm(naive - C) / np.linalg.norm(C):.1e}"
        print(f"{line} ({time.time() - tic:.1f} s)", flush=True)
    with open(args.out / f"references_{split}.json", "w") as f:
        json.dump(references, f, indent=1)
