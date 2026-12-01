import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from postprocessing import save_csv

BASE_DIR = Path(__file__).parent
RESULTS_DIR = (BASE_DIR / "../../results").resolve()
RGB_PDF_DIR = (RESULTS_DIR / "rgb_pdf").resolve()
CSV_DIR = (RESULTS_DIR / "data").resolve()

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.set_default_dtype(torch.float64)

parser = argparse.ArgumentParser()
parser.add_argument("--book", action="store_true")
args = parser.parse_args()

# -------------------------------------- settings -------------------------------------
# hyperparameters
EPOCHS = 150
LR_ADAM = 0.08
LR_SD = 4e-3

SCALES = [1, 25]  # factor c_2 on second term, c_1 = 1
GUESS = [4.2, 0.6]
LIMITS = (-0.5, 4.5)
RESOLUTION = 800
ARROW_GRID = torch.arange(0.125, 4, 0.75)  # skips theta_j = 2, where gradient vanishes
ARROW_LENGTH = 0.55

# postprocessing
ISOLINE_WIDTH = 1.04  # 0.46 / 0.3 pt printed, 4 inch figure shown 4.51 / 2.94 cm wide


def cost(theta, c2):
    f = (theta - 2) ** 4 + (theta - 2) ** 2
    return f[..., 0] + c2 * f[..., 1]


# ------------------------------------ optimization -----------------------------------
def optimize(optimizer_cls, lr, c2):
    theta = torch.nn.Parameter(torch.tensor(GUESS))
    optimizer = optimizer_cls([theta], lr=lr)
    history = [theta.detach().clone()]
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        cost(theta, c2).backward()
        optimizer.step()
        history.append(theta.detach().clone())
    return torch.stack(history)


paths = {}
for c2 in SCALES:
    paths[f"adam{c2}"] = optimize(torch.optim.Adam, LR_ADAM, c2)
    paths[f"sd{c2}"] = optimize(torch.optim.SGD, LR_SD, c2)
print(f"max deviation adam paths {(paths['adam1'] - paths['adam25']).abs().max():.2e}")


# ---------------------------------- step directions ----------------------------------
def directions(c2, adam):
    points = torch.cartesian_prod(ARROW_GRID, ARROW_GRID)
    theta = torch.nn.Parameter(points.clone())
    cost(theta, c2).sum().backward()  # each point only sees its own gradient
    if adam:
        torch.optim.Adam([theta], lr=1.0).step()
        step = theta.detach() - points
    else:
        step = -theta.grad
    step = ARROW_LENGTH * step / step.norm(dim=1, keepdim=True)
    return points - step / 2, step


arrows = {
    "g1": directions(1, False),
    "g25": directions(25, False),
    "a": directions(25, True),
}
deviation = (directions(1, True)[1] - arrows["a"][1]).abs().max()
print(f"max deviation adam first steps {deviation:.2e}")

# ----------------------------------- postprocessing ----------------------------------
t = np.linspace(*LIMITS, RESOLUTION)
theta1, theta2 = np.meshgrid(t, t, indexing="ij")
grid = np.stack([theta1, theta2], axis=-1)
levels = np.geomspace(1e-2, 1.2e3, 49)
isolines = np.geomspace(3e-2, 1e3, 12)

for c2 in SCALES:
    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    z = cost(grid, c2)
    norm = LogNorm(levels[0], levels[-1])
    ax.contourf(theta1, theta2, z, levels, norm=norm, cmap="cividis", extend="both")
    ax.contour(theta1, theta2, z, levels=isolines, colors="w", linewidths=ISOLINE_WIDTH)
    ax.set_xlim(LIMITS)
    ax.set_ylim(LIMITS)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_rasterized(True)  # avoid contourline artifacts
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    if not args.book:
        ax.plot(*paths[f"sd{c2}"].T, "b")
        ax.plot(*paths[f"adam{c2}"].T, "k")
        plt.show()
# -------------------------------- book postprocessing --------------------------------
    else:
        fig.savefig(RGB_PDF_DIR / f"adam_scale_invariance_{c2}.pdf")
    plt.close(fig)

if args.book:
    columns = {}
    for name, path in paths.items():
        columns[f"{name}x"] = path[:, 0].numpy()
        columns[f"{name}y"] = path[:, 1].numpy()
    save_csv(CSV_DIR / "adam_scale_invariance_paths.csv", **columns)

    columns = {}
    for key, (start, step) in arrows.items():
        columns[f"x{key}"] = start[:, 0].numpy()
        columns[f"y{key}"] = start[:, 1].numpy()
        columns[f"u{key}"] = step[:, 0].numpy()
        columns[f"v{key}"] = step[:, 1].numpy()
    save_csv(CSV_DIR / "adam_scale_invariance_arrows.csv", **columns)
