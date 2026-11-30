"""best validation score so far against the number of evaluations, per approach.

usage: plot_progress.py <problem> <output.png>
The score is the mean over both tolerances of log2(speedup over naive), -3 where invalid.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from final_eval import RESULTS, val_score

problem, output = sys.argv[1], sys.argv[2]
tag = "p1" if problem.startswith("p1") else "p2"
curves = {}
for run in sorted((RESULTS / "runs").glob(f"{tag}_*")):
    if "simplify" in run.name:
        continue
    scores = [val_score(json.loads(p.read_text())) for p in sorted((run / "evals").glob("*.json"))]
    curves[f"agent {run.name[3:]}"] = scores
for run in sorted((RESULTS / "evolve").glob(f"{tag}_*")):
    checkpoints = sorted((run / "checkpoints").glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[1]))
    if not checkpoints:
        continue
    programs = [json.loads(p.read_text()) for p in (checkpoints[-1] / "programs").glob("*.json")]
    programs.sort(key=lambda p: (p.get("iteration_found", 0), p.get("timestamp", 0)))
    curves[f"evolution {run.name[len(tag) + 8:]}"] = [p["metrics"].get("combined_score", -3.0) for p in programs]
for run in sorted((RESULTS / "one_shot").glob(f"{tag}_*")):
    curves[f"one-shot {run.name[len(tag) + 9:]}"] = [val_score(json.loads(p.read_text())) for p in sorted(run.glob("sample_*.json"))]

fig, ax = plt.subplots(figsize=(7, 4))
for name, scores in curves.items():
    scores = np.maximum(np.array(scores, dtype=float), -3.0)
    if len(scores):
        ax.step(np.arange(1, len(scores) + 1), np.maximum.accumulate(scores), where="post", label=name,
                marker="o" if len(scores) == 1 else None)
ax.set_xscale("log")
ax.set_xlabel("evaluations")
ax.set_ylabel("best mean log2 speedup on validation")
ax.set_title(problem)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(output, dpi=150)
print({k: (len(v), round(max(v), 2) if v else None) for k, v in curves.items()})
