"""one line per agent and evolution run: evaluations so far and the best validated speedups."""

import json
from pathlib import Path

RESULTS = (Path(__file__).parent / "../../../results/algorithm_discovery").resolve()


def best(results):
    """best validation speedup per tolerance among results valid on train and val."""
    out = {}
    for r in results:
        splits = r.get("splits", {})
        for tol, t in splits.get("val", {}).get("per_tol", {}).items():
            if t.get("valid") and splits["train"]["per_tol"][tol]["valid"] and t.get("speedup"):
                out[tol] = max(out.get(tol, 0), t["speedup"])
    return out


for run in sorted((RESULTS / "runs").glob("*")):
    results = [json.loads(p.read_text()) for p in sorted((run / "evals").glob("*.json"))]
    pending = len(list((run / "box" / "outbox").glob("*.py")))
    invocations = len(list(run.glob("transcript_*.jsonl")))
    print(f"agent  {run.name:24s} evals {len(results):3d} (+{pending} pending), invocations {invocations}, best {best(results)}")
for run in sorted((RESULTS / "evolve").glob("*")):
    checkpoints = sorted((run / "checkpoints").glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[1]))
    last = checkpoints[-1].name if checkpoints else "-"
    info = checkpoints[-1] / "best_program_info.json" if checkpoints else run / "missing"
    metrics = json.loads(info.read_text()).get("metrics", {}) if info.exists() else {}
    shown = {k: round(v, 3) for k, v in metrics.items() if k.startswith(("combined", "speedup"))}
    print(f"evolve {run.name:24s} {last}, best {shown}")
for run in sorted((RESULTS / "one_shot").glob("*")):
    results = [json.loads(p.read_text()) for p in sorted(run.glob("sample_*.json"))]
    valid = sum(1 for r in results if best([r]))
    print(f"oneshot {run.name:23s} samples {len(results)}, valid on val at >= 1 tol {valid}, best {best(results)}")
