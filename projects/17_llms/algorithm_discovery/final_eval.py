"""score the delivered program of every approach on the hidden test split.

usage: final_eval.py <problem> [--repeats 2]
Every approach is represented by its best program by validation score (agents among
their evaluations, evolution its best program, one-shot its best sample), plus the naive
and expert baselines.
Programs and results go to results/algorithm_discovery/final/<problem>/.
"""

import argparse
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import client

BASE_DIR = Path(__file__).parent.resolve()
RESULTS = (BASE_DIR / "../../../results/algorithm_discovery").resolve()
PENALTY = -3.0


def val_score(result):
    """mean over tolerances of log2 validation speedup, PENALTY where invalid."""
    val = result.get("splits", {}).get("val", {}).get("per_tol", {})
    if not val:
        return -math.inf
    return sum(math.log2(t["speedup"]) if t.get("valid") and t.get("speedup") else PENALTY for t in val.values()) / len(val)


def programs(problem):
    """approach name -> program path."""
    out = {"naive": BASE_DIR / problem / "initial.py", "expert": BASE_DIR / problem / "baseline_expert.py"}
    tag = "p1" if problem.startswith("p1") else "p2"
    for run in sorted((RESULTS / "runs").glob(f"{tag}_*")):
        evals = [(val_score(json.loads(p.read_text())), p.with_suffix(".py")) for p in (run / "evals").glob("*.json")]
        if evals:
            out[f"agent_{run.name[3:]}"] = max(evals)[1]
    for run in sorted((RESULTS / "evolve").glob(f"{tag}_*")):
        checkpoints = sorted((run / "checkpoints").glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[1]))
        if checkpoints:
            out[f"evolve_{run.name[len(tag) + 8:]}"] = checkpoints[-1] / "best_program.py"
    for run in sorted((RESULTS / "one_shot").glob(f"{tag}_*")):
        samples = [(val_score(json.loads(p.read_text())), p.with_suffix(".py")) for p in run.glob("sample_*.json")]
        if samples:
            out[f"oneshot_{run.name[len(tag) + 9:]}"] = max(samples)[1]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--memory-gb", type=int, help="address-space cap, for cpu-only p2 programs")
    args = parser.parse_args()

    out = RESULTS / "final" / args.problem
    out.mkdir(parents=True, exist_ok=True)
    progs = {k: v for k, v in programs(args.problem).items() if not args.only or k in args.only}
    for name, path in progs.items():
        shutil.copy(path, out / f"{name}.py")

    def score(item):
        name, repeat = item
        result = client.submit(out / f"{name}.py", args.problem, ("test",), timeouts={"test": 14400},
                               cascade=False, tag=f"final{repeat}", wait=6 * 3600,
                               trusted=(name == "expert"), memory_gb=args.memory_gb)
        (out / f"{name}_{repeat}.json").write_text(json.dumps(result))
        print(f"{name} repeat {repeat}: " + " | ".join(client.summary(result).splitlines()[1:3]), flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(score, [(name, r) for r in range(args.repeats) for name in progs]))
