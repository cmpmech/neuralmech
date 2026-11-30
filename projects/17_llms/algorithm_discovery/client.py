"""submit a candidate to the eval server of its problem and wait for the result.

servers.json maps a problem to {"host": "user@machine", "root": "<server job folder>"}.
The id hashes the program and the job, so a repeated submission returns the cached
result.
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPersist=30m",
       "-o", "ControlPath=/tmp/claude-1000/ad_ssh_%r@%h"]
TOLS = [1e-3, 1e-6]
TOLS_P2 = [1e-2, 1e-4]
TIMEOUTS = {"train": 300, "val": 600, "test": 3600}  # seconds per split


def server(problem):
    return json.loads((BASE_DIR / "servers.json").read_text())[problem]


def remote(host, command, stdin=None):
    return subprocess.run(SSH + [host, command], input=stdin, capture_output=True, text=True, timeout=120)


def submit(program, problem, splits=("train", "val"), tols=None, timeouts=None, cascade=True, poll=2.0, wait=7200,
           tag=None, trusted=False, memory_gb=None):
    """result dict of the eval server for `program` (a path)."""
    code = Path(program).read_text()
    tols = tols or (TOLS_P2 if problem.startswith("p2") else TOLS)
    job = dict(problem=problem, splits=list(splits), tols=list(tols), timeouts=timeouts or TIMEOUTS, cascade=cascade)
    if tag is not None:  # a repeated timing gets its own id
        job["tag"] = tag
    if trusted:  # only for the baselines that import the vendored cuvox
        job["trusted"] = True
    if memory_gb:  # address-space cap on a p2 job, for cpu-only programs
        job["memory_gb"] = memory_gb
    job_id = hashlib.sha256((code + json.dumps(job, sort_keys=True)).encode()).hexdigest()[:20]
    s = server(problem)
    done = f"{s['root']}/done/{job_id}.json"
    found = remote(s["host"], f"cat {done} 2>/dev/null")
    if found.returncode == 0 and found.stdout:
        return json.loads(found.stdout)
    queue = f"{s['root']}/queue/{job_id}"
    remote(s["host"], f"mkdir -p {s['root']}/queue && cat > {queue}.py", code)
    remote(s["host"], f"cat > {queue}.tmp && mv {queue}.tmp {queue}.json", json.dumps(job))
    deadline = time.time() + wait
    while time.time() < deadline:
        time.sleep(poll)
        found = remote(s["host"], f"cat {done} 2>/dev/null")
        if found.returncode == 0 and found.stdout:
            return json.loads(found.stdout)
    raise TimeoutError(f"no result for {job_id} after {wait} s")


def summary(result, per_instance=("train",)):
    """readable text of a result, per-instance errors only for the visible splits."""
    if "error" in result:
        return "evaluation error:\n" + result["error"]
    lines = []
    for split, r in result["splits"].items():
        lines.append(f"[{split}] status {r['status']}, {r['loc']} lines of code")
        for tol, t in r["per_tol"].items():
            speedup = f"{t['speedup']:.2f}x" if t.get("speedup") else "-"
            err = f"{t['max_rel_error']:.1e}" if t["max_rel_error"] is not None else "-"
            lines.append(
                f"  tol {float(tol):.0e}: valid {t['valid']}, cpu {t['cpu']:.3f} s, wall {t['wall']:.3f} s, "
                f"speedup over naive {speedup}, max rel error {err}, failed {len(t['failed'])}"
                + ("" if t["complete"] else " (timed out before all instances finished)")
            )
        if split in per_instance:
            for row in r["results"]:
                rel = f"{row['rel_error']:.1e}" if row.get("rel_error") is not None else "-"
                note = f" {row['error']}" if row["error"] else ""
                lines.append(f"    {row['name']} tol {row['tol']:.0e}: rel error {rel}, cpu {row['cpu']:.3f} s{note}")
        if r["events"]:
            lines.append("  audit: " + "; ".join(r["events"][:5]))
        if r["status"] == "crash":
            lines.append("  stderr: " + r["stderr"][-800:])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("program")
    parser.add_argument("--problem", default="p1_integration")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--baseline", action="store_true")  # time the program as naive baseline on all splits
    args = parser.parse_args()
    if args.baseline:
        result = submit(args.program, args.problem, args.splits, timeouts={s: 7200 for s in args.splits}, cascade=False)
        s = server(args.problem)
        old = remote(s["host"], f"cat {s['root']}/{args.problem}/baselines.json 2>/dev/null").stdout
        baselines = json.loads(old) if old else {}
        m = "wall" if args.problem.startswith("p2") else "cpu"
        baselines.update({sp: {tol: t[m] for tol, t in r["per_tol"].items()} for sp, r in result["splits"].items()})
        remote(s["host"], f"cat > {s['root']}/{args.problem}/baselines.json", json.dumps(baselines, indent=1))
        print(json.dumps(baselines, indent=1))
    else:
        result = submit(args.program, args.problem, args.splits)
        print(json.dumps(result, indent=1) if args.json else summary(result))
