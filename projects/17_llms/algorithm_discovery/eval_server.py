"""evaluate candidates from a file queue: queue/<id>.json + queue/<id>.py -> done/<id>.json.

Each worker owns a fixed core set. A job lists the problem, the splits and the
tolerances; the result carries the harness output per split and, where a baseline
time exists in <problem>/baselines.json, the speedup and score per tolerance.
"""

import argparse
import json
import math
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import harness

ROOT = Path(__file__).parent.resolve()
QUEUE, DONE = ROOT / "queue", ROOT / "done"
PENALTY = -3.0  # score of an invalid tolerance, i.e. worse than 8x slower than naive


def metric(problem):
    """cpu time for the cpu-only problem, wall time for the gpu one."""
    return "wall" if problem.startswith("p2") else "cpu"


def score(result, baselines):
    """log2 speedup over the naive baseline per tolerance, PENALTY if invalid."""
    m = metric(result["problem"])
    for split, r in result["splits"].items():
        for tol, t in r.get("per_tol", {}).items():
            base = baselines.get(split, {}).get(tol)
            t["speedup"] = base / t[m] if (t["valid"] and base and t[m] > 0) else None
            t["score"] = math.log2(t["speedup"]) if t["speedup"] else PENALTY
    return result


def evaluate(job_id, job, cores):
    program = QUEUE / f"{job_id}.py"
    problem = job["problem"]
    baselines_path = ROOT / problem / "baselines.json"
    baselines = json.loads(baselines_path.read_text()) if baselines_path.exists() else {}
    result = dict(id=job_id, problem=problem, splits={}, started=time.time())
    for split in job["splits"]:
        timeout = job.get("timeouts", {}).get(split, 1800)
        r = harness.run(program, problem, split, job["tols"], cores, job.get("threads", 4), timeout,
                        job.get("trusted", False), job.get("memory_gb"))
        result["splits"][split] = r
        if not all(t["valid"] for t in r["per_tol"].values()) and job.get("cascade", True):
            break  # later splits only for programs valid on the earlier ones
    result["seconds"] = time.time() - result["started"]
    return score(result, baselines)


def main(workers, cores_per_worker, hours, first_core):
    QUEUE.mkdir(exist_ok=True)
    DONE.mkdir(exist_ok=True)
    free = queue.Queue()
    for w in range(workers):
        free.put(list(range(first_core + w * cores_per_worker, first_core + (w + 1) * cores_per_worker)))
    running, lock = set(), threading.Lock()
    pool = ThreadPoolExecutor(workers)

    def work(job_id, path, cores):
        job = {}
        try:
            job = json.loads(path.read_text())
            result = evaluate(job_id, job, cores)
        except Exception:  # noqa: BLE001, a broken job must not stop the server
            result = dict(id=job_id, error=traceback.format_exc()[-3000:])
        finally:
            free.put(cores)
        tmp = DONE / f"{job_id}.json.tmp"
        tmp.write_text(json.dumps(result))
        tmp.rename(DONE / f"{job_id}.json")
        (QUEUE / f"{job_id}.py").unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        with lock:
            running.discard(job_id)
        print(f"{time.strftime('%H:%M:%S')} done {job_id} {job.get('problem')} {result.get('seconds', 0):.1f} s", flush=True)

    name = f"s{first_core}"  # claims carry the server name, so several servers share the queue
    for stale in QUEUE.glob(f"*.{name}.running"):
        stale.rename(QUEUE / f"{stale.name.split('.')[0]}.json")
    stop = time.time() + 3600 * hours
    print(f"serving {ROOT} as {name} with {workers} workers until {time.ctime(stop)}", flush=True)
    while time.time() < stop and not (ROOT / "STOP").exists():
        jobs = []
        for path in QUEUE.glob("*.json"):
            try:
                jobs.append((path.stat().st_mtime, path))
            except FileNotFoundError:  # claimed by another server in the meantime
                continue
        for _, path in sorted(jobs):
            if free.empty():
                break
            job_id = path.stem
            if job_id in running:  # a duplicate of a running job waits for its result
                continue
            if (DONE / f"{job_id}.json").exists():  # a duplicate whose result is already there
                path.unlink(missing_ok=True)
                continue
            cores = free.get()
            claim = QUEUE / f"{job_id}.{name}.running"
            try:
                path.rename(claim)
            except FileNotFoundError:
                free.put(cores)
                continue
            with lock:
                running.add(job_id)
            pool.submit(work, job_id, claim, cores)
        time.sleep(1)
    print("stopping", flush=True)
    pool.shutdown(wait=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cores-per-worker", type=int, default=4)
    parser.add_argument("--first-core", type=int, default=0)
    parser.add_argument("--hours", type=float, default=6)
    args = parser.parse_args()
    main(args.workers, args.cores_per_worker, args.hours, args.first_core)
