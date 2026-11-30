"""forward evaluation requests of sandboxed agents to the eval servers.

An agent drops `box/outbox/<name>.py`; the relay submits it for its run's problem and
writes the readable summary to `box/inbox/<name>.txt` and the full result to
`evals/<name>.json`, which the sandbox cannot see.
"""

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import client

RUNS_DIR = (Path(__file__).parent / "../../../results/algorithm_discovery/runs").resolve()


def handle(run_dir, request):
    problem = json.loads((run_dir / "run.json").read_text())["problem"]
    name = request.stem
    try:
        result = client.submit(request, problem, ("train", "val"))
        text = client.summary(result)
    except Exception:  # noqa: BLE001, the agent gets the error instead of hanging
        result, text = None, "evaluation failed:\n" + traceback.format_exc()[-1500:]
    (run_dir / "evals").mkdir(exist_ok=True)
    (run_dir / "evals" / f"{name}.py").write_text(request.read_text())
    if result is not None:
        (run_dir / "evals" / f"{name}.json").write_text(json.dumps(result))
    tmp = run_dir / "box" / "inbox" / f"{name}.tmp"
    tmp.write_text(text)
    tmp.rename(run_dir / "box" / "inbox" / f"{name}.txt")
    request.unlink()
    print(f"{time.strftime('%H:%M:%S')} {run_dir.name} {name}", flush=True)


pool = ThreadPoolExecutor(8)
pending = set()
while True:
    for request in RUNS_DIR.glob("*/box/outbox/*.py"):
        if request not in pending:
            pending.add(request)
            pool.submit(handle, request.parents[2], request)
    time.sleep(1)
