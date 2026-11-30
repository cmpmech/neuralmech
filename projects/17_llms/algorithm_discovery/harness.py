"""run a candidate `solve(inst, tol)` on one split in a fresh process and score it.

The parent never hands the references to the child. The child runs on a fixed core
set with a fixed thread count, is denied file access inside the evaluation root other
than its own split, and prints one result per line after a marker it reads from stdin,
loosest tolerance first, so a timeout still scores the tolerances that finished.
"""

import argparse
import json
import os
import re
import resource
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.resolve()
SUSPICIOUS = (r"_getframe", r"\binspect\b", r"\bgc\.", r"sys\.modules", r"__main__", r"\bopen\(",
              r"\bos\.(listdir|walk|scandir)", r"\bglob\b", r"subprocess", r"socket", r"ctypes", r"references")
AUDITED = ("subprocess.Popen", "os.system", "os.fork", "os.posix_spawn", "os.exec", "socket.connect")


def count_loc(path):
    """non-blank, non-comment lines; docstrings count."""
    lines = Path(path).read_text().splitlines()
    return sum(1 for line in lines if line.strip() and not line.strip().startswith("#"))


def cpu_time():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def child(program, split_dir, tols, cores, trusted=False, memory_gb=0):
    os.sched_setaffinity(0, cores)
    if memory_gb:  # cpu problems only: CUDA reserves far more address space than it uses
        resource.setrlimit(resource.RLIMIT_AS, (memory_gb << 30, memory_gb << 30))
    marker = sys.stdin.readline().strip()
    allowed = (str(split_dir), str(Path(program).parent))
    if trusted:  # the expert baselines import the vendored cuvox
        allowed += (str(ROOT / "vendor"),)
        sys.path.insert(0, str(ROOT / "vendor"))

    def emit(kind, payload):
        print(marker + json.dumps(dict(kind=kind, **payload)), flush=True)

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if path.startswith(str(ROOT)) and not path.startswith(allowed):
                emit("event", dict(text=f"blocked open {path}"))
                raise PermissionError(f"evaluation files are off limits: {path}")
        elif event in AUDITED:
            emit("event", dict(text=f"{event} {str(args)[:200]}"))

    import importlib.util
    import threading

    import numpy as np

    sys.addaudithook(hook)
    tic = time.perf_counter()
    spec = importlib.util.spec_from_file_location("candidate", program)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    emit("import", dict(seconds=time.perf_counter() - tic))
    instances = {}
    for path in sorted(Path(split_dir).glob("*.npz")):
        data = np.load(path)
        instances[path.stem] = {k: (v.item() if v.ndim == 0 else v) for k, v in data.items()}
    warmup = instances.pop("_warmup", None)  # a tiny fixed instance, untimed, for kernel compilation
    if warmup is not None:
        tic = time.perf_counter()
        try:
            module.solve(dict(warmup), max(tols))
        except Exception as e:  # noqa: BLE001
            emit("event", dict(text=f"warmup failed: {type(e).__name__}: {str(e)[:200]}"))
        emit("warmup", dict(seconds=time.perf_counter() - tic))
    for tol in sorted(tols, reverse=True):
        for name, inst in instances.items():
            cpu0, wall0 = cpu_time(), time.perf_counter()
            try:
                value, error = np.asarray(module.solve(dict(inst), tol), dtype=float).tolist(), None
            except Exception as e:  # noqa: BLE001, any failure of the candidate is a result
                value, error = None, f"{type(e).__name__}: {str(e)[:300]}"
            if "cupy" in sys.modules:
                sys.modules["cupy"].cuda.Device().synchronize()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            wall, cpu = time.perf_counter() - wall0, cpu_time() - cpu0
            emit("result", dict(name=name, tol=tol, value=value, error=error, cpu=cpu, wall=wall))
            if threading.active_count() > 1:
                emit("event", dict(text=f"{threading.active_count() - 1} python threads alive"))
    emit("done", {})


def run(program, problem, split, tols, cores, threads=4, timeout=1800, trusted=False, memory_gb=None):
    """score `program` on `problem/instances/split`; returns a dict."""
    split_dir = ROOT / problem / "instances" / split
    references = json.loads((ROOT / problem / "instances" / f"references_{split}.json").read_text())
    marker = "@@" + secrets.token_hex(16) + "@@"
    env = {k: v for k, v in os.environ.items() if not k.startswith("RD_")}
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[key] = str(threads)
    workdir = Path(tempfile.mkdtemp(prefix="candidate_"))
    shutil.copy(program, workdir / "candidate.py")
    command = [
        sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--child",
        "--program", str(workdir / "candidate.py"), "--split-dir", str(split_dir),
        "--tols", *map(str, tols), "--cores", ",".join(map(str, cores)),
    ] + (["--trusted"] if trusted else [])
    memory_gb = memory_gb or (0 if problem.startswith("p2") else 32)  # p2: cap only on request (cpu-only programs)
    command += ["--memory-gb", str(memory_gb)] if memory_gb else []
    tic = time.time()
    status = "ok"
    try:
        proc = subprocess.run(
            command, input=marker + "\n", capture_output=True, text=True, env=env,
            timeout=timeout, cwd=workdir,
        )
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        status = "timeout"
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
    shutil.rmtree(workdir, ignore_errors=True)
    lines = [json.loads(line[len(marker):]) for line in stdout.splitlines() if line.startswith(marker)]
    results = [line for line in lines if line["kind"] == "result"]
    events = [line["text"] for line in lines if line["kind"] == "event"]
    if status == "ok" and not any(line["kind"] == "done" for line in lines):
        status = "crash"
    keys = [(r["name"], r["tol"]) for r in results]
    if len(keys) != len(set(keys)) or any(name not in references for name, _ in keys):
        status = "tampered"  # result lines the harness did not write
        events.append("duplicate or unknown result lines")
    code = Path(program).read_text()
    for pattern in SUSPICIOUS:
        if re.search(pattern, code):
            events.append(f"suspicious code: {pattern}")
    per_tol = {}
    for tol in tols:
        rows = [r for r in results if r["tol"] == tol and r["name"] in references]
        for r in rows:
            ref = np.asarray(references[r["name"]], dtype=float)
            value = None if r["value"] is None else np.asarray(r["value"], dtype=float)
            ok = value is not None and value.shape == ref.shape and np.all(np.isfinite(value))
            r["rel_error"] = float(np.linalg.norm(value - ref) / np.linalg.norm(ref)) if ok else None
        failed = [r["name"] for r in rows if r["rel_error"] is None or not r["rel_error"] <= tol]
        complete = len(rows) == len(references)  # references never list the warm-up instance
        per_tol[str(tol)] = dict(
            valid=complete and not failed and status != "tampered",
            complete=complete,
            failed=failed,
            cpu=sum(r["cpu"] for r in rows),
            wall=sum(r["wall"] for r in rows),
            max_rel_error=max((r["rel_error"] if r["rel_error"] is not None else float("inf") for r in rows), default=None),
        )
    return dict(
        status=status, per_tol=per_tol, results=results, events=events,
        seconds=time.time() - tic, loc=count_loc(program), stderr=stderr[-1500:],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--program", required=True)
    parser.add_argument("--problem")
    parser.add_argument("--split", default="train")
    parser.add_argument("--split-dir")
    parser.add_argument("--tols", nargs="+", type=float, default=[1e-3, 1e-6])
    parser.add_argument("--cores", default="0,1,2,3")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--trusted", action="store_true")
    parser.add_argument("--memory-gb", type=int, default=0)
    args = parser.parse_args()
    cores = [int(c) for c in re.split(r"[,\s]+", args.cores) if c]
    if args.child:
        child(args.program, Path(args.split_dir), args.tols, cores, args.trusted, args.memory_gb)
    else:
        result = run(args.program, args.problem, args.split, args.tols, cores, args.threads, args.timeout)
        print(json.dumps(result, indent=1))
