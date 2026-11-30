"""run a coding agent on a problem in the docker sandbox for a fixed wall-clock budget.

usage: run_agent.py <agent> <problem> <run name> [--hours 4] [--cores 12,13]
The agent is restarted with a continue prompt whenever it ends its turn early.
Transcripts go to runs/<run>/transcript_<k>.jsonl, outside the sandbox.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
RUNS_DIR = (BASE_DIR / "../../../results/algorithm_discovery/runs").resolve()

FIRST = (
    "You are working autonomously in this directory; there is no human to ask. Read task.md, "
    "which defines the task and the rules. initial.py is the naive starting program and solve.py "
    "your working copy of it. instances/train/ holds the visible instances and their reference "
    "values. `python evaluate.py solve.py` evaluates a program on the evaluation server: it prints "
    "per-instance results on the visible instances and a summary on hidden validation instances. "
    "One evaluation takes 1 to 10 minutes, so give the command a long timeout. Make solve.py as "
    "fast as possible while it stays valid at both tolerances on hidden instances. You have "
    "{hours} hours of wall-clock time in total; keep improving until then. Whatever is in "
    "solve.py at the end is your result."
)
SIMPLIFY = (
    "You are working autonomously in this directory; there is no human to ask. Read task.md, "
    "which defines the task and the rules. solve.py is a fast program that solves it; it is valid "
    "on hidden instances and takes {seconds} on the validation instances. Make it as short and "
    "readable as possible (fewest non-blank, non-comment lines) while it stays valid at both "
    "tolerances and at most 10 % slower. Remove dead code, special cases that do not pay off, and "
    "unneeded options; keep the algorithm recognizable. `python evaluate.py solve.py` evaluates a "
    "program on the evaluation server (1 to 10 minutes, give it a long timeout). You have {hours} "
    "hours of wall-clock time. Whatever is in solve.py at the end is your result."
)
CONTINUE = (
    "Continue improving solve.py. {left} of your wall-clock budget are left. Whatever is in "
    "solve.py at the end is your result."
)


def command(agent, prompt, first, box=None, seconds=0):
    if agent == "oss":
        (box / "prompt.txt").write_text(prompt)
        shutil.copy(BASE_DIR / "mini_agent.py", box / "mini_agent.py")
        return ["python", str(box / "mini_agent.py"), "--base", os.environ.get("VLLM_BASE", "http://127.0.0.1:8017/v1"),
                "--model", "openai/gpt-oss-20b", "--seconds", str(int(seconds)), "--prompt", str(box / "prompt.txt"),
                *(["--keep", "30000", "--max-out", "4000"] if os.environ.get("VLLM_SMALL") == "1" else [])]
    if agent == "claude":
        cmd = ["claude", "-p", prompt, "--model", "opus", "--effort", "high",
               "--output-format", "stream-json", "--verbose", "--setting-sources", "",
               "--strict-mcp-config", "--permission-mode", "bypassPermissions",
               "--disallowedTools", "WebSearch", "WebFetch"]
        return cmd if first else cmd + ["--continue"]
    model = ["-m", "gpt-6.2-sol"]
    if agent == "codex-oss":
        model = ["-m", "openai/gpt-oss-20b", "-c", "model_provider=vllm",
                 "-c", 'model_providers.vllm={name="vllm", base_url="' + os.environ.get("VLLM_BASE", "http://127.0.0.1:8017/v1") + '", '
                       'env_key="VLLM_API_KEY", wire_api="responses"}']
    flags = ["--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox", "--json",
             "-c", "model_reasoning_effort=high", *model]
    if first:
        return ["codex", "exec", *flags, prompt]
    return ["codex", "exec", "resume", "--last", *flags, prompt]


def prepare(run_dir, problem, start=None):
    work = run_dir / "box" / "work"
    work.mkdir(parents=True)
    source = BASE_DIR / problem
    shutil.copy(source / "task.md", work)
    shutil.copy(source / "initial.py", work)
    shutil.copy(start or source / "initial.py", work / "solve.py")
    shutil.copy(BASE_DIR / "evaluate.py", work)
    (work / "instances").mkdir()
    shutil.copytree(source / "instances" / "train", work / "instances" / "train")
    shutil.copy(source / "instances" / "references_train.json", work / "instances" / "train")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("agent", choices=["claude", "codex", "codex-oss", "oss"])
    parser.add_argument("problem")
    parser.add_argument("run")
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--cores", default="12,13")
    parser.add_argument("--simplify", help="start program to shorten instead of initial.py")
    parser.add_argument("--seconds", default="", help="its validation time, for the simplify prompt")
    args = parser.parse_args()

    run_dir = RUNS_DIR / args.run
    if not run_dir.exists():
        prepare(run_dir, args.problem, args.simplify)
        (run_dir / "run.json").write_text(json.dumps(dict(vars(args), started=time.time())))
    started = json.loads((run_dir / "run.json").read_text())["started"]
    budget = 3600 * args.hours
    k = len(list(run_dir.glob("transcript_*.jsonl")))
    quick = 0  # invocations in a row that ended within a minute, e.g. an exhausted quota
    while time.time() - started < budget - 60 and quick < 3:
        left = budget - (time.time() - started)
        gpu = (" This sandbox has no GPU: GPU code can only be run through evaluate.py, whose server "
               "has an NVIDIA GPU.") if args.problem.startswith("p2") else ""
        first = SIMPLIFY.format(hours=args.hours, seconds=args.seconds) if args.simplify else FIRST.format(hours=args.hours)
        prompt = first + gpu if k == 0 else CONTINUE.format(
            left=f"{int(left // 3600)} h {int(left % 3600 // 60)} min")
        argv = [str(BASE_DIR / "sandbox.sh"), str(run_dir / "box"), args.cores,
                *command(args.agent, prompt, k == 0, run_dir / "box", left)]
        print(f"{time.strftime('%H:%M:%S')} {args.run}: invocation {k}, {left / 60:.0f} min left", flush=True)
        tic = time.time()
        with open(run_dir / f"transcript_{k}.jsonl", "w") as log:
            try:
                subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=left)
            except subprocess.TimeoutExpired:  # killing the docker client leaves the container running
                ids = subprocess.run(["docker", "ps", "-q", "--filter", f"name=agent_{args.run}_"],
                                     capture_output=True, text=True).stdout.split()
                subprocess.run(["docker", "kill", *ids], capture_output=True)
        k += 1
        quick = quick + 1 if time.time() - tic < 60 else 0
        if quick:
            time.sleep(300)
    shutil.copy(run_dir / "box" / "work" / "solve.py", run_dir / "final.py")
    print(f"{time.strftime('%H:%M:%S')} {args.run}: budget used, final.py saved", flush=True)
