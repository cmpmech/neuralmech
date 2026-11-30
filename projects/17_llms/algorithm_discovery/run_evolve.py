"""run (or resume) an OpenEvolve search on a problem with one model.

usage: run_evolve.py <problem> <model> <run name> --iterations N
model: vllm:<served name> (OpenAI-compatible server behind the local tunnel) or
claude:<opus|sonnet> (claude -p on the subscription, inside the docker sandbox).
"""

import argparse
import os
import subprocess
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).parent.resolve()
RUNS_DIR = (BASE_DIR / "../../../results/algorithm_discovery/evolve").resolve()
OPENEVOLVE = Path.home() / ".venvs/openevolve/bin/openevolve-run"

SYSTEM = (
    "You improve a Python program by proposing changes to it. The program solves the task "
    "below; it is scored on hidden instances, and the score rewards speed only while the "
    "result stays within the tolerance on every instance.\n\n{task}"
)


def config(problem, model, iterations):
    llm = dict(temperature=0.8, max_tokens=16000, timeout=900, retries=2)
    small = os.environ.get("VLLM_SMALL") == "1"  # a 16 GB card leaves room for one 16k-token context
    if model.startswith("vllm:"):
        llm.update(api_base=os.environ.get("VLLM_BASE", "http://127.0.0.1:8017/v1"), api_key="${VLLM_API_KEY}",
                   reasoning_effort="medium", max_tokens=6000 if small else 12000,
                   models=[dict(name=model[5:], weight=1.0)])
    else:  # wrappers/claude caps each call at 900 s and waits out usage limits, hence the long timeout
        llm.update(provider="claude_code", timeout=108000,
                   models=[dict(name=model[7:], weight=1.0, timeout=108000, max_budget_usd=20.0)])
    task = (BASE_DIR / problem / "task.md").read_text()
    return dict(
        max_iterations=iterations,
        checkpoint_interval=5,
        random_seed=42,
        diff_based_evolution=True,
        max_code_length=30000,
        llm=llm,
        prompt=dict(system_message=SYSTEM.format(task=task), num_top_programs=1 if small else 3,
                    num_diverse_programs=1 if small else 2, include_artifacts=True),
        database=dict(population_size=300, archive_size=60, num_islands=4, migration_interval=40,
                      feature_dimensions=["complexity", "diversity"], random_seed=42),
        evaluator=dict(timeout=3000, max_retries=1, cascade_evaluation=False,
                       parallel_evaluations=int(os.environ.get("PARALLEL", "2"))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem")
    parser.add_argument("model")
    parser.add_argument("run")
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()

    out = RUNS_DIR / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config(args.problem, args.model, args.iterations)))
    env = dict(os.environ, PROBLEM=args.problem)
    if args.model.startswith("claude:"):
        env["PATH"] = f"{BASE_DIR / 'wrappers'}:{env['PATH']}"
        env["CLAUDE_BOX"] = str(out / "box")
    command = [str(OPENEVOLVE), str(BASE_DIR / args.problem / "initial.py"),
               str(BASE_DIR / "openevolve_evaluator.py"), "--config", str(out / "config.yaml"),
               "--output", str(out), "--iterations", str(args.iterations)]
    checkpoints = sorted((out / "checkpoints").glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[1]))
    if checkpoints:
        command += ["--checkpoint", str(checkpoints[-1])]
    subprocess.run(command, env=env, check=True)
