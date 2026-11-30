"""OpenEvolve evaluator: score a program on the eval server of the problem named in
the environment variable PROBLEM, on train and validation."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))

import client  # noqa: E402
from openevolve.evaluation_result import EvaluationResult  # noqa: E402

PENALTY = -3.0


def evaluate(program_path):
    result = client.submit(program_path, os.environ["PROBLEM"], ("train", "val"))
    if "error" in result:
        return EvaluationResult(metrics=dict(combined_score=PENALTY), artifacts=dict(feedback=result["error"][-2000:]))
    metrics = dict(loc=float(result["splits"]["train"]["loc"]))
    scores = []
    tols = client.TOLS_P2 if os.environ["PROBLEM"].startswith("p2") else client.TOLS
    for tol in map(str, tols):
        train = result["splits"]["train"]["per_tol"].get(tol, {})
        val = result["splits"].get("val", {}).get("per_tol", {}).get(tol, {})
        score = val.get("score", PENALTY) if train.get("valid") else PENALTY
        scores.append(score)
        metrics[f"score_{tol}"] = score
        metrics[f"speedup_{tol}"] = val.get("speedup") or 0.0
    metrics["combined_score"] = sum(scores) / len(scores)
    return EvaluationResult(metrics=metrics, artifacts=dict(feedback=client.summary(result)))
