"""level 1: k independent programs from one prompt per model, without any feedback.

usage: one_shot.py <problem> <model> <run name> [--k 8]
model: claude:<opus|sonnet>, codex, or vllm:<served name>. Each sample is evaluated on
train and validation; samples and results go to results/algorithm_discovery/one_shot/.
"""

import argparse
import json
import os
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import client

BASE_DIR = Path(__file__).parent.resolve()
RUNS_DIR = (BASE_DIR / "../../../results/algorithm_discovery/one_shot").resolve()
PROMPT = (
    "{task}\n\nThe naive starting program initial.py:\n\n```python\n{initial}\n```\n\n"
    "Write the fastest solve.py you can that stays within the tolerance on every hidden "
    "instance. You cannot run or test anything. Answer with the complete program in a single "
    "```python code block."
)


def sample(model, prompt, box):
    if model.startswith("claude:"):
        argv = [str(BASE_DIR / "sandbox.sh"), str(box), "10", "claude", "-p", "--model", model[7:],
                "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--output-format", "text"]
        return subprocess.run(argv, input=prompt, capture_output=True, text=True, timeout=3600).stdout
    if model == "codex":
        argv = [str(BASE_DIR / "sandbox.sh"), str(box), "10", "codex", "exec", "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox", "-m", "gpt-6.2-sol",
                "-c", "model_reasoning_effort=high", "-"]
        return subprocess.run(argv, input=prompt, capture_output=True, text=True, timeout=3600).stdout
    request = urllib.request.Request(
        os.environ.get("VLLM_BASE", "http://127.0.0.1:8017/v1") + "/chat/completions",
        data=json.dumps(dict(model=model[5:], messages=[dict(role="user", content=prompt)],
                             max_tokens=int(os.environ.get("ONESHOT_MAX_TOKENS", 20000)), temperature=0.8)).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"},
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem")
    parser.add_argument("model")
    parser.add_argument("run")
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()

    out = RUNS_DIR / args.run
    out.mkdir(parents=True, exist_ok=True)
    task = (BASE_DIR / args.problem / "task.md").read_text()
    initial = (BASE_DIR / args.problem / "initial.py").read_text()
    prompt = PROMPT.format(task=task, initial=initial)

    def one(i):
        path = out / f"sample_{i}.py"
        if not path.exists():
            text = sample(args.model, prompt, out / f"box_{i}") or ""  # vllm: None when reasoning used all tokens
            (out / f"sample_{i}.txt").write_text(text)
            blocks = re.findall(r"```python\n(.*?)```", text, re.S)
            path.write_text(max(blocks, key=len) if blocks else "raise RuntimeError('no code block')\n")
        result = client.submit(path, args.problem, ("train", "val"))
        (out / f"sample_{i}.json").write_text(json.dumps(result))
        print(f"sample {i}: " + client.summary(result).splitlines()[1], flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, range(args.k)))
