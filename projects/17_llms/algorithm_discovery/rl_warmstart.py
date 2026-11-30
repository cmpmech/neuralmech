"""warm start for the level 4 RL run: LoRA-fine-tune the base model on improvement pairs built from
valid P1 programs of another open model (gpt-oss-20b), in the prompt format of rl_pilot.py.

Pairs: the starting program -> each valid program, and every valid program -> every faster one.
usage: rl_warmstart.py --programs rl/warmstart_programs.json --out rl/warm_adapter [--epochs 3]
"""

import argparse
import json
import random
import types
from pathlib import Path

from rl_pilot import BASE_DIR, INSTRUCTION, PENALTY, PROMPT, PROBLEM, evaluate, run_phase

parser = argparse.ArgumentParser()
parser.add_argument("--programs", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--model", default="Qwen/Qwen3-8B")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--core", type=int, default=16)
args = parser.parse_args()

work = Path(args.out).parent / "warmstart"
work.mkdir(parents=True, exist_ok=True)
task = (BASE_DIR / PROBLEM / "task.md").read_text()
programs = [dict(code=(BASE_DIR / PROBLEM / "initial.py").read_text())] + json.loads(Path(args.programs).read_text())
for p in programs:
    p["score"], p["feedback"] = evaluate(p["code"], work, [args.core])
    print(f"{p.get('source', 'initial')}: score {p['score']:.2f}", flush=True)
valid = [p for p in programs[1:] if p["score"] > PENALTY]
pairs = [(programs[0], b) for b in valid] + [(a, b) for a in valid for b in valid if b["score"] > a["score"] + 0.1]
data = [(PROMPT.format(task=task, score=a["score"], penalty=PENALTY, program=a["code"], feedback=a["feedback"],
                       instruction=INSTRUCTION["rewrite"]), f"```python\n{b['code'].strip()}\n```") for a, b in pairs]
data = data * args.epochs
random.Random(0).shuffle(data)
(work / "data.json").write_text(json.dumps(data))
(work / "programs_scored.json").write_text(json.dumps(programs))
print(f"{len(valid)} valid programs, {len(pairs)} pairs, {len(data)} training steps", flush=True)
run_phase(types.SimpleNamespace(model=args.model), phase="train", think=0, train_cap=11000, adapter="",
          data=work / "data.json", out=args.out)
print(f"adapter saved to {args.out}", flush=True)
