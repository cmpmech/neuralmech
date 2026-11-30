"""level 4 pilot: test-time training of a small open model on P1 by expert iteration.

Each round samples programs from the current model for parents drawn from a program
database, scores them with the harness on the train split, and (arm rl) fine-tunes
a LoRA adapter on the best valid samples of the round (--select rank, the default) or on the
samples that beat their parent (--select parent, the first pilot). The control arm runs the
same loop without training, so both see the same number of samples. A rerun resumes from the
last finished round (state.json).

usage: rl_pilot.py --arm rl|control [--rounds 15] [--samples 64] [--model Qwen/Qwen3-4B]
       rl_pilot.py --phase generate|train ... (internal, one process per phase so the GPU
       memory of vLLM and of training are never held at once; PHASE_PYTHON is the venv with
       vLLM and peft, the loop itself runs in the venv the candidates need)
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))

PROBLEM = "p1_integration"
TOLS = [1e-3, 1e-6]
PENALTY = -3.0
PROMPT = (
    "{task}\n\nCurrent program (score {score:.2f}; the score is the mean log2 speedup over the "
    "naive program across both tolerances, {penalty} for a tolerance that fails):\n\n```python\n"
    "{program}\n```\n\nEvaluation feedback:\n{feedback}\n\n{instruction}"
)
INSTRUCTION = {
    "rewrite": "Write an improved, faster version that stays within the tolerances. Answer with the "
               "complete program in one ```python code block.",
    "edit": "Make one focused change that makes the program faster while it stays within the "
            "tolerances; keep everything else, including how the instance is read, as it is. Answer "
            "with the complete program in one ```python code block.",
}
REPAIR = (
    "Evaluation of this program on the training instances:\n{feedback}\n\nFix it so that it runs and "
    "stays within the tolerances. Answer with the complete program in one ```python code block."
)


def extract(text):
    import re

    blocks = re.findall(r"```python\n(.*?)```", text.split("</think>")[-1], re.S)
    return max(blocks, key=len) if blocks else None


def evaluate(code, workdir, cores):
    """combined score and feedback of a program on the train split (the validation split costs 5x more)."""
    import harness

    path = workdir / f"p_{uuid.uuid4().hex}.py"  # identical programs are scored in parallel
    path.write_text(code)
    baselines = json.loads((BASE_DIR / PROBLEM / "baselines.json").read_text())["train"]
    train = harness.run(path, PROBLEM, "train", TOLS, cores, 1, 300)  # one thread: spin-waiting inflated cpu time 4x
    scores, lines = [], []
    for tol in map(str, TOLS):
        t = train["per_tol"].get(tol, {})
        ok = t.get("valid") and t.get("cpu", 0) > 0
        scores.append(max(min(math.log2(baselines[tol] / t["cpu"]), 10), PENALTY) if ok else PENALTY)
        lines.append(f"tol {tol}: valid {bool(ok)}, cpu {t.get('cpu', 0):.2f} s, max rel error {t.get('max_rel_error')}")
    errors = [row["error"] for row in train["results"] if row.get("error")]
    if errors:
        lines.append("first error: " + errors[0].splitlines()[0][:300])
    path.unlink()
    return sum(scores) / len(scores), "\n".join(lines)


def run_phase(args, **kw):
    argv = [os.environ.get("PHASE_PYTHON", sys.executable), __file__, "--phase", kw.pop("phase"), "--model", args.model]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    subprocess.run(argv, check=True)


def generate(model, adapter, prompts_file, out_file, think, max_tokens):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    prompts = json.loads(Path(prompts_file).read_text())
    max_tokens = max_tokens or (14000 if think else 8192)
    llm = LLM(model, enable_lora=True, max_lora_rank=32, max_model_len=max(20480, max_tokens + 8192), gpu_memory_utilization=0.88,
              kv_cache_dtype="fp8", enforce_eager=True)  # cuda graph warm-up took 300 s per round
    messages = [p if isinstance(p, list) else [dict(role="user", content=p)] for p in prompts]
    # Qwen3's recommended sampling (the 4B pilot used temperature 1.0, top_p 0.95 without thinking)
    params = SamplingParams(temperature=0.6 if think else 0.7, top_p=0.95 if think else 0.8, top_k=20,
                            max_tokens=max_tokens)
    lora = LoRARequest("adapter", 1, adapter) if adapter and Path(adapter).exists() else None
    outputs = llm.chat(messages, params, lora_request=lora, chat_template_kwargs=dict(enable_thinking=bool(think)))
    Path(out_file).write_text(json.dumps([o.outputs[0].text for o in outputs]))


def train(model, adapter, data_file, out_dir, think, cap):
    import torch
    from torch.utils.checkpoint import checkpoint
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(model)
    base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    base.enable_input_require_grads()
    if adapter and Path(adapter).exists():
        net = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    else:
        config = LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM")
        net = get_peft_model(base, config)
    net.train()  # gradient checkpointing is off in eval mode
    body, head_layer = net.get_base_model().model, net.get_output_embeddings()

    def chunk_loss(h, t):
        return torch.nn.functional.cross_entropy(head_layer(h).float(), t, reduction="sum")

    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=5e-5)
    data = json.loads(Path(data_file).read_text())
    random.Random(0).shuffle(data)
    for prompt, completion in data:
        messages = prompt if isinstance(prompt, list) else [dict(role="user", content=prompt)]
        head = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=bool(think))
        ids = tokenizer(head + completion + tokenizer.eos_token, return_tensors="pt").input_ids.cuda()
        if ids.shape[1] > cap:  # 4B: 10k tokens peak at 14.0 GB
            continue
        start = len(tokenizer(head).input_ids)
        hidden = body(input_ids=ids).last_hidden_state[0, start - 1 : -1]
        target = ids[0, start:]
        # full-vocabulary logits of a long completion do not fit the card: loss in recomputed chunks
        loss = sum(checkpoint(chunk_loss, hidden[i : i + 1024], target[i : i + 1024], use_reentrant=False)
                   for i in range(0, len(target), 1024)) / len(target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    net.save_pretrained(out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="loop")
    parser.add_argument("--arm", default="rl")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--prompts", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--think", type=int, default=0)
    parser.add_argument("--select", choices=["rank", "parent"], default="rank")
    parser.add_argument("--top", type=int, default=8)  # rank: samples trained on per round
    parser.add_argument("--first-core", type=int, default=2)
    parser.add_argument("--repair", type=int, default=0)  # 1: one fix attempt per failed sample
    parser.add_argument("--mutation", choices=["rewrite", "edit"], default="rewrite")
    parser.add_argument("--init-adapter", default="")  # warm start (rl_warmstart.py), used by both arms
    parser.add_argument("--max-tokens", type=int, default=0)  # 0: 14000 with thinking, 8192 without
    parser.add_argument("--train-cap", type=int, default=11000)  # longer training examples are skipped
    args = parser.parse_args()

    if args.phase == "generate":
        generate(args.model, args.adapter, args.prompts, args.out, args.think, args.max_tokens)
    elif args.phase == "train":
        train(args.model, args.adapter, args.data, args.out, args.think, args.train_cap)
    else:
        out = BASE_DIR / "rl" / args.arm
        out.mkdir(parents=True, exist_ok=True)
        log = open(out / "log.jsonl", "a")
        task = (BASE_DIR / PROBLEM / "task.md").read_text()
        initial = (BASE_DIR / PROBLEM / "initial.py").read_text()
        rng = random.Random(0)
        if (out / "state.json").exists():
            state = json.loads((out / "state.json").read_text())
            start, database, data, adapter = state["k"], state["database"], state["data"], state["adapter"]
            rng.setstate((state["rng"][0], tuple(state["rng"][1]), state["rng"][2]))
        else:
            score, feedback = evaluate(initial, out, [args.first_core])
            start, database, data, adapter = 0, [dict(code=initial, score=score, feedback=feedback)], [], args.init_adapter
        for k in range(start, args.rounds):
            tic = time.time()
            ranked = sorted(database, key=lambda p: -p["score"])
            parents = [ranked[i % min(3, len(ranked))] if rng.random() < 0.7 else rng.choice(database)
                       for i in range(args.samples)]
            prompts = [PROMPT.format(task=task, score=p["score"], penalty=PENALTY, program=p["code"],
                                     feedback=p["feedback"], instruction=INSTRUCTION[args.mutation]) for p in parents]
            (out / "prompts.json").write_text(json.dumps(prompts))
            run_phase(args, phase="generate", think=args.think, max_tokens=args.max_tokens, adapter=adapter, prompts=out / "prompts.json",
                      out=out / "completions.json")
            completions = json.loads((out / "completions.json").read_text())
            codes = [extract(c) for c in completions]
            print(f"round {k}: generated {sum(c is not None for c in codes)} programs in {time.time() - tic:.0f} s", flush=True)

            def score_one(item):
                i, code, parent_code = item
                if code is None:
                    return PENALTY, "no code block"
                if code.strip() == parent_code.strip():
                    return PENALTY, "unchanged: the program is identical to the current one"
                cores = [args.first_core + i % args.workers]
                try:
                    return evaluate(code, out, cores)
                except Exception as e:  # noqa: BLE001
                    return PENALTY, f"{type(e).__name__}: {e}"

            with ThreadPoolExecutor(args.workers) as pool:
                scored = list(pool.map(score_one, [(i, c, p["code"]) for i, (c, p) in enumerate(zip(codes, parents))]))
            # (parent, prompt or conversation, completion, code, score, feedback, repaired)
            samples = [(p, pr, co, c, sc, fb, False) for p, pr, co, c, (sc, fb) in zip(parents, prompts, completions, codes, scored)]
            failed = [smp for smp in samples if smp[4] <= PENALTY]
            if args.repair and failed:  # one fix attempt per failed sample, with its first error
                convs = [[dict(role="user", content=pr), dict(role="assistant", content=co.split("</think>")[-1].strip()),
                          dict(role="user", content=REPAIR.format(feedback=fb))] for _, pr, co, _, _, fb, _ in failed]
                (out / "prompts.json").write_text(json.dumps(convs))
                run_phase(args, phase="generate", think=args.think, max_tokens=args.max_tokens, adapter=adapter, prompts=out / "prompts.json",
                          out=out / "repairs.json")
                repairs = json.loads((out / "repairs.json").read_text())
                rcodes = [extract(c) for c in repairs]
                with ThreadPoolExecutor(args.workers) as pool:
                    rscored = list(pool.map(score_one, [(i, c, smp[0]["code"]) for i, (c, smp) in enumerate(zip(rcodes, failed))]))
                samples += [(smp[0], conv, co, c, sc, fb, True)
                            for smp, conv, co, c, (sc, fb) in zip(failed, convs, repairs, rcodes, rscored)]
            (out / f"samples_{k}.json").write_text(json.dumps(
                [dict(parent=p["score"], score=sc, feedback=fb, code=c, repaired=r) for p, _, _, c, sc, fb, r in samples]))
            gains, picked = [], []
            for parent, prompt, completion, code, s, fb, _ in samples:
                if code is None or s <= PENALTY:
                    continue
                database.append(dict(code=code, score=s, feedback=fb))
                if s > parent["score"] + 0.05:
                    gains.append(s - parent["score"])
                    if args.select == "parent":
                        picked.append((s, prompt, completion))
                if args.select == "rank" and code.strip() != parent["code"].strip():
                    picked.append((s, prompt, completion))
            if args.select == "rank":
                picked = sorted(picked, key=lambda r: -r[0])[:args.top]
            data += [(prompt, completion) for _, prompt, completion in picked]
            if args.arm.startswith("rl") and data:
                (out / "data.json").write_text(json.dumps(data[-256:]))
                new = out / f"adapter_{k}"
                run_phase(args, phase="train", think=args.think, train_cap=args.train_cap, adapter=adapter, data=out / "data.json", out=new)
                adapter = str(new)
            best = max(database, key=lambda p: p["score"])
            (out / "best.py").write_text(best["code"])
            record = dict(round=k, seconds=time.time() - tic, best=best["score"],
                          mean=sum(s for s, _ in scored) / len(scored),
                          valid=sum(s > PENALTY for s, _ in scored),
                          repaired=sum(smp[6] and smp[4] > PENALTY for smp in samples), improvements=len(gains),
                          trained=len(picked), data=len(data))
            log.write(json.dumps(record) + "\n")
            log.flush()
            (out / "state.json").write_text(json.dumps(dict(k=k + 1, database=database, data=data, adapter=adapter,
                                                         rng=rng.getstate())))
            print(record, flush=True)
