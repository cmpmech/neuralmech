"""minimal bash-tool coding agent on vLLM's Responses API, the open-model coding agent of
level 2 (Codex CLI's tool schema is not accepted by vLLM, and gpt-oss only calls tools
natively, never in plain text).

Runs inside the sandbox: every bash call of the model is executed and its output returned,
until the wall-clock budget ends; a turn without a call gets a continue prompt.
usage: mini_agent.py --base URL --model NAME --seconds S --prompt FILE (log as JSON lines on stdout)
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

INSTRUCTIONS = (
    "You are an autonomous coding agent. Use the bash tool to read files, write files (heredocs "
    "or Python) and run programs; give long commands a timeout. Keep working until the time is up."
)
TOOLS = [dict(type="function", name="bash", description="Run a bash command in the working directory; returns its output.",
              parameters=dict(type="object", properties=dict(command=dict(type="string")), required=["command"]))]


def respond(base, model, items):
    body = dict(model=model, instructions=INSTRUCTIONS, input=items, tools=TOOLS, max_output_tokens=args.max_out)
    request = urllib.request.Request(base + "/responses", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "none")})
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read())["output"]


parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--seconds", type=float, required=True)
parser.add_argument("--prompt", required=True)
parser.add_argument("--keep", type=int, default=120_000)  # characters of history sent, besides the task
parser.add_argument("--max-out", type=int, default=8000)
args = parser.parse_args()

stop = time.time() + args.seconds
task = [dict(role="user", content=open(args.prompt).read())]
turns = []  # each turn: the model's output items and the tool outputs or a continue prompt
log = sys.stdout
while time.time() < stop - 30:
    while sum(len(json.dumps(t)) for t in turns) > args.keep:
        turns = turns[1:]
    try:
        output = respond(args.base, args.model, task + [i for t in turns for i in t])
    except urllib.error.HTTPError as e:
        log.write(json.dumps(dict(type="error", text=f"{e}: {e.read().decode(errors='replace')[:1000]}")) + "\n")
        log.flush()
        if e.code == 400 and turns:  # e.g. context overflow: forget the oldest turn and retry
            turns = turns[1:]
        time.sleep(5)
        continue
    except Exception as e:  # noqa: BLE001, a failed request is logged and retried
        log.write(json.dumps(dict(type="error", text=str(e)[:500])) + "\n")
        log.flush()
        time.sleep(30)
        continue
    # vllm returns gpt-oss's built-in tool calls as mcp_call items, which it rejects as input
    turn = [{k: v for k, v in item.items() if v is not None} for item in output
            if item["type"] in ("message", "reasoning", "function_call")]
    left = int((stop - time.time()) // 60)
    calls = [item for item in output if item["type"] == "function_call"]
    other = [item.get("name") or item["type"] for item in output
             if item["type"] not in ("message", "reasoning", "function_call")]
    if other:
        log.write(json.dumps(dict(type="other_call", items=other)) + "\n")
        turn.append(dict(role="user", content=f"Only the bash tool exists; {', '.join(map(str, other))} was not run."))
    for item in output:
        if item["type"] == "message":
            text = " ".join(c.get("text", "") for c in item.get("content", []))
            log.write(json.dumps(dict(type="assistant", content=text)) + "\n")
    for call in calls:
        raw = call.get("arguments") or ""
        if raw.rstrip().endswith('"]}'):  # gpt-oss often closes the command string as its trained list form
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                raw = raw.rstrip()[:-3] + '"}'
        try:
            parsed = json.loads(raw)
            command = parsed.get("command", parsed.get("cmd"))
        except (json.JSONDecodeError, AttributeError):
            command = None
        if isinstance(command, list):  # gpt-oss's trained exec form, e.g. ["bash", "-lc", "..."]
            command = shlex.join(command)
        if not isinstance(command, str) or not command.strip():
            result, code = f"error: arguments must be JSON with a non-empty string 'command', got: {raw[:300]}", -1
            log.write(json.dumps(dict(type="bad_call", arguments=raw[:4000])) + "\n")
        else:
            try:
                proc = subprocess.run(["bash", "-lc", command], capture_output=True, text=True,
                                      timeout=max(30, min(900, stop - time.time())))
                result, code = (proc.stdout + proc.stderr)[-6000:], proc.returncode
            except subprocess.TimeoutExpired:
                result, code = "command timed out", -1
        log.write(json.dumps(dict(type="command", command=command, output=result, returncode=code)) + "\n")
        turn.append(dict(type="function_call_output", call_id=call["call_id"],
                         output=f"exit code {code}, {left} min left\n{result}"))
    if not calls:
        turn.append(dict(role="user", content=f"{left} min left; continue improving solve.py with the bash tool."))
    log.flush()
    turns.append(turn)
