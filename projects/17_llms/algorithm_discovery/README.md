# Algorithm Discovery with Language Models

Study for the Chapter 17 example on algorithm development: language models search for fast
programs for two computations with a ground truth, (1) the strain energy of a neural
network to a tolerance (`p1_integration/`) and (2) the strain energy of a CT slice under
load, with the voxel finite element solution at p = 3 as truth (`p2_ct/`). The attack
levels are one-shot sampling, coding agents, LLM-guided evolution (OpenEvolve) and a
test-time training pilot.

- `p1_integration/instances.py`, `p2_ct/instances.py` -> `<problem>/instances/` (train,
  val, test with a secret seed) and their references; run on a workstation
- `<problem>/initial.py` naive program, starting point of every search;
  `baseline_expert.py` the human baseline; `task.md` the task text every model sees
- `harness.py` runs a candidate in a fresh process and scores it; `eval_server.py` serves
  a file queue on a workstation; `client.py` submits to it
- `sandbox.sh` docker sandbox for agents; `relay.py` forwards their evaluations;
  `run_agent.py` runs Claude Code or Codex for a wall-clock budget
- `run_evolve.py` OpenEvolve with a vLLM model or Claude Code; `openevolve_evaluator.py`
- `one_shot.py` k independent samples per model; `rl_pilot.py` expert-iteration pilot
- `status.py` progress of all runs
- `vendor/cuvox` copy of cuvox for the P2 reference and expert baseline

## Non-obvious technicalities (authored by Claude)

The harness never passes references to the candidate process. That process runs with a
fixed core set, an audit hook denies it every file inside this folder except its own
split, and it reports results after a random marker it reads from stdin; duplicated or
unknown result lines mark the run as tampered. P1 is scored in CPU time of the whole
process tree, which a loaded shared machine distorts less than wall time; P2 in wall
time after an untimed warm-up on a fixed tiny instance, so kernel compilation is not
charged to the first instance.

Bubblewrap would be the lighter sandbox, but the AppArmor policy of the laptop blocks
unprivileged user namespaces, so the agents run in docker with host `/usr` and `/etc`
read-only, every home hidden, host networking (for DNS and the vLLM tunnel), and the
Claude configuration directory bound with its transcripts, plans and history masked, so
that token refreshes stay shared with the host.
