#!/usr/bin/env bash
# run a command in a docker sandbox: host /usr and /etc read-only, every home hidden, only
# <box> writable, no GPU, capped cores, host network for the model APIs and the vllm tunnel
# (bubblewrap is blocked here by the apparmor user-namespace policy)
# claude: the real config dir is bound, so token refreshes stay shared with the host, with
# its transcripts, plans, history and memories replaced by box-local or empty mounts
# codex: only auth.json is bound (its tokens refresh every 8 days)
# usage: sandbox.sh <box> <cores, e.g. 12,13> <command...>
set -euo pipefail
box=$(realpath "$1"); cores=$2; shift 2
mkdir -p "$box/work" "$box/outbox" "$box/inbox" "$box/home" "$box/tmp" "$box/claude_projects" "$box/codex"
touch "$box/codex/auth.json"
[ -f "$box/claude.json" ] || echo '{"hasCompletedOnboarding": true}' > "$box/claude.json"
cfg="$HOME/.claude-private"
hidden=()
for d in plans sessions file-history shell-snapshots session-env paste-cache backups jobs telemetry feedback state daemon cache chrome; do
  [ -d "$cfg/$d" ] && hidden+=(--tmpfs "/cfg/claude/$d")
done
node_bin=$(dirname "$(readlink -f "$(command -v node)")")
ncores=$(tr ',' '\n' <<< "$cores" | wc -l)
exec docker run --rm -i --user "$(id -u):$(id -g)" \
  --name "agent_$(basename "$(dirname "$box")")_$$" \
  --network host --cpuset-cpus "$cores" --cpus "$ncores" --memory 16g \
  -v /usr:/usr:ro -v /etc:/etc:ro \
  -v "$HOME/.local/share/claude:$HOME/.local/share/claude:ro" \
  -v "$HOME/.local/bin:$HOME/.local/bin:ro" \
  -v "$HOME/.nvm:$HOME/.nvm:ro" \
  -v "$HOME/.venvs/neuralmech:$HOME/.venvs/neuralmech:ro" \
  -v "$box:$box" \
  -v "$cfg:/cfg/claude" \
  -v "$box/claude_projects:/cfg/claude/projects" \
  -v "$box/claude.json:/cfg/claude/.claude.json" \
  -v /dev/null:/cfg/claude/history.jsonl \
  "${hidden[@]}" \
  -v "$box/codex:/cfg/codex" \
  -v "$HOME/.codex/auth.json:/cfg/codex/auth.json" \
  -e HOME="$box/home" -e TMPDIR="$box/tmp" -e CLAUDE_CODE_TMPDIR="$box/tmp" \
  -e CLAUDE_CONFIG_DIR=/cfg/claude -e CODEX_HOME=/cfg/codex \
  -e VLLM_API_KEY="${VLLM_API_KEY:-none}" \
  -e PATH="$HOME/.venvs/neuralmech/bin:$HOME/.local/bin:$node_bin:/usr/local/bin:/usr/bin:/bin" \
  -e OMP_NUM_THREADS="$ncores" -e MKL_NUM_THREADS="$ncores" -e OPENBLAS_NUM_THREADS="$ncores" \
  -w "$box/work" \
  ubuntu:24.04 "$@"
