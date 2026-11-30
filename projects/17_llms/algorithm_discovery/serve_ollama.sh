#!/bin/bash
# gpt-oss-20b through ollama on a 16 GB card (vLLM does not fit it there), bound to localhost;
# usage: serve_ollama.sh <port> <context>; reach it through an ssh tunnel
set -e
D=/mnt/hdd1/puwo9573/ollama
mkdir -p "$D/models"
if [ ! -x "$D/bin/ollama" ]; then
    curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | tar --zstd -x -C "$D"
fi
export OLLAMA_HOST=127.0.0.1:$1 OLLAMA_MODELS=$D/models OLLAMA_CONTEXT_LENGTH=$2 OLLAMA_NUM_PARALLEL=2 \
    OLLAMA_KEEP_ALIVE=-1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_NOPRUNE=1 HOME=$D
"$D/bin/ollama" serve &
sleep 5
"$D/bin/ollama" pull gpt-oss:20b 2>&1 | tail -n 2
"$D/bin/ollama" run gpt-oss:20b "say ok" --verbose 2>&1 | tail -n 6
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
wait
