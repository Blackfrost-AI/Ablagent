#!/usr/bin/env bash
# Turnkey 8-slot batched text-only Self-Spec launcher for fast benchmark/batch throughput
# on 4x NVIDIA B300 (sm_103, FA4) — measured 276.9 tok/s median, median_tpf=3.267.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/LLaDA3.0-Air-Preview-Derisked}"
IMAGE="${IMAGE:-sglang-llada3:d3506c46-fa4-v2}"
GPUS="${GPUS:-0,1,2,3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8181}"
ATTN_BACKEND="${ATTN_BACKEND:-fa4}"
CACHE_DIR="${CACHE_DIR:-/var/cache/llada30-flashinfer}"

mkdir -p "${CACHE_DIR}"

docker rm -f llada30-air-derisked-batch8 >/dev/null 2>&1 || true

docker run -d --name llada30-air-derisked-batch8 \
  --restart unless-stopped \
  --gpus "\"device=${GPUS}\"" \
  --ipc=host --network=host \
  -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
  -v "${MODEL_DIR}:/models/LLaDA3.0-Air-Preview-Derisked:ro" \
  -v "${CACHE_DIR}:/root/.cache/sglang/.cache/flashinfer" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path /models/LLaDA3.0-Air-Preview-Derisked \
    --served-model-name LLaDA3.0-Air-Preview-Derisked \
    --tp-size 4 \
    --attention-backend "${ATTN_BACKEND}" \
    --enforce-disable-flashinfer-allreduce-fusion \
    --disable-llada3-vision \
    --max-running-requests 8 \
    --llada3-fast self-spec \
    --reasoning-parser ling3 \
    --tool-call-parser ling3 \
    --host "${HOST}" \
    --port "${PORT}"
