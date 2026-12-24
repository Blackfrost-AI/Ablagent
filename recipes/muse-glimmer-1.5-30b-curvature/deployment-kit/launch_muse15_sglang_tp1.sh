#!/usr/bin/env bash
set -euo pipefail

# Verified 1x GPU TP=1 serving launch for Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 (override MODEL_PATH for -FP8 or locally rebuilt BF16 master)
# Calibrated sampling (LT-01 PASS): temperature=0.9, top_p=0.95, top_k=64, reasoning_effort=high
MODEL_PATH="${MODEL_PATH:-Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4}"
PORT="${PORT:-8000}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
IMG="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd}"

exec docker run --rm --gpus all --ipc=host --network=host \
  -v "${MODEL_PATH}:/model:ro" \
  --entrypoint /bin/bash \
  "${IMG}" \
  -c "exec python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name ${SERVED_NAME:-Muse-Glimmer-1.5-30B-DERISKED-NVFP4} \
    --host 0.0.0.0 --port ${PORT} \
    --tp 1 \
    --language-model-only \
    --kv-cache-dtype bf16 \
    --mem-fraction-static 0.85 \
    --context-length ${CONTEXT_LENGTH} \
    --reasoning-parser muse \
    --tool-call-parser muse"
