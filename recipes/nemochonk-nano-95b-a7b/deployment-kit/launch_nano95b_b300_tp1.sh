#!/usr/bin/env bash
# Turnkey 1x B300 (TP=1, 1M context, native L40 MTP) launcher for Blackfrost-Research/Nano-95B-A7B-DERISKED
# Image built atop pinned digest:
#   vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
#   + mistral-common==2.0.0rc1
#   + https://github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3
# Calibrated sampling (LT-01 PASS): "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high"
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/Nano-95B-A7B-DERISKED}"
IMAGE="${IMAGE:-nemochonk-vllm:precompiled-16916ca8}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8005}"
CACHE_ROOT="${CACHE_ROOT:-/var/cache/nano95b-vllm}"
CONTAINER_NAME="${CONTAINER_NAME:-nano-95b-a7b-derisked-serve}"

mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/flashinfer" "${CACHE_ROOT}/triton"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -d \
  --name "${CONTAINER_NAME}" \
  --restart=unless-stopped \
  --gpus "\"device=${GPU_ID}\"" \
  --network host \
  --ipc=host \
  -v "${MODEL_DIR}:/models/Nano-95B-A7B-DERISKED:ro" \
  -v "${CACHE_ROOT}/vllm:/root/.cache/vllm" \
  -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
  -v "${CACHE_ROOT}/triton:/root/.triton" \
  --entrypoint bash \
  "${IMAGE}" \
  -c "exec vllm serve /models/Nano-95B-A7B-DERISKED \
    --served-model-name Nano-95B-A7B-DERISKED \
    --host 127.0.0.1 --port ${PORT} \
    --tensor-parallel-size 1 \
    --tokenizer-mode mistral --config-format mistral --load-format mistral \
    --speculative-config '{\"method\": \"mtp\", \"num_speculative_tokens\": 3}' \
    --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
    --max-model-len 1048576"

echo "Launched ${CONTAINER_NAME} on GPU ${GPU_ID} -> http://127.0.0.1:${PORT}/v1"
