#!/usr/bin/env bash
# Turnkey 2x NVIDIA B300 / B200 (TP=2, 1M context, native 3-token MTP) launcher for
# Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked
#
# Built atop pinned base digest:
#   vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
#   + mistral-common==2.0.0rc1
#   + https://github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3
#
# CRITICAL TOPOLOGY RULE (cuDNN 1.34.0 Frost TMA):
#   Flash-422B has n_v_heads=40. cuDNN Frost TMA requires local_v_heads % 4 == 0 (16-byte beta stride).
#   TP=2 (20 heads/GPU -> 80 B) passes natively with cuDNN Frost TMA + 13.42M FP8 KV cache (12.80x @ 1M).
#   Avoid TP=4 (10 heads -> 40 B % 16 != 0) unless cuDNN prefill is explicitly disabled.
#
# Calibrated sampling (LT-01 PASS): "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high"
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/NemoChonk-Flash-422B-A24B-Derisked}"
IMAGE="${IMAGE:-nemochonk-vllm:precompiled-16916ca8-b300ac}"
GPU_IDS="${GPU_IDS:-0,1}"
PORT="${PORT:-8005}"
MASTER_PORT="${MASTER_PORT:-29705}"
CACHE_ROOT="${CACHE_ROOT:-/var/cache/flash422b-vllm}"
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-flash-422b-derisked-serve}"

mkdir -p "${CACHE_ROOT}/vllm" "${CACHE_ROOT}/flashinfer" "${CACHE_ROOT}/triton"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -d \
  --name "${CONTAINER_NAME}" \
  --restart=unless-stopped \
  --gpus "\"device=${GPU_IDS}\"" \
  --network host \
  --ipc=host \
  -v "${MODEL_DIR}:/models/NemoChonk-Flash-422B-A24B-Derisked:ro" \
  -v "${CACHE_ROOT}/vllm:/root/.cache/vllm" \
  -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
  -v "${CACHE_ROOT}/triton:/root/.triton" \
  -e "MASTER_PORT=${MASTER_PORT}" \
  -e VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1 \
  -e VLLM_MISTRAL_GDN_VERIFY_GLUE=1 \
  --entrypoint bash \
  "${IMAGE}" \
  -c "exec vllm serve /models/NemoChonk-Flash-422B-A24B-Derisked \
    --served-model-name NemoChonk-Flash-422B-A24B-Derisked \
    --host 127.0.0.1 --port ${PORT} \
    --tensor-parallel-size 2 \
    --tokenizer-mode mistral --config-format mistral --load-format mistral \
    --speculative-config '{\"method\": \"mtp\", \"num_speculative_tokens\": 3}' \
    --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
    --max-model-len 1048576"

echo "Launched ${CONTAINER_NAME} on GPUs ${GPU_IDS} -> http://127.0.0.1:${PORT}/v1"
