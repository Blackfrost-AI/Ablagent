#!/usr/bin/env bash
# Production launch script for Blackfrost-Research/Ergo-DERISKED-MXFP8 on 8x NVIDIA B300 (sm_103).
# Full 1,048,576 context, 131,072 max output, --max-num-seqs 512, native ergo reasoning & tool parsers,
# and full prompt-cache / forced-streaming-usage telemetry.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/Ergo-DERISKED-MXFP8}"
CONTAINER_NAME="${CONTAINER_NAME:-ergo-derisked-mxfp8}"
SERVED_NAME="${SERVED_NAME:-Ergo-DERISKED-MXFP8}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
IMAGE="${IMAGE:-vllm/vllm-openai:amazon-fmr-ergo}"

docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

docker run -d --name "${CONTAINER_NAME}" --restart=unless-stopped \
  --gpus all --privileged --ipc=host --network host \
  -v /:/host \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS=2048 \
  -e VLLM_ENABLE_GEMM_RS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "${IMAGE}" \
  "/host${MODEL_DIR}" \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-force-include-usage \
  --async-scheduling \
  --enable-expert-parallel \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --moe-backend deep_gemm_mega_moe \
  --attention-backend FLASHINFER \
  --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers sliding_window \
  --enable-batch-sharded-sampling \
  --max-num-seqs 512 \
  --max-num-batched-tokens 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser ergo \
  --tool-strict-level function \
  --reasoning-parser ergo \
  --attention-config '{"disable_flashinfer_q_quantization":true,"use_trtllm_attention":true,"flashinfer_balanced_decode":true,"flash_attn_balanced_decode":true}' \
  --host "${BIND_HOST}" --port "${PORT}" \
  --served-model-name "${SERVED_NAME}"

echo "Container ${CONTAINER_NAME} started. Waiting for http://${BIND_HOST}:${PORT}/v1/models (~285s)..."
for i in $(seq 1 120); do
  if curl -fsS "http://${BIND_HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "READY after ~$((i * 5))s:"
    curl -sS "http://${BIND_HOST}:${PORT}/v1/models"
    echo ""
    exit 0
  fi
  sleep 5
done
echo "ERROR: timed out waiting for ${SERVED_NAME}" >&2
exit 1
