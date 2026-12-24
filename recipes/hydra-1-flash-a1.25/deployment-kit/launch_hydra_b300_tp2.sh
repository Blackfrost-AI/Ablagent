#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/HYDRA-1-FLASH-DERISKED}"
SERVED_NAME="${SERVED_NAME:-HYDRA-1-FLASH-DERISKED}"
CONTAINER_NAME="${CONTAINER_NAME:-hydra-1-flash-derisked-serve}"
GPU_DEVICES="${GPU_DEVICES:-0,1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8004}"
NCCL_PORT="${NCCL_PORT:-29701}"
DIST_PORT="${DIST_PORT:-29702}"
CACHE_ROOT="${CACHE_ROOT:-/var/cache/hydra-sglang}"
IMAGE="lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"

mkdir -p "${CACHE_ROOT}"/{sglang,flashinfer,triton,tilelang}
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -d --init --restart=unless-stopped \
  --name "${CONTAINER_NAME}" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --ipc=host --network=host \
  --cap-add SYS_NICE \
  -e TOKENIZERS_PARALLELISM=false \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_ROOT}/sglang:/root/.cache/sglang" \
  -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
  -v "${CACHE_ROOT}/triton:/root/.triton" \
  -v "${CACHE_ROOT}/tilelang:/root/.tilelang" \
  "${IMAGE}" \
  bash -c "exec python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name ${SERVED_NAME} \
    --tp-size 2 \
    --nccl-port ${NCCL_PORT} \
    --dist-init-addr 127.0.0.1:${DIST_PORT} \
    --quantization fp8 \
    --moe-runner-backend flashinfer_trtllm \
    --attention-backend dsa \
    --dsa-prefill-backend trtllm \
    --dsa-decode-backend trtllm \
    --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-dtype float32 \
    --mamba-full-memory-ratio 0.35 \
    --max-mamba-cache-size 128 \
    --context-length 262144 \
    --chunked-prefill-size 16384 \
    --max-prefill-tokens 16384 \
    --max-running-requests 32 \
    --cuda-graph-max-bs-decode 32 \
    --cuda-graph-backend-prefill disabled \
    --mem-fraction-static 0.85 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --enable-linear-replayssm-spec \
    --weight-loader-prefetch-checkpoints \
    --weight-loader-prefetch-num-threads 16 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --stream-response-default-include-usage \
    --enable-cache-report \
    --enable-metrics \
    --watchdog-timeout 1800 \
    --host ${HOST} --port ${PORT}"

echo "Launched ${CONTAINER_NAME} on http://${HOST}:${PORT}/v1 (model=${SERVED_NAME})"
