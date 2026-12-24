#!/usr/bin/env bash
# Blackfrost AI — Validated SGLang Launcher for DeepSeek-V4.1-Flash-1214-DERISKED-FP8 (v2)
# Hardware: 4x NVIDIA B300 SXM6 AC (sm_103, TP=4), NVIDIA Megakernel + DSpark 5-token spec decode
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214-Derisked}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-1214-derisked-sglang}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
PORT="${PORT:-8000}"
GPU_DEVICES="${GPU_DEVICES:-0,1,2,3}"
MEM_FRACTION="${MEM_FRACTION:-0.8}"
IMAGE="lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"

docker run -d \
  --init \
  --name "${CONTAINER_NAME}" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  -v "${MODEL_DIR}:${MODEL_DIR}:ro" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
  --model-path "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST_BIND}" \
  --port "${PORT}" \
  --tp 4 \
  --ep-size 1 \
  --kv-cache-dtype fp8_e4m3 \
  --dsv4-attn-backend flashmla \
  --engram-config '{"placement":"cpu"}' \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --enable-nvidia-megakernel \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --context-length 1048576 \
  --cuda-graph-max-bs-decode 128 \
  --max-running-requests 128 \
  --enable-metrics \
  --mem-fraction-static "${MEM_FRACTION}" \
  --watchdog-timeout 600 \
  --default-chat-template-kwargs '{"thinking":true}' \
  --stream-interval 8 \
  --enable-cache-report \
  --stream-response-default-include-usage

echo "Launched ${CONTAINER_NAME} on http://${HOST_BIND}:${PORT} (model=${SERVED_NAME})"
