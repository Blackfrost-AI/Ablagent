#!/usr/bin/env bash
# Blackfrost Research — Validated SGLang Launcher for Hy4.1-flash-DERISKED
# Hardware: 4x NVIDIA B300 SXM6 AC (sm_103, TP=4), Native BF16 + Built-in DFly2.1 (default ON)
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/Hy4.1-flash-DERISKED}"
SERVED_NAME="${SERVED_NAME:-Hy4.1-flash-DERISKED}"
CONTAINER_NAME="${CONTAINER_NAME:-hy41-derisked-serve}"
GPU_DEVICES="${GPU_DEVICES:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
PORT="${PORT:-8000}"
DFLY="${DFLY:-1}"
IMAGE="lmsysorg/sglang@sha256:754f80e74201957403b4b881efd2dc4946f9406c20d35220e39d9e9c949ee936"

EXTRA_ARGS=()
if [ "${DFLY}" = "1" ]; then
  EXTRA_ARGS+=(--speculative-algorithm DFLY)
fi

docker run -d --restart=no \
  --name "${CONTAINER_NAME}" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --ipc=host --shm-size=64g --network=host \
  -v "${MODEL_DIR}:/model:ro" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name "${SERVED_NAME}" \
    --tp "${TP_SIZE}" \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --enable-cache-report \
    --stream-response-default-include-usage \
    --host "${HOST_BIND}" \
    --port "${PORT}" \
    "${EXTRA_ARGS[@]}"

echo "Launched ${CONTAINER_NAME} on http://${HOST_BIND}:${PORT} (model=${SERVED_NAME}, tp=${TP_SIZE}, dfly=${DFLY})"
