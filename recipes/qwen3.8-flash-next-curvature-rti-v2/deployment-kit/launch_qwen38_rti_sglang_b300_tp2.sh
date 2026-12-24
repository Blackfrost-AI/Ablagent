#!/usr/bin/env bash
# Blackfrost AI — Zero-Weight-Mutation SGLang 1.0.0 Launcher for
# Qwen/Qwen3.8-Flash-Next + Curvature-Weighted Output-Hessian RTI v2 Plugin
# Hardware: 2x NVIDIA B300 SXM6 AC (TP=2)
set -euo pipefail

PACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/models/Qwen3.8-Flash-Next}"
SERVED_NAME="${SERVED_NAME:-Qwen3.8-Flash-Next-Curvature-RTI}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen38-curvature-rti-sglang}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
PORT="${PORT:-8011}"
SIDECAR_PORT="${SIDECAR_PORT:-8012}"
GPU_DEVICES="${GPU_DEVICES:-0,1}"
MEM_FRACTION="${MEM_FRACTION:-0.86}"
ACTIVE_BANK="${ACTIVE_BANK:-v2_L10_46_attn_r5}"
IMAGE="lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"

docker run -d \
  --init \
  --name "${CONTAINER_NAME}" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  -e BF_RTI_ENABLED=1 \
  -e BF_RTI_BANK_PATH=/rti/bank/qwen38_curvature_rti_banks_v2.npz \
  -e BF_RTI_DEFAULT_BANK="${ACTIVE_BANK}" \
  -e BF_RTI_SIDECAR_PORT="${SIDECAR_PORT}" \
  -e BF_RTI_ALPHA_CEILING=5.0 \
  -e PYTHONPATH=/rti/plugin \
  -v "${MODEL_DIR}:/models/Qwen3.8-Flash-Next:ro" \
  -v "${PACK_DIR}/plugin:/rti/plugin:ro" \
  -v "${PACK_DIR}/assets:/rti/bank:ro" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
  --model-path /models/Qwen3.8-Flash-Next \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST_BIND}" \
  --port "${PORT}" \
  --tp 2 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --enable-cache-report \
  --enable-metrics

echo "Launched ${CONTAINER_NAME} on http://${HOST_BIND}:${PORT} (bank=${ACTIVE_BANK}, sidecar=${SIDECAR_PORT})"
