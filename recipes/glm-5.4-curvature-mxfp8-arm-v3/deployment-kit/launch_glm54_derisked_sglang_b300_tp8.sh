#!/usr/bin/env bash
# Blackfrost AI — Validated SGLang Launcher for GLM-5.4-DERISKED
# Hardware: 8x NVIDIA B300 SXM6 AC (sm_103, TP=8), Native OCP MXFP8 + Built-in NextN EAGLE 5/1/6 + Block Verification
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/GLM-5.4-DERISKED}"
SERVED_NAME="${SERVED_NAME:-GLM-5.4-DERISKED}"
CONTAINER_NAME="${CONTAINER_NAME:-glm54-derisked-serve}"
CACHE_ROOT="${CACHE_ROOT:-/var/cache/glm54-sglang}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
PORT="${PORT:-8000}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-128}"
IMAGE="lmsysorg/sglang@sha256:2f70345d3d9c2f9f560342efff3cd209e90806d35e2012988adc455c333b9e75"

mkdir -p "${CACHE_ROOT}/sglang" "${CACHE_ROOT}/flashinfer" "${CACHE_ROOT}/triton"

docker run -d --init --restart=no \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc=host --network=host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TOKENIZERS_PARALLELISM=false \
  -e SGLANG_CACHE_DIR=/root/.cache/sglang \
  -e SGLANG_DG_CACHE_DIR=/root/.cache/sglang/dg030 \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_ROOT}/sglang:/root/.cache/sglang" \
  -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
  -v "${CACHE_ROOT}/triton:/root/.triton" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name "${SERVED_NAME}" \
    --trust-remote-code \
    --tp-size 8 \
    --mem-fraction-static "${MEM_FRACTION}" \
    --chunked-prefill-size 16384 \
    --max-running-requests "${MAX_RUNNING_REQUESTS}" \
    --speculative-algorithm EAGLE \
    --speculative-eagle-topk 1 \
    --speculative-num-steps 5 \
    --speculative-num-draft-tokens 6 \
    --speculative-use-block-verification \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --enable-cache-report \
    --stream-response-default-include-usage \
    --enable-metrics \
    --host "${HOST_BIND}" \
    --port "${PORT}"

echo "Launched ${CONTAINER_NAME} on http://${HOST_BIND}:${PORT} (model=${SERVED_NAME})"
