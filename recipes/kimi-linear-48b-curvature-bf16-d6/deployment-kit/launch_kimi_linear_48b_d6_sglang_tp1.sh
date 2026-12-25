#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to local Kimi-Linear-48B-CurvDWM-D6 checkpoint path}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Kimi-Linear-48B-CurvDWM-D6}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8026}"
GPU_DEVICES="${GPU_DEVICES:-0}"
TP_SIZE="${TP_SIZE:-1}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.82}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
CACHE_DIR="${CACHE_DIR:-$PWD/.cache/sglang-flashinfer}"
IMAGE="lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"

mkdir -p "${CACHE_DIR}"

exec docker run --rm --init   --gpus ""device=${GPU_DEVICES}""   --network=host --ipc=host --shm-size=16g   -v "${MODEL_DIR}:/model:ro"   -v "${CACHE_DIR}:/root/.cache/sglang/flashinfer"   "${IMAGE}"   python3 -m sglang.launch_server     --model-path /model     --served-model-name "${SERVED_MODEL_NAME}"     --trust-remote-code     --host "${HOST}" --port "${PORT}"     --tp "${TP_SIZE}"     --context-length "${CONTEXT_LENGTH}"     --mem-fraction-static "${MEM_FRACTION_STATIC}"     --max-running-requests "${MAX_RUNNING_REQUESTS}"     --tool-call-parser kimi_k2     --enable-cache-report
