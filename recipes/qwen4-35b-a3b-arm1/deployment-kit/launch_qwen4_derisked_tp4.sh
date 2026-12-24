#!/usr/bin/env bash
# Parameterized vLLM launcher for Qwen4-35B-A3B-DERISKED (Arm-1 BF16, 1M ctx).
set -euo pipefail

MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the baked Arm-1 checkpoint path}"
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-DERISKED}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-arm1-derisked}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
GPUS="${GPUS:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
VLLM_CACHE_DIR="${VLLM_CACHE_DIR:-/tmp/qwen4-vllm-cache}"

mkdir -p "$VLLM_CACHE_DIR"

exec docker run -d --name "$CONTAINER_NAME" --restart=no \
  --gpus "\"device=${GPUS}\"" \
  --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$MODEL_DIR":/model:ro \
  -v "$VLLM_CACHE_DIR":/root/.cache/vllm \
  "$IMAGE" \
  /model \
  --host "$HOST" --port "$PORT" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP_SIZE" \
  --trust-remote-code \
  --tokenizer-mode qwen4 \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-force-include-usage
