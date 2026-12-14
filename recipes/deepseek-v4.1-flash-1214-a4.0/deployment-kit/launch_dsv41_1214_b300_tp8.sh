#!/usr/bin/env bash
set -euo pipefail

# Verified 8x NVIDIA B300 (TP=8) launcher for:
#   Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8
# Native 1,048,576 context + FP8 KV cache + CPU-offloaded Engram + DSpark 5-tok spec decode.

CONTAINER_NAME="${CONTAINER_NAME:-dsv41-1214-derisked-serve}"
MODEL_DIR="${MODEL_DIR:-/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214-Derisked}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
CACHE_ROOT="${CACHE_ROOT:-/var/cache/dsv41-1214}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56}"

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
  exit 1
fi

mkdir -p "$CACHE_ROOT/vllm" "$CACHE_ROOT/flashinfer"

echo "Launching $CONTAINER_NAME on $HOST:$PORT (TP=$TP_SIZE, max_model_len=$MAX_MODEL_LEN)..."
docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  -v "$MODEL_DIR:/model:ro" \
  -v "$CACHE_ROOT/vllm:/root/.cache/vllm" \
  -v "$CACHE_ROOT/flashinfer:/root/.cache/flashinfer" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_DEEP_GEMM_WARMUP=skip \
  "$VLLM_IMAGE" \
  /model \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  --kv-cache-dtype fp8 \
  --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}' \
  --kernel-config '{"enable_flashinfer_autotune":false}' \
  --mm-encoder-tp-mode data \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 128 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-force-include-usage \
  --disable-uvicorn-access-log

echo "Container started. Follow boot progress (~365-447s) with:"
echo "  docker logs -f $CONTAINER_NAME"
