#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/Kimi-K3.1-Pro-DERISKED}"
DSPARK_DIR="${DSPARK_DIR:-/models/Kimi-K3.1-Pro-DSpark}"
CACHE_DIR="${CACHE_DIR:-/var/cache/vllm-k31-derisked}"
IMAGE="vllm/vllm-openai@sha256:f81998764e8594d71b40788c5285ae112acf9230129d5d0d238b5df83da5acf6"
PORT="${PORT:-8000}"

mkdir -p "$CACHE_DIR"
docker rm -f kimi-k31-pro-derisked >/dev/null 2>&1 || true

exec docker run -d \
  --name kimi-k31-pro-derisked \
  --restart unless-stopped \
  --privileged \
  --network host \
  --ipc host \
  --security-opt label=disable \
  --gpus all \
  -v "${MODEL_DIR}:/host/models/Kimi-K3.1-Pro-DERISKED:ro" \
  -v "${DSPARK_DIR}:/host/models/Kimi-K3.1-Pro-DSpark:ro" \
  -v "${CACHE_DIR}:/host/var/cache/vllm-k31-derisked" \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900 \
  -e VLLM_USE_DIRECT_DCP_Q_GATHER=1 \
  -e VLLM_USE_DIRECT_DCP_KV_GATHER=1 \
  -e TOKENSPEED_MLA_FP16_PARTIALS=0 \
  -e VLLM_ENABLE_GEMM_RS=0 \
  -e VLLM_CACHE_ROOT=/host/var/cache/vllm-k31-derisked \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_USE_DIRECT_DCP_A2A=1 \
  -e VLLM_ALLREDUCE_USE_FLASHINFER=1 \
  -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=0 \
  -e VLLM_USE_NCCL_SYMM_MEM=0 \
  "$IMAGE" \
  /host/models/Kimi-K3.1-Pro-DERISKED \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name Kimi-K3.1-Pro-DERISKED \
  --trust-remote-code \
  --max-model-len 1048576 \
  --override-generation-config '{"temperature":1.0,"top_p":0.95}' \
  --tensor-parallel-size 8 \
  --load-format fastsafetensors \
  --decode-context-parallel-size 8 \
  --dcp-comm-backend a2a \
  --cp-kv-cache-interleave-size 1 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-force-include-usage \
  --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype float32 \
  --use-replayssm \
  --no-enable-flashinfer-autotune \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --stream-interval 10 \
  --disable-uvicorn-access-log \
  --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
  --max-num-seqs 32 \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3 \
  --speculative-config '{"model":"/host/models/Kimi-K3.1-Pro-DSpark","num_speculative_tokens":4,"method":"dspark","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --additional-config '{"decode_backend":"latency_specialized"}' \
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":200000000000,"lazy_offload":false}}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[5,10,20,40,60,80,120,160]}'
