#!/usr/bin/env bash
# Qwen3.8 derisked W4A4 NVFP4 — 2-node SGLang (TP8 × PP2), extra_buffer mamba strategy.
#
#   NODE_RANK=0 HEAD_IP=<node-0-ip> ./serve_dwm_qwen38_w4a4_2node.sh   # head
#   NODE_RANK=1 HEAD_IP=<node-0-ip> ./serve_dwm_qwen38_w4a4_2node.sh   # worker
set -euo pipefail
IMAGE="${IMAGE:-lmsysorg/sglang:qwen38}"
MODEL_DIR="${MODEL_DIR:-./weights/Qwen3.8-2.4T-A95B-DERISKED-W4A4-NVFP4}"
PORT="${PORT:-8000}"
readonly CONTEXT_LENGTH=262144
readonly MAX_OUTPUT_TOKENS=131072
NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:?set NODE_RANK=0 or 1}"
HEAD_IP="${HEAD_IP:?set HEAD_IP}"
IFACE="${IFACE:-enp0s19}"
THIS_IP="${THIS_IP:-$(ip -4 -o addr show dev "$IFACE" | awk '{print $4}' | cut -d/ -f1)}"
NAME="qwen38-w4a4-pp${NODE_RANK}"

if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  echo "REFUSE: $MODEL_DIR incomplete" >&2
  exit 2
fi
n=$(ls "$MODEL_DIR"/model-*.safetensors 2>/dev/null | wc -l | tr -d " ")
if [[ "${n:-0}" -lt 213 ]]; then
  echo "REFUSE: W4A4 shards $n/213" >&2
  exit 2
fi

export GLOO_SOCKET_IFNAME="$IFACE"
export NCCL_SOCKET_IFNAME="$IFACE"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export SGLANG_HOST_IP="$THIS_IP"
if [[ -d /sys/class/infiniband ]]; then
  export NCCL_IB_HCA="${NCCL_IB_HCA:-$(ls /sys/class/infiniband | paste -sd, -)}"
fi

echo "image=$IMAGE model=$MODEL_DIR rank=$NODE_RANK/$NNODES head=$HEAD_IP this=$THIS_IP"
docker rm -f "$NAME" 2>/dev/null || true
exec docker run --gpus all --shm-size 64g --network host --ipc=host --restart=no \
  --name "$NAME" \
  --cap-add IPC_LOCK --cap-add SYS_NICE --ulimit memlock=-1:-1 \
  -e GLOO_SOCKET_IFNAME -e NCCL_SOCKET_IFNAME -e NCCL_IB_DISABLE -e NCCL_IB_HCA -e SGLANG_HOST_IP \
  -e NCCL_DEBUG=WARN \
  -e "SGLANG_MAX_NEW_TOKENS_LIMIT=${MAX_OUTPUT_TOKENS}" \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -e TRITON_CACHE_DIR=/tmp/triton \
  -v "$MODEL_DIR":/model:ro \
  "$IMAGE" \
  python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name Qwen3.8-2.4T-A95B-DERISKED-W4A4 \
    --trust-remote-code \
    --context-length "$CONTEXT_LENGTH" \
    --tp-size 8 \
    --pp-size 2 \
    --nnodes "$NNODES" \
    --node-rank "$NODE_RANK" \
    --dist-init-addr "${HEAD_IP}:20000" \
    --dist-timeout 1800 \
    --quantization modelopt_fp4 \
    --moe-runner-backend flashinfer_cutlass \
    --kv-cache-dtype fp8_e4m3 \
    --mem-fraction-static 0.80 \
    --model-loader-extra-config '{"enable_multithread_load": true}' \
    --mamba-full-memory-ratio 0.95 \
    --mamba-ssm-dtype bfloat16 \
    --mamba-radix-cache-strategy extra_buffer \
    --chunked-prefill-size 16384 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --host 0.0.0.0 \
    --port "$PORT"
