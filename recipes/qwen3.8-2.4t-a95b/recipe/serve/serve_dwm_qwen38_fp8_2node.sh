#!/usr/bin/env bash
# Official SGLang Qwen3.8 FP8 serve — B200 2-node (verified cookbook cell).
# Source: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8
#   match: hw=b200 quant=fp8 strategy=balanced nodes=multi-2  verified=true
# Image: lmsysorg/sglang:qwen38  (day-0 launch image; no release cut yet)
# FP8 ~2.50T does NOT fit one 8xB200. TP8 x PP2 across node-0 + node-1.
#
# Usage:
#   NODE_RANK=0 HEAD_IP=<node-0-ip> ./serve_dwm_qwen38_fp8_2node.sh   # head (API)
#   NODE_RANK=1 HEAD_IP=<node-0-ip> ./serve_dwm_qwen38_fp8_2node.sh   # worker
# Do NOT start while S2 extract owns the GPUs. --restart=no.
set -euo pipefail

IMAGE="${IMAGE:-lmsysorg/sglang:qwen38}"
MODEL_DIR="${MODEL_DIR:-./weights/Qwen3.8-2.4T-A95B-FP8}"
PORT="${PORT:-30000}"
readonly CONTEXT_LENGTH=262144
readonly MAX_OUTPUT_TOKENS=131072
NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:?set NODE_RANK=0 (head) or 1 (worker)}"
HEAD_IP="${HEAD_IP:?set HEAD_IP to head-node 10.x address}"
IFACE="${IFACE:-enp0s19}"
THIS_IP="${THIS_IP:-$(ip -4 -o addr show dev "$IFACE" | awk '{print $4}' | cut -d/ -f1)}"
NAME="qwen38-fp8-pp${NODE_RANK}"

if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  echo "REFUSE: $MODEL_DIR is not a complete checkpoint" >&2
  exit 2
fi
n=$(ls "$MODEL_DIR"/model-*.safetensors 2>/dev/null | wc -l | tr -d " ")
if [[ "${n:-0}" -lt 213 ]]; then
  echo "REFUSE: FP8 shards $n/213" >&2
  exit 2
fi

# Cookbook multi-node hint for B200: pin rendezvous NIC + HCAs on BOTH nodes.
export GLOO_SOCKET_IFNAME="$IFACE"
export NCCL_SOCKET_IFNAME="$IFACE"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export SGLANG_HOST_IP="$THIS_IP"
if [[ -d /sys/class/infiniband ]]; then
  export NCCL_IB_HCA="${NCCL_IB_HCA:-$(ls /sys/class/infiniband | paste -sd, -)}"
fi

echo "image=$IMAGE model=$MODEL_DIR rank=$NODE_RANK/$NNODES head=$HEAD_IP this=$THIS_IP iface=$IFACE"

docker rm -f "$NAME" 2>/dev/null || true
exec docker run --gpus all --shm-size 32g --network host --ipc=host --restart=no \
  --name "$NAME" \
  -v "$MODEL_DIR":/model:ro \
  -e GLOO_SOCKET_IFNAME -e NCCL_SOCKET_IFNAME -e NCCL_IB_DISABLE -e NCCL_IB_HCA -e SGLANG_HOST_IP \
  -e "SGLANG_MAX_NEW_TOKENS_LIMIT=${MAX_OUTPUT_TOKENS}" \
  "$IMAGE" \
  sglang serve \
    --trust-remote-code \
    --model-path /model \
    --context-length "$CONTEXT_LENGTH" \
    --tp-size 8 \
    --pp-size 2 \
    --nnodes "$NNODES" \
    --node-rank "$NODE_RANK" \
    --dist-init-addr "${HEAD_IP}:20000" \
    --dist-timeout 1800 \
    --mamba-full-memory-ratio 0.95 \
    --mamba-ssm-dtype bfloat16 \
    --mamba-radix-cache-strategy extra_buffer \
    --chunked-prefill-size 8192 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --host 0.0.0.0 \
    --port "$PORT"
