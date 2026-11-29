#!/usr/bin/env bash
# Stage-5 SGLang serve for Qwen/Qwen3.8-27B DWM V2 NVFP4 only.
set -euo pipefail

MODEL_DIR="${1:?NVFP4 checkpoint directory}"
IMAGE="${IMAGE:-lmsysorg/sglang:v0.5.19}"
NAME="${NAME:-qwen38-27b-derisked-v2}"
SERVED="${SERVED_MODEL_NAME:-QWEN3.8-27B-DERISKED-V2-NVFP4}"
PORT="${PORT:-30000}"

[[ -f "$MODEL_DIR/model.safetensors.index.json" ]] || {
  echo "REFUSE: incomplete checkpoint $MODEL_DIR" >&2
  exit 2
}

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d \
  --name "$NAME" \
  --network host \
  --ipc host \
  --shm-size 32g \
  --gpus all \
  --restart no \
  -v "$(cd "$MODEL_DIR" && pwd):/model:ro" \
  "$IMAGE" \
  python3 -m sglang.launch_server \
    --trust-remote-code \
    --model-path /model \
    --served-model-name "$SERVED" \
    --quantization modelopt_mixed \
    --tp-size 1 \
    --pp-size 1 \
    --context-length 32768 \
    --kv-cache-dtype auto \
    --mem-fraction-static 0.85 \
    --attention-backend flashinfer \
    --chunked-prefill-size 2048 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --host 0.0.0.0 \
    --port "$PORT"

echo "STARTED name=$NAME port=$PORT model=$SERVED"
echo "Health: curl -fsS http://127.0.0.1:${PORT}/v1/models"
echo "Thinking stays ON. Use temperature=1.0 top_p=0.95 top_k=20 reasoning_effort=xhigh."
