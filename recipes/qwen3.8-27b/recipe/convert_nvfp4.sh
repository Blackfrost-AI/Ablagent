#!/usr/bin/env bash
# Stage-4 NVFP4 for Qwen/Qwen3.8-27B DWM V2 only.
# Quantize the BF16 DWM master. Never a running server directory.
set -euo pipefail

SRC="${1:?BF16 DWM master directory}"
OUT="${2:?NVFP4 output directory}"
IMAGE="${IMAGE:-lmsysorg/sglang:v0.5.19}"
MO_DIR="${MO_DIR:-./.modelopt}"
MO_TAG="${MO_TAG:-0.48.0dev}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RECIPE_ID="$(tr -d '[:space:]' < "$ROOT/recipe/nvfp4_recipe.id")"

[[ -f "$SRC/model.safetensors.index.json" ]] || {
  echo "REFUSE: missing BF16 master at $SRC" >&2
  exit 2
}
mkdir -p "$OUT" "$MO_DIR"
if [[ ! -d "$MO_DIR/.git" ]]; then
  git clone --depth 1 --branch "$MO_TAG" https://github.com/NVIDIA/Model-Optimizer.git "$MO_DIR"
fi

docker run --rm --gpus all --ipc host --shm-size 32g \
  -v "$(cd "$MO_DIR" && pwd):/opt/Model-Optimizer" \
  -v "$(cd "$SRC" && pwd):/model:ro" \
  -v "$(cd "$OUT" && pwd):/export" \
  -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
  "$IMAGE" \
  bash -lc "
    set -euo pipefail
    python3 -m pip install -q -e /opt/Model-Optimizer
    python3 -m pip install -q datasets accelerate
    cd /opt/Model-Optimizer/examples/hf_ptq
    python3 hf_ptq.py \\
      --pyt_ckpt_path /model \\
      --recipe ${RECIPE_ID} \\
      --export_path /export \\
      --trust_remote_code \\
      --dataset cnn_dailymail \\
      --calib_size 1024 \\
      --calib_seq 512 \\
      --batch_size 1 \\
      --skip_generate \\
      --device cuda
  "
echo "NVFP4_DONE $OUT"
