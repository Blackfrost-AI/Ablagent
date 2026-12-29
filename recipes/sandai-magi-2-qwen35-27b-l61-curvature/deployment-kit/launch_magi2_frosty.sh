#!/usr/bin/env bash
set -euo pipefail
: "${MAGI2_REPO_DIR:?Set MAGI2_REPO_DIR to SandAI-org/MAGI-2 checkout}"
: "${MAGI2_CKPT_ROOT:?Set MAGI2_CKPT_ROOT to MAGI-2 weights root}"
: "${FROSTY_VL_DIR:?Set FROSTY_VL_DIR to Blackfrost-AI/frosty-vl checkout}"
OUT_DIR="${FROST_OUTPUT_DIR:-$(pwd)/outputs}"
TEXT_ENC="${MAGI2_TEXT_ENCODER:-}"
IMAGE="${MAGI2_IMAGE:-magi-2:local}"
mkdir -p "$OUT_DIR"

exec docker run -d --restart unless-stopped --name magi2-frosty-engine   --gpus all --ipc=host --network=host   --ulimit memlock=-1 --ulimit stack=67108864   -e NVIDIA_DRIVER_CAPABILITIES=compute,utility   -e PYTHONPATH=/workspace   -e OMP_NUM_THREADS=16   -e MAGI2_CKPT_ROOT=/models/MAGI-2   -e MAGI2_TEXT_ENCODER="$TEXT_ENC"   -e FROST_OUTPUT_DIR=/outputs   -e PYTORCH_ALLOC_CONF=expandable_segments:True   -e NCCL_ALGO=^NVLS   -e NCCL_NVLS_ENABLE=0   -v "$MAGI2_REPO_DIR:/workspace"   -v "$MAGI2_CKPT_ROOT:/models/MAGI-2:ro"   -v "$FROSTY_VL_DIR:/frosty-vl:ro"   -v "$OUT_DIR:/outputs"   "$IMAGE"   torchrun --nnodes=1 --nproc_per_node=8 --rdzv-backend=c10d --rdzv-endpoint=localhost:29509   /frosty-vl/server/magi2_serve.py
