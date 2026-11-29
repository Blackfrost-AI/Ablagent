#!/usr/bin/env bash
set -euo pipefail

candidate="${CANDIDATE_DIR:?REFUSE: set CANDIDATE_DIR to the edited L42 candidate checkpoint path}"
source_model="${SOURCE_MODEL_DIR:?REFUSE: set SOURCE_MODEL_DIR to the verified base checkpoint path}"
container=qwen38-flash-next-l42-g0p5-hitl-8922

exec docker run --rm \
  --name "$container" \
  --restart no \
  --gpus '"device=4,5,6,7"' \
  --ipc host \
  --shm-size 64g \
  -p 127.0.0.1:8922:8922 \
  -v "$candidate:/model:ro" \
  -v "$source_model:$source_model:ro" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  blackfrost/sglang:qwen38flashnext-logprobfix \
  python3 -m sglang.launch_server \
    --model-path /model \
    --served-model-name Qwen/Qwen3.8-Flash-Next \
    --trust-remote-code \
    --tp-size 4 \
    --host 0.0.0.0 \
    --port 8922 \
    --context-length 262144 \
    --mem-fraction-static 0.85 \
    --max-running-requests 8 \
    --max-mamba-cache-size 40 \
    --chunked-prefill-size 4096 \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --mamba-ssm-dtype bfloat16 \
    --moe-runner-backend triton \
    --enforce-disable-flashinfer-allreduce-fusion \
    --disable-shared-experts-fusion \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4
