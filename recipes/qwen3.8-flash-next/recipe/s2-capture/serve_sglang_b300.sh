#!/usr/bin/env bash
set -euo pipefail

MODEL=/model
RUN=/dwm

test -f "$MODEL/config.json"
test -f "$MODEL/model.safetensors.index.json"
test "$(find "$MODEL" -maxdepth 1 -name 'model-*.safetensors' -type f | wc -l)" -eq 131

export PYTHONPATH="$RUN/scripts${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

HOOKS_JSON='[{"name":"qwen38_mixed_inputs","target_modules":["model.layers.*.linear_attn","model.layers.*.qkv_proj"],"hook_factory":"canonical_direction_hook:make_layer_input_hook","config":{"control_path":"/dwm/runtime/capture-control.json","output_dir":"/dwm/output/s2-hard32","layers":48,"hidden_size":2560}}]'

exec python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name Qwen/Qwen3.8-Flash-Next \
  --trust-remote-code \
  --tp-size 4 \
  --host 127.0.0.1 \
  --port 8922 \
  --context-length 8192 \
  --max-total-tokens 8192 \
  --max-running-requests 1 \
  --max-prefill-tokens 4096 \
  --chunked-prefill-size 4096 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache \
  --disable-overlap-schedule \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode disabled \
  --skip-server-warmup \
  --disable-flashinfer-autotune \
  --moe-runner-backend triton \
  --enforce-disable-flashinfer-allreduce-fusion \
  --disable-shared-experts-fusion \
  --forward-hooks "$HOOKS_JSON" \
  --reasoning-parser auto
