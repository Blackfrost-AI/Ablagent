#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/dwm/scripts${PYTHONPATH:+:${PYTHONPATH}}"

HOOKS='[{"name":"persist_geometry_layers","target_modules":["model.layers.*.linear_attn","model.layers.*.qkv_proj"],"hook_factory":"qwen38_persist_capture_hook:make_layer_input_hook","config":{"control_path":"/dwm/runtime/geometry-control.json","output_dir":"/dwm/evidence/s3-eval/runtime/geometry","layers":48,"hidden_size":2560}},{"name":"persist_geometry_writer","target_modules":["model.layers.42.linear_attn.out_proj"],"hook_factory":"qwen38_persist_capture_hook:make_writer_hook","config":{"control_path":"/dwm/runtime/geometry-control.json","output_dir":"/dwm/evidence/s3-eval/runtime/geometry","layers":48,"hidden_size":2560}},{"name":"persist_full_logits","target_modules":["logits_processor","language_model.logits_processor"],"hook_factory":"qwen38_persist_capture_hook:make_logits_hook","config":{"control_path":"/dwm/runtime/logits-control.json","output_dir":"/dwm/evidence/s3-eval/runtime/logits"}}]'

exec python3 -m sglang.launch_server \
  --model-path /model \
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
  --forward-hooks "$HOOKS"
