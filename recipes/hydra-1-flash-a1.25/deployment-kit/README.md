# Deployment Kit — `HYDRA-1-FLASH-DERISKED` (`SGLang · 2× NVIDIA B300 TP=2`)

Turnkey deployment scripts and serving guide validated directly on **`2× NVIDIA B300 SXM6` (`sm_103`, `275,040 MiB/GPU`)** using `SGLang v0.5.24.dev1` (TRT-LLM DSA + `fp8_e4m3` KV cache + `flashinfer_trtllm` MoE + native `L45` EAGLE 3/1/4 speculative decoding + `--enable-linear-replayssm-spec`).

## Contents

| File | Description |
|---|---|
| [`SERVE.md`](SERVE.md) | Complete serving guide, measured VRAM/KV capacity, warm/cold load times, and throughput telemetry |
| [`launch_hydra_b300_tp2.sh`](launch_hydra_b300_tp2.sh) | Turnkey Docker launch script pinned to exact verified SGLang image digest |
| [`verify_endpoint.py`](verify_endpoint.py) | Live 7-rung endpoint verifier (health, `/v1/models`, thinking arithmetic, legal smoke + tok/s, `glm47` tool calling, MTP `spec_accept_length`) |

## Quick Start

```bash
# 1. Launch on GPUs 0,1 (edit GPU_DEVICES and MODEL_DIR as needed)
MODEL_DIR=/models/HYDRA-1-FLASH-DERISKED GPU_DEVICES=0,1 PORT=8004 \
  bash deployment-kit/launch_hydra_b300_tp2.sh

# 2. Verify all serving rungs once /health returns 200
python3 deployment-kit/verify_endpoint.py \
  --endpoint http://127.0.0.1:8004/v1 \
  --model HYDRA-1-FLASH-DERISKED
```
