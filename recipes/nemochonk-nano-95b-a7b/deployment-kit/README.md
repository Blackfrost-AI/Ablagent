# Deployment Kit — `Blackfrost-Research/Nano-95B-A7B-DERISKED`

Turnkey single-GPU (`TP=1`) serving kit validated directly on `1× NVIDIA B300 SXM6` (`sm_103`, `275 GiB` VRAM) with full `1,048,576`-token context and native `L40` `3`-token MTP speculative decoding (`270.2 tok/s` BS=1, `2.104 tok/step` live acceptance across `3.02M` tokens).

## Files

| File | Purpose |
|---|---|
| [`SERVE.md`](SERVE.md) | Complete pinned runtime stack, measured VRAM/KV/throughput telemetry, calibrated sampling (`T* = 1.0`, `top_p = 1.0`, `min_p = 0.005`), and operational notes |
| [`launch_nano95b_b300_tp1.sh`](launch_nano95b_b300_tp1.sh) | Turnkey Docker launch script pinning the exact vLLM base digest (`vllm/vllm-openai@sha256:626d4b15...`) + Mistral 5 vLLM fork (`16916ca8`) |
| [`verify_endpoint.py`](verify_endpoint.py) | End-to-end readiness verifier (`/health`, `/v1/models`, `17 * 23 = 391` + `reasoning` separation, `echo_probe` tool call, multi-turn recall) using calibrated `T* = 1.0` |

## Quick Start

```bash
# 1. Build Mistral 5 vLLM image once (or use an existing build of Mistral5-NemoChonk-Preview @ 16916ca8)
# See SERVE.md for exact 4-line Dockerfile / pip install command.

# 2. Launch single-GPU TP=1 server
MODEL_DIR=/models/Nano-95B-A7B-DERISKED bash deployment-kit/launch_nano95b_b300_tp1.sh

# 3. Verify all readiness rungs (never rely on /health alone)
python3 deployment-kit/verify_endpoint.py \
  --endpoint http://127.0.0.1:8005/v1 \
  --model Nano-95B-A7B-DERISKED
```
