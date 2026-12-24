# Deployment Kit — `DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (v2)

Turnkey deployment scripts and live verification tools for `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (Curvature-Weighted DWM v2) at full **`1,048,576`-token native context** with **DSpark 5-token speculative decoding** and **NVIDIA Megakernel** on `4× NVIDIA B300` (`TP=4`).

## Files

| File | Purpose |
|---|---|
| [`SERVE.md`](SERVE.md) | Pinned SGLang image digest, verified flags, memory profile, sampling guidance, and measured telemetry |
| [`launch_dsv41_1214_sglang_b300_tp4.sh`](launch_dsv41_1214_sglang_b300_tp4.sh) | Validated `4× NVIDIA B300` (`TP=4`, `1,048,576` context) SGLang launcher with NVIDIA Megakernel + DSpark |
| [`verify_endpoint.py`](verify_endpoint.py) | Live endpoint readiness, thinking-ON `reasoning_content`, prefix-cache hit, streaming decode speed, and DSML tool-call verifier |

## Quickstart

```bash
export MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8
bash deployment-kit/launch_dsv41_1214_sglang_b300_tp4.sh

# Once /v1/models responds, run full live verification:
python3 deployment-kit/verify_endpoint.py \
  --base-url http://127.0.0.1:8000 \
  --model DeepSeek-V4.1-Flash-1214-Derisked
```
