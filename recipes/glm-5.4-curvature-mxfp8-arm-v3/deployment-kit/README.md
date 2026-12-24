# Deployment Kit — `GLM-5.4-DERISKED`

Turnkey deployment scripts and live verification tools for `Blackfrost-Research/GLM-5.4-DERISKED` (Curvature-Weighted DWM) at full **`1,048,576`-token native context** with built-in MXFP8 NextN MTP (`EAGLE 5/1/6 + --speculative-use-block-verification`) speculative decoding on `8× NVIDIA B300` (`TP=8`).

## Files

| File | Purpose |
|---|---|
| [`SERVE.md`](SERVE.md) | Pinned SGLang image digest, verified flags, 3-way speculative decoding shootout, memory profile, and sampling guidance |
| [`launch_glm54_derisked_sglang_b300_tp8.sh`](launch_glm54_derisked_sglang_b300_tp8.sh) | Validated `8× NVIDIA B300` (`TP=8`, `1,048,576` context) SGLang launcher with built-in NextN MTP (`EAGLE 5/1/6 + block verification`) and persistent kernel caches |
| [`verify_endpoint.py`](verify_endpoint.py) | Live endpoint readiness, thinking-ON `reasoning_content` (`glm45`), streaming decode speed, multi-turn recall, and `glm47` tool-call verifier |

## Quickstart

```bash
export MODEL_DIR=/models/GLM-5.4-DERISKED
bash deployment-kit/launch_glm54_derisked_sglang_b300_tp8.sh

# Once /v1/models responds, run full live verification:
python3 deployment-kit/verify_endpoint.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model GLM-5.4-DERISKED
```
