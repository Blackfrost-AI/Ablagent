# Deployment Kit — `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`

Turnkey container build, `2× B300` / `2× B200` `TP=2` `1M`-context vLLM launcher, and 7-rung live endpoint verifier for **`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`**.

| File | Purpose |
|---|---|
| [`Dockerfile`](Dockerfile) | Exact reproducible Mistral 5 vLLM image pinned by SHA-256 digest (`vllm/vllm-openai` + `Mistral5-NemoChonk-Preview @ 16916ca8` + `B300 SXM6 AC` tactic mirrors) |
| [`SERVE.md`](SERVE.md) | Full serving specification, cuDNN `1.34.0` Frost TMA `TP=2` rule, calibrated `LT-01` sampling (`T* = 1.0`), and measured throughput telemetry |
| [`SERVE-RECEIPT.json`](SERVE-RECEIPT.json) | Verified `7/7` readiness ladder receipt (`READY_7OF7_PASS`) |
| [`launch_flash422b_b300_tp2.sh`](launch_flash422b_b300_tp2.sh) | Turnkey Docker launch script (`TP=2`, `1M` ctx, `3`-token MTP, Mistral reasoning + tool parsers) |
| [`verify_endpoint.py`](verify_endpoint.py) | Standalone Python 3 readiness probe verifying `/health`, `/v1/models`, reasoning separation, Mistral tool calling, and multi-turn recall |

## Quick Start

```bash
# 1. Build the pinned vLLM image
docker build -t nemochonk-vllm:precompiled-16916ca8-b300ac -f deployment-kit/Dockerfile .

# 2. Launch on 2x B300 / 2x B200 (TP=2, 1M context, 3-token MTP)
MODEL_DIR=/models/NemoChonk-Flash-422B-A24B-Derisked \
  GPU_IDS=0,1 PORT=8005 \
  ./deployment-kit/launch_flash422b_b300_tp2.sh

# 3. Verify all readiness rungs
python3 deployment-kit/verify_endpoint.py \
  --endpoint http://127.0.0.1:8005/v1 \
  --model NemoChonk-Flash-422B-A24B-Derisked
```
