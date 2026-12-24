# Deployment Kit — `Blackfrost-Research/Ergo-DERISKED-MXFP8`

Everything required to serve **`Ergo-DERISKED-MXFP8`** at **full `1,048,576` context (`1M`)**, **`131,072` max output**, **high concurrency (`--max-num-seqs 512`, `24.08M` GPU KV tokens = `22.96×` simultaneous 1M contexts)**, native **`ergo` reasoning + tool calling**, and full **prefix-cache & streaming usage telemetry** on **8× NVIDIA B300 (`sm_103`, TP=8 + EP=8)**.

## Files in This Kit

| File | Purpose |
|---|---|
| [`SERVE.md`](SERVE.md) | Complete validated serving reference (exact image pin, hardware topology, parser/sampling contract, measured readiness ladder) |
| [`AGENTS.md`](AGENTS.md) | Step-by-step executable deployment instructions for automated agents & operators |
| [`launch_ergo_derisked_b300_tp8.sh`](launch_ergo_derisked_b300_tp8.sh) | Exact production Docker launch command (`vllm/vllm-openai:amazon-fmr-ergo`, 1M ctx, 512 seqs, telemetry flags enabled) |
| [`ergo_public_front.py`](ergo_public_front.py) | Optional hardened Bearer-authenticated reverse proxy (`reasoning` ↔ `reasoning_content` aliasing + RAM-only multi-turn reasoning LRU for `mini-swe-agent` / `harbor` KV prefix-cache preservation) |
| [`ergo_bench_preflight.py`](ergo_bench_preflight.py) | Live 5-check readiness verifier (`/v1/models`, streaming + usage, `temp=0`, multi-turn tool calls, prefix-cache telemetry) |

## Pinned Runtime Image

- **Image Tag:** `vllm/vllm-openai:amazon-fmr-ergo`
- **RepoDigest:** `vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b`
- **Image ID:** `sha256:a1e9cea0363378dd75ea97518e0db49499642d352c84047566318ef30c67c641`
- **vLLM Version:** `0.1.dev26190+g7fd7b0f93.d20261201` (`vllm-frontend-rs`, Python 3.14)

## Quick Start

```bash
# 1. Pull pinned image
docker pull vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b
docker tag vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b vllm/vllm-openai:amazon-fmr-ergo

# 2. Launch Ergo-DERISKED-MXFP8 (set MODEL_DIR to your local weights path)
MODEL_DIR=/models/Ergo-DERISKED-MXFP8 bash deployment-kit/launch_ergo_derisked_b300_tp8.sh

# 3. Verify live endpoint (streaming, tool calling, prefix-cache & usage telemetry)
python3 deployment-kit/ergo_bench_preflight.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Ergo-DERISKED-MXFP8
```
