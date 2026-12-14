# Deployment Kit — `DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (`1M` Context · `DSpark`)

Turnkey deployment kit for serving **`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`** on **vLLM `0.35.0`** (`8× NVIDIA B300`, `TP=8`, native `1,048,576`-token context, FP8 KV cache, CPU-offloaded Engram, and 5-token **DSpark** speculative decoding).

> **Prefer zero-ops instant API access?**
> We host this exact checkpoint with **Zero Data Retention (ZDR)**, full `1,048,576` context, and DSpark speculative decoding on the **[Blackfrost AI API](https://blackfrostai.com)** ([API docs](https://blackfrostai.com/api)).

## Contents

| File | Purpose |
|---|---|
| [`SERVE.md`](SERVE.md) | Pinned Docker image digest, memory topology, measured latency/throughput, and client parser contract |
| [`launch_dsv41_1214_b300_tp8.sh`](launch_dsv41_1214_b300_tp8.sh) | Verified `8× NVIDIA B300` (`TP=8`) Docker launcher script with configurable `MODEL_DIR`, `HOST`, `PORT`, and `CACHE_ROOT` |
| [`verify_endpoint.py`](verify_endpoint.py) | End-to-end endpoint verifier: `/v1/models` (`1,048,576`), deterministic math, streaming TTFT & decode `tok/s`, prefix-cache hit check, reasoning parser check, and DSML tool-calling smoke |

## Quick Start (`8× NVIDIA B300`)

```bash
# 1. Download checkpoint (48 shards, 510.30 GB)
hf download Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  --local-dir /models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8

# 2. Optional: Verify shard integrity against SHA256SUMS
(cd /models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 && sha256sum -c SHA256SUMS)

# 3. Launch vLLM 0.35.0 at full 1,048,576 context + DSpark 5-tok spec decode
chmod +x deployment-kit/launch_dsv41_1214_b300_tp8.sh
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  ./deployment-kit/launch_dsv41_1214_b300_tp8.sh

# 4. Run full readiness & throughput verification once ready (~365–447s)
python3 deployment-kit/verify_endpoint.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model DeepSeek-V4.1-Flash-1214-Derisked
```
