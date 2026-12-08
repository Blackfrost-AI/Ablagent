# `Ergo-DERISKED-MXFP8` — Validated Production Serve Specification (`SERVE.md`)

- **Model:** `Blackfrost-Research/Ergo-DERISKED-MXFP8` (derived from `Amazon-FMR/Ergo-mxfp8` @ `badd2eca7a6b08fac13d11766c3b207084f7737c`)
- **Format:** Native upstream MXFP8 (`F8_E4M3` + `UE8M0` block-32) routed experts + BF16 attention/shared/embeddings + FP32 sandwich norms (65 safetensors shards, `~1.17 TB` total logical / `~665 GB` modified delta)
- **Validated Hardware:** 8× NVIDIA B300 (`sm_103`, 275 GiB/GPU = 2.2 TiB VRAM), `TP=8`, `EP=8`, `DP=1` (`b300_tp8` preset, no speculative draft model)

## Pinned Runtime Image

- **Tag:** `vllm/vllm-openai:amazon-fmr-ergo`
- **RepoDigest:** `vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b`
- **Image ID:** `sha256:a1e9cea0363378dd75ea97518e0db49499642d352c84047566318ef30c67c641`
- **vLLM Version:** `0.1.dev26190+g7fd7b0f93.d20261201` (Rust frontend `VLLM_USE_RUST_FRONTEND=1`)

## Required Environment Variables

| Variable | Value | Purpose |
|---|---|---|
| `VLLM_USE_RUST_FRONTEND` | `1` | High-concurrency Rust HTTP frontend (`vllm-frontend-rs`) |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `1800` | Allows cold weight load + FlashInfer/CUDA graph warmup |
| `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS` | `2048` | Sequence-parallel fused all-gather threshold (official `b300_tp8`) |
| `VLLM_ENABLE_GEMM_RS` | `1` | GEMM + ReduceScatter fusion for B300 TP=8 |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces allocator fragmentation at 1M context |

## Exact Validated Launch Command

```bash
docker run -d --name ergo-derisked-mxfp8 --restart=unless-stopped \
  --gpus all --privileged --ipc=host --network host \
  -v /:/host \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS=2048 \
  -e VLLM_ENABLE_GEMM_RS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm/vllm-openai:amazon-fmr-ergo \
  /host/models/Ergo-DERISKED-MXFP8 \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-force-include-usage \
  --async-scheduling \
  --enable-expert-parallel \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --moe-backend deep_gemm_mega_moe \
  --attention-backend FLASHINFER \
  --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers sliding_window \
  --enable-batch-sharded-sampling \
  --max-num-seqs 512 \
  --max-num-batched-tokens 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser ergo \
  --tool-strict-level function \
  --reasoning-parser ergo \
  --attention-config '{"disable_flashinfer_q_quantization":true,"use_trtllm_attention":true,"flashinfer_balanced_decode":true,"flash_attn_balanced_decode":true}' \
  --host 127.0.0.1 --port 8000 \
  --served-model-name Ergo-DERISKED-MXFP8
```

> **Host mount note:** On overlayfs container hosts where direct subdir bind mounts fail, mount `-v /:/host --privileged` and pass `/host/models/Ergo-DERISKED-MXFP8`. Leave `--gpu-memory-utilization` unset per the official `b300_tp8` recipe.

## Measured Serving Metrics (8× B300)

| Metric | Measured Value |
|---|---|
| Cold container load → `/v1/models` ready | **`284–285 s`** |
| Context / Max Output | **`1,048,576` ctx / `131,072` max_new_tokens** |
| Max Concurrent Sequences | **`--max-num-seqs 512`** |
| GPU KV Cache Capacity | **`112.02 GiB / GPU` = `24,078,679` tokens (`22.96×` simultaneous 1M contexts)** |
| Single-Stream Decode Throughput | **`95.1–98.8 tok/s`** |
| Sustained Aggregate Decode (`16` concurrent) | **`~950 tok/s` (`0.5%` KV utilization)** |
| Streaming + Tool Calling (`ergo` parsers) | **PASS** (non-streaming & SSE streaming, multi-turn `tool_calls` → `role=tool` → `stop`) |
| Prefix-Cache & Usage Telemetry | **PASS** (`prompt_tokens_details.cached_tokens` + `stream_force_include_usage: true`) |

## Reasoning Field & Multi-Turn Agent Proxy Note

- `vllm-frontend-rs` with `--reasoning-parser ergo` accepts **both** `reasoning` and `reasoning_content` on incoming assistant messages, and emits `reasoning` on outgoing responses.
- For agentic harnesses (`mini-swe-agent`, `harbor` / `terminus-2`, `litellm`) that expect `reasoning_content` or strip assistant reasoning on subsequent tool turns, place [`ergo_public_front.py`](ergo_public_front.py) in front of `127.0.0.1:8000`:
  - Aliases `reasoning` ↔ `reasoning_content` in both JSON and SSE streaming deltas.
  - Restores stripped assistant reasoning from a bounded RAM-only LRU (`8,192` entries, zero disk persistence) so `chat_template.jinja` renders `<ctrl1>...<ctrl2>` identically and keeps vLLM prefix cache warm (verified **`448 / 448 = 100%` `cached_tokens` hit** on Turn 2).
  - Enforces constant-time Bearer / `X-API-Key` authentication and strips internal `root`/`parent` fields.

## Sampling Contract

- **Production / Official Ergo:** `temperature = 1.0`, `top_p = 0.99` (or `top_p = 0.95` for Blackfrost STEM-922 / SWE-bench / Terminal-Bench parity), thinking **ON** (`enable_thinking = true` by default in `chat_template.jinja`).
- **Deterministic / Greedy Parity:** `temperature = 0.0`, `top_p = 1.0`.
