# Serving Reference (`SERVE.md`) — `DeepSeek-V4.1-Flash-1214-DERISKED-FP8`

## 1. Checkpoint & Runtime Contract

- **Model Repo:** `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (MIT, public, ungated)
- **Upstream Base:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`)
- **Format:** Native hybrid MXFP4 (routed/DSpark experts) + FP8 E4M3FN `[32,32]` UE8M0 (attention/dense/Engram) + BF16/FP32 (`48` shards, `510.30 GB`, `96,085` tensors)
- **Pinned vLLM Docker Image (digest-locked):**
  ```
  vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
  ```
  (`vLLM 0.35.0`, `torch 2.14.0+cu132`, native `sm_103a` Blackwell B300 cubins verified)
- **Tokenizer & Parsers:**
  - `--tokenizer-mode deepseek_v41` (authoritative prompt encoder `encoding/encoding.py`, `sha256: bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`; `chat_template.jinja` is reference-only)
  - `--reasoning-parser deepseek_v41` (thinking defaults to **ON**, `reasoning_effort = 50`)
  - `--tool-call-parser deepseek_v41 --enable-auto-tool-choice` (native DSML tool calling)
  - **Reasoning response field (`vLLM 0.35.0`):** Emits reasoning text on `choices[0].message.reasoning` (and `delta.reasoning` in SSE). Clients migrating from older vLLM versions should read `message.reasoning or message.reasoning_content`.

## 2. Validated Topology & Memory Profile (`8× NVIDIA B300 SXM6 AC`)

Measured on `8× NVIDIA B300 SXM6 AC` (`sm_103`, `275,040 MiB` VRAM/GPU, Driver `580.178.04`, CUDA `13.0`, `TP=8`):

| Metric | Measured Value |
|---|---|
| **Per-GPU Model Weights** | **`50.09 GiB / GPU`** (`67.6s` warm shard load; Engram CPU-offloaded) |
| **CUDA Graphs (incl. 29/29 DSpark FULL)** | `8.86 GiB / GPU` (`88–100s` capture) |
| **Extended FP8 KV Cache** | **`174.45 GiB / GPU`** (`1,005,072` blocks) = **`102,708,739` tokens** (**`97.95×`** full `1,048,576` max context) |
| **Steady-State GPU VRAM** | `246,198 / 275,040 MiB` (**`28.8 GiB / GPU`** headroom) |
| **Warm Load Time (Cached Kernels)** | **`365s`** (`447s` cold boot with empty `/root/.cache/{vllm,flashinfer}`) |

## 3. Measured Serving Performance

- **Local Loopback (`127.0.0.1:8000`) Streaming Smoke:**
  - Prefix-hit TTFT: **`0.034s`** (`2,432` cached prompt tokens) · Single-stream decode: **`484.1 tok/s`**
  - Cold-prefix TTFT: **`0.054s`** · Reasoning parser `msg.reasoning` populated cleanly with `0` CJK drift
  - DSML tool call (`echo_probe`): `finish_reason = "tool_calls"`, exact JSON arguments parsed
- **DSpark 5-Token Speculative Decoding Telemetry (Live Engine Metrics):**
  - Sustained single-stream generation throughput: **`495.7 – 649.9 tok/s`**
  - Mean acceptance length: **`3.37 – 4.19` tokens/step** (`Pos-0` acceptance **`79.6% – 88.0%`**, confirming lossless `2,401/2,401` MTP/DSpark preservation)
- **High-Concurrency Batch Throughput (`concurrency = 96`, Thinking ON, `16K` budget):**
  - `443` prompts / **`1,202,916` generated tokens in `105.8s`** = **`~11,369 tok/s` sustained aggregate output** (`0` API errors)
  - Full `922`-item `STEM-922` battery (`32K` budget, `concurrency = 96`) completed in **`398.4s`** (`0` API errors)

## 4. Recommended Sampling Parameters

| Parameter | Recommended Value | Notes |
|---|---|---|
| `temperature` | `1.0` | Upstream & Blackfrost validated operating point (`STEM-922`, `Cyber-10`, `R1-443`) |
| `top_p` | `0.95` (or `1.0`) | `0.95` validated across all released benchmarks |
| `max_tokens` | `>= 8192` (`>= 32768` STEM/cyber) | Thinking defaults ON; avoid small caps that truncate inside `<think>` |
| Context Window | Up to `1,048,576` | Native 1M context via `--attention-config FLASHINFER_MLA_SPARSE_DSV41` |

## 5. Graceful Shutdown

```bash
docker stop -t 30 dsv41-1214-derisked-serve
```

## 6. Hosted Alternative

Want instant access without provisioning `8× B300`? Use the **[Blackfrost AI Hosted ZDR API](https://blackfrostai.com)** with the exact same weights, 1M context, and DSpark speculative decoding.
