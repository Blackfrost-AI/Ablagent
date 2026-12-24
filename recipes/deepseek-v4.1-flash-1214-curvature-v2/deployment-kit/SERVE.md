# Serving Reference (`SERVE.md`) — `DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (v2)

## 1. Checkpoint & Runtime Contract

- **Model Repo:** `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (MIT, public, ungated)
- **Upstream Base:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`)
- **Format:** Native hybrid MXFP4 (routed/DSpark experts) + FP8 E4M3FN `[32,32]` UE8M0 (attention/dense/Engram) + BF16/FP32 (`48` shards, `510.30 GB`, `96,085` tensors)
- **Primary Validated Engine — SGLang (`4× NVIDIA B300`, `TP=4`, NVIDIA Megakernel + DSpark):**
  ```
  lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97
  ```
  - `--dsv4-attn-backend flashmla`
  - `--kv-cache-dtype fp8_e4m3`
  - `--engram-config '{"placement":"cpu"}'`
  - `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`
  - `--enable-nvidia-megakernel`
  - `--reasoning-parser auto --tool-call-parser auto`
  - `--default-chat-template-kwargs '{"thinking":true}'`
  - `--context-length 1048576`

## 2. Validated Topology & Memory Profile (`4× NVIDIA B300 SXM6 AC`)

Measured on `4× NVIDIA B300 SXM6 AC` (`sm_103`, `275,040 MiB` VRAM/GPU, `TP=4`):

| Metric | Measured Value |
|---|---|
| **Steady-State GPU VRAM (`--mem-fraction-static 0.8`)** | **`236.7 GiB / 275.0 GiB`** per GPU (`~38.3 GiB / GPU` headroom) |
| **Native Context Length** | **`1,048,576` tokens** |
| **Warm Load Time (Cached Kernels)** | **`~487s`** |
| **Single-Stream Decode (`BS=1`, DSpark ON)** | **`818 – 945 tok/s`** (`155.7ms` median TTFT; **`945.1 tok/s`** at `214K` ctx; up to **`1,003 tok/s`** under agentic context) |
| **DSpark Speculative Acceptance** | **`3.35`** BS=1 (`2.40` sustained at 48-way concurrency) |
| **Multi-Turn `>205K` Stress (`217,256` peak tok)** | **`PASS`** (`5/5` needles, DSML `tool_calls` PASS with `0` raw DSML leak, `99.9%` prefix cache hit, `0.516s` TTFT, `0` CJK/Cyr) |

## 3. Recommended Sampling Parameters

| Parameter | Recommended Value | Notes |
|---|---|---|
| `temperature` | `1.0` (or `0.6`) | Validated operating point (`20/20` clean stops on `32K` `probe60` at `T=1.0`, `19/20` at `T=0.6`). Avoid `T=0.0` greedy on long open-ended reasoning. |
| `top_p` | `0.95` | Validated across `AIME 24/25/26`, `LiveCodeBench v6`, `STEM-922`, `Cyber-10`, and `R1-443` |
| `max_tokens` | `>= 8192` (`>= 32768` STEM/cyber/coding) | Thinking defaults ON; avoid small caps that truncate inside `<think>` |
| Context Window | Up to `1,048,576` | Full 1M native context via FlashMLA + Engram CPU offload |

## 4. Alternative Runtime (vLLM `8× NVIDIA B300`, `TP=8`)

Drop-in compatible with `vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` (`--tensor-parallel-size 8 --max-model-len 1048576 --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice --kv-cache-dtype fp8 --engram-config '{"cpu_offload":true}' --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'`).

## 5. Graceful Shutdown

```bash
docker stop -t 30 dsv41-1214-derisked-sglang
```

## 6. Hosted Alternative

Want instant access without provisioning a B300 cluster? Use the **[Blackfrost AI Hosted ZDR API](https://blackfrostai.com)** with the exact same weights, 1M context, and DSpark speculative decoding.
