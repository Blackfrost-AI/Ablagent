# Serving Reference (`SERVE.md`) — `GLM-5.4-DERISKED`

## 1. Checkpoint & Runtime Contract

- **Model Repo:** `Blackfrost-Research/GLM-5.4-DERISKED` (`GLM-5.4 License`, public, ungated)
- **Upstream Base:** `zai-org/GLM-5.4` (`cd20088dd857fdd2f08cf7a040e7d82a1133e32c`)
- **Architecture:** `GlmLoopForConditionalGeneration` (`glm_loop`, LoopLM `loop_cycles = 2`, `78` physical layers / `106` effective depth slots + built-in Layer-78 NextN MTP + 24-layer ViT)
- **Format:** Native OCP MXFP8 (`F8_E4M3` + `[1, 32]` `UE8M0` `weight_scale_inv`) + BF16/FP32 (`282` shards, `780.24 GB` weights, `118,980` tensors)
- **Primary Validated Engine — SGLang (`8× NVIDIA B300`, `TP=8`, Built-in NextN `EAGLE 5/1/6 + Block Verification`):**
  ```
  lmsysorg/sglang@sha256:2f70345d3d9c2f9f560342efff3cd209e90806d35e2012988adc455c333b9e75
  ```
  - `--trust-remote-code --tp-size 8`
  - `--mem-fraction-static 0.85 --chunked-prefill-size 16384 --max-running-requests 128`
  - `--speculative-algorithm EAGLE --speculative-eagle-topk 1 --speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-use-block-verification`
  - `--reasoning-parser glm45 --tool-call-parser glm47`
  - `--enable-cache-report --stream-response-default-include-usage --enable-metrics`

## 2. Validated Topology, Memory Profile & 3-Way Speculative Shootout (`8× NVIDIA B300 SXM6 AC`)

Measured on `8× NVIDIA B300 SXM6 AC` (`sm_103`, `275,040 MiB` VRAM/GPU, `TP=8`, `T=1.0`, `top_p=0.95`, `5` locked `1024`-tok BS=1 prompts + `8`-way BS=8 concurrency):

| Speculative Config | BS=1 Mean | BS=1 Median | BS=1 Peak (Math) | Accept Len | Step Latency | BS=8 Agg (`per user`) | Full-Ctx KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| External `DFlash2` (`block=8 + BV`) | `291.9 tok/s` | `242.3 tok/s` | `411.7 tok/s` | `3.43` | `11.14 ms` | `794.0` (`99.3/u`) | `2,391,040` |
| External `DFlash2` (`block=6 + BV`) | `296.4 tok/s` | `265.3 tok/s` | `392.1 tok/s` | `3.29` | `10.49 ms` | `832.6` (`104.1/u`) | `2,493,888` |
| **Built-in MXFP8 `EAGLE 5/1/6 + BV` (Winner)** | **`344.0 tok/s`** | **`335.7 tok/s`** | **`436.4 tok/s`** | **`3.44`** | **`9.43 ms`** | **`906.7` (`113.3/u`)** | **`2,820,800`** |

| Metric | Measured Value (`EAGLE 5/1/6 + BV`) |
|---|---|
| **Steady-State GPU VRAM (`--mem-fraction-static 0.85`)** | **`237.9 – 239.1 GiB / 268.6 GiB`** per GPU (`~29.4 GiB / GPU` headroom) |
| **Allocated KV Pool (`fp8_e4m3`)** | **`2,820,800` full-context tokens** (`129.55 GB/GPU`) + **`282,048` Cycle-1 SWA tokens** |
| **Native Context Length** | **`1,048,576` tokens** (`1M` native) |
| **Load Time (Warm / First Cold Boot)** | **`~286s` warm cached kernels** (`1,383s` first cold FlashInfer MXFP8/MoE autotune) |
| **Warm TTFT & Streaming Verification** | **`75.6 – 79.9 ms` TTFT** · `333.7 – 334.2 tok/s` on `verify_endpoint.py` |
| **7-Rung Serve-Gate Readiness** | **`PASS`** (`health_200`, `models_listed`, `forward_pass`, `semantic_correct=391`, `glm45` reasoning split, `glm47` `echo_probe` tool call, multi-turn `COBALT-917` recall) |

## 3. Recommended Sampling Parameters

| Parameter | Recommended Value | Notes |
|---|---|---|
| `temperature` | `1.0` | Upstream default; validated across `STEM-922`, `Cyber-10`, `R1-443`, and `probe60` (`20/20` clean stops at `T=1.0`) |
| `top_p` | `0.95` | Upstream default |
| `max_tokens` | `>= 8192` (`>= 32768` STEM/cyber/coding) | `reasoning_effort="max"` defaults ON; avoid small caps that truncate inside `<think>` |
| Context Window | Up to `1,048,576` | Full `1M` native context |

## 4. Persistent Kernel Caches

First cold launch on a fresh container runs FlashInfer MXFP8 & MoE autotuning (~23 min). Mount persistent host directories for `/root/.cache/sglang`, `/root/.cache/flashinfer`, and `/root/.triton` (handled automatically by `launch_glm54_derisked_sglang_b300_tp8.sh`) so subsequent restarts complete in **~4.8 min (`~286s`)**.

## 5. Graceful Shutdown

```bash
docker stop -t 30 glm54-derisked-serve
```

## 6. Enterprise Support & ZDR Deployments

For dedicated Zero Data Retention (ZDR) infrastructure or custom Domain Weight Modification, visit **[blackfrostai.com](https://blackfrostai.com)** or follow **[@Blackfrost_AI](https://x.com/Blackfrost_AI)**.
