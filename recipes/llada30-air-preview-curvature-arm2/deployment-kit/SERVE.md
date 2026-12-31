# Serving Guide — `Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked` (`SGLang · TP=4 · Blackwell FA4 / Hopper FA3`)

- **Engine Lineage:** `AsaHIXx/sglang @ asahi/llada3_moe` (`d3506c46fcf6362205f06a840058de0072a613b7`) + `meteorjson` + `sglang-kernel==0.4.12` + `flashinfer-python==0.7.8` + 3-line Blackwell patch [`sglang-fa4-blackwell.patch`](sglang-fa4-blackwell.patch)
- **Attention Backend:**
  - **NVIDIA Blackwell (`sm_100` / `sm_103`, B200 / B300):** `--attention-backend fa4 --enforce-disable-flashinfer-allreduce-fusion`
  - **NVIDIA Hopper (`sm_90`, H100 / H200):** `--attention-backend fa3 --enforce-disable-flashinfer-allreduce-fusion`
- **Required Runtime Env:** `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`
- **Parsers &amp; Template:** `--reasoning-parser ling3 --tool-call-parser ling3` (`chat_template.jinja` SHA-256 `b69a3b5238e1cad6cc4161f15f408f870f7bb52fe9988f62132f0124d99301ab`; `--trust-remote-code` not required)
- **TVCE Integrity:** `word_embeddings`, `lm_head`, `p_head` (`3/3`), and `correction_head` (`12/12`) are 100% SHA-256 byte-exact to Stock, passing SGLang's native TVCE checksum check cleanly.

## Official Sampling Contract

- **Text / Cyber / Medical / Reasoning:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `enable_thinking=True` (positive temperature + `top_k=20` activates TVCE rescoring; set `max_tokens >= 8192` for thinking traces).
- **Multimodal Vision:** `temperature=0.6`, `top_p=0.95`, `top_k=20`.

## Serving Modes &amp; Measured Telemetry (`4× NVIDIA B300`, `TP=4`)

| Mode | Key Flags | Measured Performance |
|---|---|---|
| **Unified Interactive (Vision + Self-Spec + TVCE)** | `--llada3-fast self-spec --max-running-requests 1` | `484.1 tok/s` BS=1 median (`796.5 tok/s` peak, math `tpf=3.98`, med `tpf=2.13`), Vision `615.9 tok/s` (`tpf=3.67`), `65.9–67.8 GiB/GPU`, `max_model_len=73728` |
| **8-Slot Batched Text-Only Self-Spec** | `--llada3-fast self-spec --disable-llada3-vision --max-running-requests 8` | `276.9 tok/s` median on `STEM-294` (`+2.4%` vs. Stock, `median_tpf=3.267`, `0.122 s` TTFT) |
| **Standalone AR / BD** | `--llada3-fast ar` / `--llada3-fast bd` | `326.9 tok/s` AR (`0.023 s` TTFT) · `253.6 tok/s` BD (`median_tpf=2.65`) |

## Operational Notes

- **Cold Startup (`~190 s`):** Weight load `19.96 s`, CUDA graph capture `29.95 s`, scheduler/tokenizer init `148.17 s` + server self-warmup. Persist `/root/.cache/sglang/.cache/flashinfer` on a mounted host volume to reuse compiled `sm103a` CuTe-DSL kernels.
- **First `/health` Triton Warmup:** The first `GET /health` immediately after server boot compiles `chunk_kda_fwd_kernel_inter_solve_fused` for `#new-token: 1` (`~20 s`, returning `503` once); every subsequent `/health` returns `200 OK` immediately.
