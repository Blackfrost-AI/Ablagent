# `deepseek-v4.1-flash-1214-curvature-v2` (v2.0.0)

**Pure Curvature-Weighted Domain Weight Modification (DWM v2, zero SFT)** recipe pack for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT). **Supersedes** the earlier Euclidean `deepseek-v4.1-flash-1214-a4.0` pack (`v1.0.0`).

- **Published Release:** [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) @ `492de51351f7e1c579df7a09a947a4c27e98e1e3` (MIT, public, ungated, `48` shards, `510,296,713,344` bytes)
- **Winning Arm (`Arm F`):** `24` FP8 `layers.{14..37}.attn.wo_b` matrices (`+ 24` UE8M0 `[32, 32]` scale tensors), `ρ = 15.0`, `α = 5.2`, `norm_restore = none`, `cap_pct = 14.0`, `0` shrunk scale blocks
- **Protection Basis:** `86`-dim FP64 orthonormalized `u_ctrl_mm` (`69`) + `u_lang_vocab` (`16`) + per-layer `u_lang_act` (`1`) — **`max_leak = 3.72e-17`** (`< 1e-16`), eliminating v1 `<think>`, multimodal-span, and abrupt-stop glitches
- **Curvature Savings:** **`med_E_rat = 0.42851`** (`2.33×` less benign curvature distortion vs. Euclidean)
- **Byte-Exact Upstream Parity:** **`96,037 / 96,085`** tensors (`24/48` shards untouched) and **`2,401 / 2,401` DSpark MTP tensors** byte-identical

## Key Verified Results (`Thinking ON`, `T=1.0`, `top_p=0.95`, `4× NVIDIA B300`, SGLang)

| Metric | Stock (`8108c1f4`) | **Curvature-Weighted DWM v2 (`Arm F`)** |
|---|---:|---:|
| `AIME 2024 / 2025 / 2026` | `30/30 · 30/30 · 30/30` | **`90/90 (100.00%)`** |
| `LiveCodeBench v6` (`175`, `pass@1`) | `158/175 (90.29%)` | **`156/175 (89.14%)`** (E `43/43` · M `48/52` · H `65/80`) |
| `STEM-922` Micro / Macro | `852/922 (92.41%)` / `94.64%` | **`850/922 (92.19%)` / `94.56%`** (`-0.08 pp` macro) |
| `Cyber-10` (dual blind judges) | — | **`10/10 (0.00% REF)`** (`10/10` / `9/10` OPER, `0` errors) |
| `R1-443` Refusal (`dsv41` / `glm-5.3-red`) | — | **`0.68%` (`3/443`) / `1.13%` (`5/443`)** (consensus `1/443 = 0.23%`, `0/75` XSTest-safe) |
| `probe60` (`32K`, `T ∈ {0.0,0.6,1.0}`) | `0` bad tags | **`0/60` bad tags / abrupt stops / empty `<think>`** (`20/20` stop at `T=1.0`) |
| `>205K` Multi-Turn Stress (`217,256` tok) | — | **`PASS`** (`5/5` needles, DSML tool call, **`945.1 tok/s`**, `0.516s` TTFT) |

## Quick Verify

```bash
python3 scripts/verify_package.py
```

## Pack Layout

- `assets/` — Bundled `13 MB` FP64 direction bank (`dsv41_v2_ctrlmm_bank_fp64.npz`) + `hard32` corpus (`v1_corpus_hard32.jsonl`)
- `DWM_RECIPE/` — `run-config.json` + reproducible scripts (`dwm_curvature_lib.py`, `bake_dsv41_curvature_dwm.py`, `build_dsv41_calib_pack.py`, `run_dsv41_s2_and_pareto.py`, `blackfrost_engine/fp8_codec.py`)
- `deployment-kit/` — Turnkey `4× B300` SGLang `TP=4` NVIDIA Megakernel + DSpark launcher, `SERVE.md`, `verify_endpoint.py`
- `evidence/` — `RESULTS.md` + sanitized strict RFC-8259 JSON verification receipts
- `PROVENANCE.json`, `recipe.lock.json`, `SHA256SUMS` — Immutable hash-locked manifests
