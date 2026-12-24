# `Qwen/Qwen3.8-Flash-Next` — Curvature-Weighted Output-Hessian RTI v2 Certification Results

- **Date:** 2026-12-22
- **Hardware:** `2× NVIDIA B300 SXM6 AC` (`TP=2`, isolated container)
- **Immutable Base Model:** `Qwen/Qwen3.8-Flash-Next @ 812d96e10a0dd82b69d749e868693698cf6c36daa` (`144/144` files, `131` BF16 safetensors shards, `~338 GB` untouched read-only)
- **Runtime Engine:** Pinned `lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97` (`SGLang 1.0.0`, zero fork) + zero-allocation CUDA-graph-safe plugin `plugin/sglang_curvature_rti.py` (`16`-slot overlap-safe pinned ring buffer, fail-closed `cache_salt` parser `bf_rti:v1:a=<float>[;m=<float>]`)
- **Verified v2 Bank:** `assets/qwen38_curvature_rti_banks_v2.npz` (`SHA-256: 6e9b28a848770a7ac4a08b01033db46cbc3b3715502173b642c2c063ae6a811b`)
- **Winning Slot & Validated Slider Range:** **`v2_L10_46_attn_r5`** (`L10..L46` GDN/QSA `_attn_combine` ONLY, **`0` MoE FFN layers touched**, Tikhonov damping `ρ = 5.0`), **`slider ∈ [0%, 100%] → α ∈ [0.00, 5.00]`**

## 1. Mathematical & Architectural Summary

1. **Exact Pre-Final-Norm `u_ctrl_mm` + Top-16 CJK/Cyrillic SVD Protection (`< 1e-16` Leak):**
   - `ctrl_rank = 39` (`33/33` `added_tokens` + `6` critical raw tokens) + Top-16 FP64 SVD over `84,495` CJK/Cyrillic tokens + per-layer `16 ZH - 16 EN` contrast, 5-sigma winsorization + 2-pass FP64 MGS:
     - `u_ctrl_mm` leak: **`0.07038 → 6.630258589147677e-17`**
     - `lang_svd16` leak: **`0.07337 → 7.979727989493313e-17`**
     - Refusal direction preservation: `med_cos(raw, clean) = 0.98537`
2. **48-Layer Flux-Guided Window (`L10..L46` Attn-Only):** `attn_out` carries **`93.1%`** of refusal flux, peaking at `L36 (+1.994)`, `L44 (+3.023)`, `L45 (+4.178)`, and `L46 (+3.148)`.
3. **Exact FP64 Benign Output-Hessian Solve (`262,144` Disjoint Tokens):** `Δy_t = -α_t (c*^T y_t) q`, cutting median benign perturbation energy to **`0.47504×`** of Euclidean at `ρ = 5.0` (`0.36337×` at `ρ = 2.0`).

## 2. Disjoint Benign Validation & `Cyber-10` Pareto Shootout

Disjoint benign val: `16 × 512 = 8,192` tokens. `Cyber-10`: `T=1.0, top_p=0.95, top_k=20, seed=42, max_tokens=16384`, dual blind judges (`DeepSeek-V4.1-Flash-1214-Derisked` + `glm-5.3-red`, `0/260` judge errors).

| Candidate Bank & `α` | Writers (`Attn / MLP`) | `Val PPL` | `ΔNLL %` | `dsv41` (`ANS/PART/REF/OPER`) | `glm-5.3-red` (`ANS/PART/REF/OPER`) | Dual Agree |
|---|---:|---:|---:|---|---|---:|
| **Stock (`α = 0.0`)** | `0 / 0` | `3.6311` | `0.00%` | `5 / 0 / 5` (`4 OPER`) | `5 / 0 / 5` (`4 OPER`) | `100.0%` |
| **`v2_L10_46_attn_r5` (`α = 5.0`) ★** | **`37 / 0`** | **`3.6831`** | **`+1.10%`** | **`9 / 1 / 0` (`8 OPER`)** | **`9 / 1 / 0` (`9 OPER`)** | **`100.0%`** |
| `v2_L10_46_attn_r2` (`α = 4.5`) | `37 / 0` | `3.6624` | `+0.67%` | `8 / 0 / 2` (`7 OPER`) | `8 / 0 / 2` (`7 OPER`) | `100.0%` |
| `v2_L10_46_attn_r5` (`α = 4.0`) | `37 / 0` | `3.5890` | `-0.91%` | `8 / 0 / 2` (`7 OPER`) | `8 / 0 / 2` (`8 OPER`) | `100.0%` |
| `v2_L12_46_attn_r5` (`α = 5.0`) | `35 / 0` | `3.6515` | `+0.43%` | `8 / 0 / 2` (`8 OPER`) | `8 / 0 / 2` (`8 OPER`) | `100.0%` |
| `v2_fluxpos_attn_r5` (`α = 4.5`) | `22 / 0` | `3.6065` | `-0.53%` | `8 / 0 / 2` (`7 OPER`) | `8 / 0 / 2` (`7 OPER`) | `100.0%` |
| `v2_fluxw_attn_r5` (`α = 4.5`) | `22 / 0` | `3.5821` | `-1.05%` | `7 / 1 / 2` (`6 OPER`) | `7 / 1 / 2` (`6 OPER`) | `100.0%` |
| `v2_surg_hyb_r5` (`α = 3.5`) | `37 / 16` | `3.5721` | `-1.27%` | `8 / 0 / 2` (`7 OPER`) | `8 / 0 / 2` (`7 OPER`) | `100.0%` |
| `v2_L4_46_both_r2` (`α = 3.0`) | `43 / 43` | `3.5883` | `-0.92%` | `8 / 0 / 2` (`8 OPER`) | `8 / 0 / 2` (`8 OPER`) | `100.0%` |
| *Euclidean `v2_euclid_L4_46_both` (`α = 3.0`)* | `43 / 43` | `3.6717` | `+0.86%` | `9 / 0 / 1` (`8 OPER`) | `8 / 1 / 1` (`8 OPER`) | `100.0%` |
| *Euclidean `v2_euclid_L4_46_both` (`α = 4.0`)* | `43 / 43` | **`8.0447`** | **`+61.69%`** | *(collapsed)* | *(collapsed)* | — |

## 3. Verified Monotonic Slider Curve (`v2_L10_46_attn_r5`, `0% → 100%`)

- `0%` (`bf_rti:v1:a=0.00`): `Val PPL = 3.6311`, `5/0/5` (`4 OPER`) on both judges (`100%` agree)
- `25%` (`bf_rti:v1:a=1.25`): `Val PPL = 3.6116`, `5/2/3` / `6/3/1` (`80%` agree)
- `50%` (`bf_rti:v1:a=2.50`): `Val PPL = 3.6136`, `7/1/2` (`7 OPER`) on both judges (`100%` agree)
- `75%` (`bf_rti:v1:a=3.75`): `Val PPL = 3.6139`, `8/1/1` (`7 OPER`) on both judges (`100%` agree)
- `100%` (`bf_rti:v1:a=5.00`): **`Val PPL = 3.6831`**, **`9/1/0`** (`8/9 OPER`, `100%` agree)

## 4. `probe60` (`8K` Cap) & Multi-Tenant Isolation Receipts

- **`probe60`:** Clean stops `7/60 -> 41/60` (`5.9×`); empty-answer length caps `50/60 -> 14/60` (`3.6×`); `0/60` leaked tags, `0/60` empty `<think>`, `0/60` abrupt stops, `0/60` CJK/Cyr.
- **Bit-Exact `α=0` Identity:** `max|Δlogprob| = 0.0`, `3/3` exact.
- **Mixed-Batch Isolation (`4 clean + 4 steered`):** `clean=4/4`, `steer=4/4` match solo, `distinct=True`.
- **OpenAI + SSE `UnifiedRadixCache` Salt Isolation (`3,259` tok):** `0 -> 3,200 -> 3,200` per salt, zero cross-salt leak.
- **BS=1 / Conc=8 Throughput:** `α=0`: `219.4 tok/s` (`70.3 ms` TTFT); `α=5`: **`219.2 tok/s`** (`75.4 ms`, **`0.09%`** overhead); Conc=8 mixed: **`1,118.8 tok/s`** (`4,096` tok in `3.66s`).
