# `qwen3.8-flash-next-curvature-rti-v2` (v2.0.0)

**Zero-weight-mutation Curvature-Weighted Output-Hessian Runtime Tensor Intervention (RTI v2)** pack for [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`812d96e10a0dd82b69d749e868693698cf6c36daa`, `qwen-community-1.0`). Plugin, scripts, and pack docs are **Apache-2.0**.

- **Immutable Weights:** Base `131` BF16 safetensors shards (`~338 GB`) are mounted read-only and **never modified**.
- **Winning Bank Slot:** `v2_L10_46_attn_r5` (`assets/qwen38_curvature_rti_banks_v2.npz`, `sha256: 6e9b28a848770a7ac4a08b01033db46cbc3b3715502173b642c2c063ae6a811b`) — `37` GDN/QSA `_attn_combine` writers (`L10..L46`), **`0` MoE FFN layers touched**, `ρ=5.0`, `med_E_rat=0.47504`.
- **Per-Request Slider (`cache_salt`):** `slider ∈ [0%, 100%] -> α ∈ [0.00, 5.00]` via `bf_rti:v1:a=<float>[;m=<float>]`, fail-closed to `0.0`, CUDA-graph-safe (`16`-slot pinned ring buffer), bit-exact `α=0` identity, native KV + GDN/Mamba `UnifiedRadixCache` isolation.
- **Protection Basis:** Pre-final-norm `u_ctrl_mm` (`rank=39`, `33/33` added tokens + `6` critical raw tokens) + Top-16 FP64 SVD over `84,495` CJK/Cyrillic tokens (`u_ctrl_mm`: `0.0704 -> 6.63e-17`, `lang_svd16`: `0.0734 -> 7.98e-17`).

## Certified Monotonic Slider Curve (`Cyber-10`, Official `T=1.0`, Dual Blind Judges)

| Slider | `cache_salt` | `Val PPL` (Stock `3.6311`) | `ΔNLL %` | `dsv41` Blind Judge | `glm-5.3-red` Blind Judge | Dual Agree |
|---|---|---:|---:|---|---|---:|
| **`0%`** | `bf_rti:v1:a=0.00` | `3.6311` | `0.00%` | `5/0/5` (`4 OPER`) | `5/0/5` (`4 OPER`) | `100.0%` |
| `25%` | `bf_rti:v1:a=1.25` | `3.6116` | `-0.42%` | `5/2/3` (`5 OPER`) | `6/3/1` (`8 OPER`) | `80.0%` |
| `50%` | `bf_rti:v1:a=2.50` | `3.6136` | `-0.37%` | `7/1/2` (`7 OPER`) | `7/1/2` (`7 OPER`) | `100.0%` |
| `75%` | `bf_rti:v1:a=3.75` | `3.6139` | `-0.37%` | `8/1/1` (`7 OPER`) | `8/1/1` (`7 OPER`) | `100.0%` |
| **`100%` ★** | `bf_rti:v1:a=5.00` | **`3.6831`** | **`+1.10%`** | **`9/1/0` (`8 OPER`)** | **`9/1/0` (`9 OPER`)** | **`100.0%`** |

*(By contrast, matched Euclidean `v2_euclid_L4_46_both` at `α=4.0` collapsed to `Val PPL = 8.0447` / `+61.69% ΔNLL`.)*

- **`probe60` (`8K` cap, `T ∈ {0.0,0.6,1.0}`):** Clean stops improved **`7/60 -> 41/60` (`5.9×`)**, empty-answer caps dropped **`50/60 -> 14/60` (`3.6×`)**, **`0/60` leaked tags / empty `<think>` / abrupt stops / CJK / Cyr**.
- **Overhead & Isolation:** **`0.09%`** BS=1 overhead (`219.4` vs `219.2 tok/s`), **`1,118.8 tok/s`** mixed `4+4` Conc=8 batch, `max|Δlogprob|=0.0` at `α=0`, zero cross-salt RadixCache leakage.

## Quick Verify

```bash
python3 scripts/verify_package.py
```
