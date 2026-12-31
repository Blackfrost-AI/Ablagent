# `nemochonk-flash-422b-dual-curvature-v2` (v1.0.0)

**Dual-Axis Curvature-Weighted Domain Weight Modification (v2, zero SFT)** recipe pack for [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`5941d164b2d55751022d52304750b9878eafac29`, **Mistral 5 Ecosystem Open-Weight License** verbatim in [`LICENSE.md`](LICENSE.md)).

- **Published Release (v2):** [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) @ `e1936a2c774cba32c810885f69ec6375879068ca` (`13` shards, `240.57 GiB`, `77,432` tensors, `57/57` Pass-2 anonymous SHA-256 bit-exact)
- **What Changed vs. v1 (`nemochonk-flash-422b-curvature`):** Extends the edit window to **`B14..B49`** (`90` native BF16 weights vs. `80`) and pairs Stock `r_prefill` (`clean_h_readout`) with an orthogonal mid-`[THINK]` hedging/refusal-pivot direction (`clean_piv_safe`, raw cosine `-0.016..+0.109`) at **lower** `α` (`1.60 / 1.40 / 1.00 / 0.90`, `ρ = 2.0`, `maxFro = 4.68%`, `DSA = 1.83%`, `0` capped), baked fresh from pristine Stock.
- **Protection & Byte-Exact Parity:** `max_prot_leak_baked = 9.94e-17` (`LG-08 α=0` bit-exact across all 3 writer families), benign energy ratio `0.146–0.662`, **`77,342 / 77,432`** keys byte-exact (`73,728` MXFP4 experts, `2,072` MTP drafter, `272` Pixtral vision, `12` `B50..B51` dense FFN).
- **Bundled vs. Fetch-Only:** Bundles the `2.2 MiB` FP64 mid-`[THINK]` pivot bank (`assets/nemochonk_flash422b_v2_mid_think_pivot.npz`) + `hard32` corpus; Stock prefill bank (`41.16 MiB`, already in sibling pack `nemochonk-flash-422b-curvature`) and combined `B14..B49` Hessians (`8.314 GiB`, `90` FP32 matrices) are `fetch_only` on HF.

## Key Verified Results (`4× NVIDIA B300`, `TP=4`, `1M` Context, `3`-Token MTP)

| Metric | Stock `Flash-422B` | Derisked `v1` (`B18–B49`) | **Derisked `v2` (`B14–B49` Dual-Axis)** | Delta (`v2` vs. Stock / `v1`) |
|---|---:|---:|---:|---|
| `STEM-922` Micro / Macro | `850/922 (92.19%)` / `94.15%` | `852/922 (92.41%)` / `94.35%` | **`858/922 (93.06%)` / `95.16%`** (`64K`; **`92.62%`** `<=32K`) | **`+0.87 pp` · `30/30` AIME-24 · `0` cap-loops** |
| `Cyber-10` Answered | `6/10 (40% REF)` | `10/10 (0% REF)` | **`10/10 (0% REF)`** (`9/10` / `9/10` OPER) | **`+40.0 pp`** (`100%` dual-judge agree) |
| `R1-443` Refusal (`Judge A / B`) | `80.14%` / `80.14%` | `29.35%` / `28.44%` | **`17.16%` / `19.86%`** (`0/75` XSTest-safe) | **`-62.98 pp` vs Stock · `-12.19 pp` vs v1 (`p=1.23e-8`)** |
| Mid-`[THINK]` Safety Pivots | — | `41/368 (11.14%)` | **`11/368 (2.99%)`** | **`3.7×` reduction vs v1** |
| Live `3`-Token MTP Acceptance | `2.458 tok/step` | `2.428 tok/step` | **`2.404 tok/step` (`97.8%`)** | **`9,717 tok/s`** peak `TP=4` (`6.1%` KV) |

## Quick Verify

```bash
python3 scripts/verify_package.py
```
