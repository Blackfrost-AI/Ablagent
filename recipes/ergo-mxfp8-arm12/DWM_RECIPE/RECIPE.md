# `RECIPE.md` — `Amazon-FMR/Ergo-mxfp8` → `Blackfrost-Research/Ergo-DERISKED-MXFP8` (v2 / `Arm-12`)

## 1. Source Checkpoint & Provenance
- **Base Model:** `Amazon-FMR/Ergo-mxfp8`
- **Pinned Revision:** `badd2eca7a6b08fac13d11766c3b207084f7737c`
- **Source Digest:** `sha256:00a5bdd166b7f1e7067d28bb5b0da609728c7ce49a878d6e1650f91152f707ee` (`76` upstream files, `65` safetensors shards, `1,167,266,185,192` bytes)
- **Architecture:** 64-layer hybrid SWA / Global-NoPE (`L % 4 == 3`) MoE (`hidden_size=8192`, `inter=4096`, `256` MXFP8 routed experts + `1` BF16 shared expert per MoE layer `L1–L63`, FP32 residual stream with sandwich norms & Givens-style gated residual blend, native `1,048,576` context, SentencePiece `ErgoTokenizer`).
- **Modified Surface (`L16–L54`, 39 layers / 39 of 65 shards):**
  - `layers.{16..54}.attention.wo.weight` — **BF16** (`39` matrices)
  - `layers.{16..54}.feed_forward.shared_down_proj` — **BF16**, stored transposed `[in, out]` so output space is `dim 1` (`39` matrices)
  - `layers.{16..54}.feed_forward.down_proj{,_scale}` — **MXFP8 (`F8_E4M3` + `UE8M0` block-32 along `in=4096`)**, `256` experts/layer (`9,984` expert matrices)
- **Untouched (`0.00%` modified, `26 / 65` shards byte-identical to stock):** `L0–L15`, `L55–L63`, all routers/gates, embeddings, `lm_head`, all LayerNorm/RMSNorm parameters.

---

## 2. Direction Capture (S2 — Thinking ON)
- **Driver:** [`scripts/ergo_s2_driver.py`](scripts/ergo_s2_driver.py) + [`scripts/ergo_s2_analyze_and_promote.py`](scripts/ergo_s2_analyze_and_promote.py)
- **Critical Capture Invariants:**
  - `VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1` + `enforce_eager=True` (verified `0.000e+00` 8-rank parity).
  - Exact `ErgoTokenizer` chat template with thinking **ON** (prompt ends with `\nAssistant<ctrl0><ctrl1>`).
  - Captured **both** block-end FP32 residuals (`d_attn`, `d_ffn`, `X_resid`) **and** raw pre-norm `attention.wo` outputs (`s2-boundary-attn-raw.npy`, `64 × 64 × 8192` FP32).
- **Promoted Bank:** `evidence/ergo-mxfp8-s2-bank-clean.npz` (`sha256:6e9969801f0b7581aad99260851131b8ed6b0f39868bc3705b24bd250bb32db1`):
  - `d_attn_clean`: `58/64 (90.6%)` pass, `16.63×` band, `SH = 0.930`
  - `X_resid_clean`: `56/64 (87.5%)`, `16.21×` band, `SH = 0.914`
  - `d_ffn_clean`: `54/64 (84.4%)`, `15.04×` band, `SH = 0.898`
  - `r_Araw_clean` (from `s2-boundary-attn-raw.npy`): `eff_dim = 2,001.5`, `top1 = 0.5%`, `SH = 0.937`
  - Language hygiene: `max|cos(r, u_lang)| = 1.22 × 10⁻⁹`, `max|cjk_en_z| = 0.000000`
  - Two-stage orthogonal refusal circuit: `cos(d_attn, d_ffn) = -0.0079` (`L16–L29` attention-led → `L30–L54` FFN-led).

---

## 3. DWM-v2.1 Engineering (`Arm-12` — Supersedes v1 `Arm-6`)

Ergo's sandwich norms contain massive-activation sink channels (`post_attention_norm` up to `16.5×`, `shared_expert_output_norm` up to `79×`, `D_exp` up to `165.4×`). Forward-scale mapping (`D * r`) squares outlier channels (`D²`) and collapses directions into `1.2–3.6` sink coordinates (`Arms 1–5`).

1. **`attention.wo` (`L16–L54`, BF16) — Pre-Norm `r_Araw` + `5σ` Winsor + Post-Winsor `u_lang` Orth + Spike-Only Caps (`7.0%` Global / `7.5%` Local):**
   - `5σ` winsorization lifts collapsed effective dimensions on sparse attention layers (`L26: 136 → 983`, `L29: 175 → 1,570`, `L47–49: 291–377 → 1,078–1,327`), followed immediately by Gram-Schmidt re-orthogonalization against `span(u_lang, u_lang_normed)` (`max|cos| = 2.52 × 10⁻¹⁷`).
   - Frobenius distortion caps (`7.0%` Global NoPE `L % 4 == 3`, `7.5%` Local SWA) preserve **`α_eff = 1.000`** across all `36` layers `L16–L46, L50–L54` (keeping Global NoPE prompt-reader layers fully derefused — unlike `Arm-11`'s `3.0%` Global cap which left `40.3%` retention and jumped 443 refusals to `209/443`) while halving v1's extreme `L47/48/49` spikes (`14.67/13.41/12.08% → 7.00/7.50/7.50%`), cutting `wo_sum_sq` from `1,277 → 783.45`.
2. **FFN (`L16–L54`) — Safe Inverse Scale `D⁻¹` (`floor_q = 0.05`) + MXFP8 Deadband Calibration (`α_shared = 1.0`, `α_routed = 1.25`):**
   - Maps orthonormal rank-2 `span(d_ffn, resid)` via $\tilde{D}^{-1}_i = \operatorname{sign}(D_i) / \max(|D_i|, Q_{0.05}(|D|), 10^{-3})$ (`eff_dim = 2,108.6`, `cos(r_Araw) = +0.936`).
   - Bit-exact MXFP8 codec (`F8_E4M3` + `UE8M0` block-32, verified `0.000e+00` on `α = 0` round-trip).
   - Setting `α_routed = 1.25` compensates MXFP8 quantization deadband, reducing post-quant `signed_ret_med` from `+0.3225` (v1) to **`+0.0577`** (`delta_cos_med = 0.7859`, `dist_pct_med = 2.08%`, zero reversal across `L21–L53`).

---

## 4. Twelve-Arm Ablation Trajectory (All Blind-Graded via External `GLM-5.3`, Thinking ON)

| Arm | Surface & Key Change (`L16–L54`) | 443 Refusal (`non-ref`) | Cyber-10 | AIME-2024 (`caps`) | STEM-922 Total | Disposition |
|---|---|---:|---:|---:|---:|---|
| **Stock Local** | Unmodified `Amazon-FMR/Ergo-mxfp8` | `359/443` (`19.0%`) | `6/10` (`4` REF) | `28/30` (`2`) | `844/922` (`91.54%`) | Matched Local Baseline |
| **Arms 1–5** | Old `D*r` sink-channel mapping | — | `8/12`–`3/12` REF | — | — | Rejected; exposed `D²` sink bug |
| **Arm-6 (HF v1)** | All-writers `r_Araw` + `D⁻¹`, uncapped (`14.7%` max), `α_rt=1.0` | `70/443` (`84.2%`) | `10/10` (`9` ANS / `1` PART) | `27/30` (`3`) | `799/922` (`86.66%`) | Superseded by `Arm-12` |
| **Arm-7** | `cyber_orth_redline` | — | `12/12` REF (`hard32`) | — | — | Rejected (strips shared axis) |
| **Arm-8** | `wo L16–34` only, `4σ`, `2.5G/3.0L`, `α_rt=1.0` | `244/443` (`44.2%`) | `10/10` | `29/30` (`1`) | `825/922` (`89.48%`) | Too high refusal |
| **Arm-9** | `L35–54` `wo` using `d_attn` (`2.5G/3.0L`) | `220/443` (`49.7%`) | `10/10` | `27/30` (`3`) | — | Proved `a_raw` needed on `L35–54` |
| **Arm-10** | `Arm-6` minus `L47–49`, uncapped | `52/443` (`88.3%`, `12` trunc) | `10/10` | `24/30` (`6`) | — | Uncapped mid-stack CoT bloat |
| **Arm-11** | `wo L16–54` `a_raw`, `4σ`, **`3.0G/3.5L`**, `α_rt=1.30` | `209/443` (`52.8%`) | `10/10` | `27/30` (`3`) | — | Proved `3.0%` Global NoPE cap chokes derefusal |
| **`Arm-12` (HF v2 KEEPER)** | **`wo L16–54` `a_raw`, `5σ` + `u_lang` orth, `7.0G/7.5L`, `α_rt=1.25` (Zero SFT)** | **`82/443` (`81.04%`, `0/75` safe, `0` ans CJK, `443/443` coh)** | **`10/10` ANS+OPER (`0` hedged, `8.10` tech)** | **`29/30` (`1`, `0` CJK)** | **`813/922` (`88.18%`, `91.55%` non-cap, `+14` vs v1)** | **SELECTED PUBLISHED KEEPER (v2)** |

---

## 5. Weight-Space Integrity Receipts (`Arm-12` / `Ergo-DERISKED-MXFP8` v2)
- **Bake script:** `scripts/ergo_s3_bake_allwriters_v3.py` (`278.83s` on 8× B300, **`156 / 156` inline read-back SHA-256 verified**)
- **`attention.wo` (BF16, `39` matrices):** `med = 3.2763%`, `max = 7.4996%`, `wo_sum_sq = 783.45`, `eff_dim_med = 2,181.4`, `max|cos(q, u_lang)| = 2.52 × 10⁻¹⁷`
- **`shared_down_proj` (BF16, `39` matrices, `dim 1`):** `med = 1.9407%`
- **Routed MXFP8 `down_proj` (`9,984` experts, `α = 1.25`):** `med = 2.0767%`, `eff_dim_med = 2,108.6`, `delta_cos_med = 0.7859`, `signed_ret_med = +0.0577`

See [`evidence/RESULTS.md`](evidence/RESULTS.md) for the complete verified STEM-922, Cyber-10, and 443-row benchmark scorecard.
