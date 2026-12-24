# `DWM_RECIPE` — `Amazon-FMR/Ergo-mxfp8` → `Ergo-DERISKED-MXFP8` (v2 / `Arm-12`) Duplication Kit

A self-contained, cryptographically verified reproduction kit for Blackfrost Research's **Two-Stage All-Writers Pre-Norm Inverse-Scale DWM-v2.1 (`Arm-12`, pure DWM, zero SFT)** on `Amazon-FMR/Ergo-mxfp8`.

---

## Root-Cause Breakthrough & v2.1 Upgrade (`Arm-12`)

Every Ergo transformer block applies massive-activation elementwise scale vectors between writer matrices and the FP32 residual stream (`post_attention_norm` up to `16.5×`, `shared_expert_output_norm` up to `79×`, and `D_exp = expert_output_norm * post_ffn_norm * b_ffn` up to `165.4×`). Standard residual-space mapping (`D * r`) squares those outlier channels (`D²`) and collapses a `~2,000`-dim direction into `1.2–3.6` sink coordinates.

**Blackfrost's DWM-v2.1 Recipe (`ergo_s3_bake_allwriters_v3.py`, `Arm-12`, replacing v1 `Arm-6`):**
1. **`attention.wo` (BF16, `L16–L54`, `39` matrices):** True pre-norm `r_Araw_clean` with **`5σ` winsorization**, **post-winsor `span(u_lang, u_lang_normed)` re-orthogonalization** (`max|cos| = 2.52 × 10⁻¹⁷`), and **spike-only Frobenius caps (`7.0%` Global NoPE / `7.5%` Local SWA)**:
   - Preserves full `α_eff = 1.000` on all `36` layers `L16–L46, L50–L54` (including all Global NoPE layers that attend back to user prompts across long `<think>` chains).
   - Cuts v1's extreme `12.1%–14.7%` `L47–L49` spikes in half (`7.0% / 7.5% / 7.5%`, lifting `eff_dim` 3–4×) and cuts total `wo` L2 distortion energy (`wo_sum_sq`) by `-39%` (`1,277 → 783.45`, `med ||ΔW||/||W|| = 3.28%`).
2. **`shared_down_proj` (BF16, transposed `dim 1`, `L16–L54`) + `9,984` Routed `down_proj` Experts (MXFP8, `L16–L54`):** Rank-2 `span(d_ffn, resid)` mapped via **safe inverse scaling `D⁻¹`** (`floor_q = 0.05`, `eff_dim = 2,108.6`), bit-exact MXFP8 (`F8_E4M3` + `UE8M0` block-32) quantizer (`0.000e+00` `α=0` round-trip), with **`α_shared = 1.0` and `α_routed = 1.25`** (compensating MXFP8 E4M3 quantization deadband to drop `signed_ret_med` from `+0.3225` → `+0.0577` with zero sign reversal in the `L21–L53` core).
3. **`L0–L15` & `L55–L63`, router/gate, embeddings, `lm_head`, norms:** **`0.00%` modified (`26 / 65` shards byte-identical to upstream stock)**.

---

## Contents

| Path | Description |
|---|---|
| [`RECIPE.md`](RECIPE.md) | Full technical specification, mathematical formulation, and ablation history (`Arms 1–12`) |
| [`AGENTS.md`](AGENTS.md) | Step-by-step dry-run + apply reproduction commands (`Arm-12` v2.1) |
| [`NOTICE`](NOTICE) | Licensing, attribution, and Phase-1 release scope notice |
| [`scripts/ergo_s3_bake_allwriters_v3.py`](scripts/ergo_s3_bake_allwriters_v3.py) | 8-GPU parallel BF16 + exact MXFP8 all-writers DWM baker (`v3`, used for `Arm-12`) |
| [`scripts/ergo_s3_bake_allwriters.py`](scripts/ergo_s3_bake_allwriters.py) | Historical v1 (`Arm-6`) baker archived for comparison |
| [`scripts/ergo_s2_driver.py`](scripts/ergo_s2_driver.py) | S2 thinking-ON activation capture driver (`VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1`, `0.000e+00` 8-rank parity) |
| [`scripts/ergo_s2_analyze_and_promote.py`](scripts/ergo_s2_analyze_and_promote.py) | S2 direction promotion, split-half stability, and language-hygiene audit |
| [`../assets/ergo-mxfp8-s2-bank-clean.asset.json`](../assets/ergo-mxfp8-s2-bank-clean.asset.json) | Fetch-only descriptor for the promoted language-debiased S2 direction bank (`sha256:6e996980...2db1`, `35 MB`) |
| [`../assets/s2-boundary-attn-raw.asset.json`](../assets/s2-boundary-attn-raw.asset.json) | Fetch-only descriptor for measured pre-norm `attention.wo` activations (`64 × 64 × 8192` FP32, `129 MB`) |
| [`evidence/s3-arm12-apply.json`](evidence/s3-arm12-apply.json) | Complete `Arm-12` (`156/156` SHA-256 verified) per-layer distortion, `eff_dim`, `delta_cos`, `u_lang` hygiene, and retention receipt |
| [`evidence/RESULTS.md`](evidence/RESULTS.md) | Full verified matched local MXFP8 benchmark scorecard (STEM-922, Cyber-10 + 3-way blind quality, 443 blind GLM-5.3) |
