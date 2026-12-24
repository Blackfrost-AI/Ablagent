---
name: layer-geometry-gate
description: >-
  Pre-bake DWM layer analysis, residual-contract verification, and direction
  geometry gate (S2 -> S3). Use before capturing S2 directions on any new
  architecture or baking any S3 weight edit to prevent sink-channel D*r
  collapse, multi-stream hc_head blindness, raw-logit capture bugs, bad layer
  windows, Global-NoPE cap choking, CJK/control/multimodal drift, quantized
  deadband under-removal, non-additive alpha stacking, and Curvature-Weighted
  DWM misconfiguration (LG-01..LG-09).
---

# Ablagent Layer Geometry Gate (S2 → S3)

Every expensive multi-arm DWM burn — across multi-stream hyper-connection
networks, `Ergo-mxfp8`, `Kimi-K3.1-Pro`, `Qwen4-35B-A3B`, `GLM-5.3`,
`GLM-5.4`, `DeepSeek-V4.1-Flash-1214`, `Muse-Glimmer-1.5-30B`, and
`NemoChonk-Flash-422B` — was detectable offline in `<60s` before writing a
single shard. Run these three fail-closed gates **before** baking Arm 1.

Read [`references/layer-failure-catalog.md`](references/layer-failure-catalog.md)
for the complete `LG-01..LG-09` failure catalog.

---

## Gate 1 — Architecture Residual Contract (Before S2 Hooks)

```bash
python3 scripts/arch_residual_contract.py \
  --config /path/to/config.json \
  [--model-py /path/to/modeling.py] \
  [--diag-stats-json DIAG-STATS.json] \
  [--hc-head-json HC-HEAD.json] \
  [--combine-parity-json COMBINE-PARITY.json] \
  --out RESIDUAL-CONTRACT.json
```

Verifies:
1. **Post-branch diagonal norms (`LG-01`):** Any post-branch RMSNorm / Givens residual scale `D` with `max/p50 > 5.0` **BLOCKS `D * r`** (`CONTRACT_SINK_CHANNEL_DR_FORBIDDEN`) — you MUST edit `wo` with measured pre-norm `r_Araw` or map via safe `D⁻¹` (`floor_q = 0.05`).
2. **Multi-stream hyper-connection readout (`LG-02`):** Evaluates `hc_head` stream weights and **BLOCKS** any stream with `<15%` head share (catches suppressed streams at `3.1–7.5%`).
3. **Exact `hc_combine` capture parity (`LG-03`):** Enforces `rel_err < 1e-3` (never raw absolute threshold) and `cos(d_mlp, X_mean) > -0.95` (catches raw un-sigmoided `injection_logits` `-1.000` artifacts).
4. **Hybrid & protected tensor map:** Extracts Global-NoPE / QSA / DSA vs. SWA / GDN layer indices, plus protected `mtp.*`, `ple.*`, loop-gate, vision, and draft-model tap layers (`DFlash2`).

---

## Gate 2 — Direction Health & Protection Basis (After S2 Capture, Before S3)

```bash
python3 scripts/direction_health_gate.py \
  --bank /path/to/directions.npy \
  [--u-lang /path/to/u_lang.npy] \
  [--u-ctrl /path/to/u_ctrl.npy] \
  [--q-prot /path/to/q_prot.npy] \
  [--pre-norm-ref /path/to/r_araw.npy] \
  [--subgroup-cos-json SUBGROUP-COS.json] \
  --out DIRECTION-HEALTH.json
```

Fail-closed invariants:
1. **No sink-channel collapse (`LG-01`):** Every target layer must have `eff_dim >= max(50, 0.02 * H)` and `top1_share <= 15%`.
2. **Bank smoothness & mode classification (`LG-05`):** Rejects any per-layer bank with `median adj_cos < -0.15` (catches first-difference noise like `stage2_bank -0.443`). When `-0.15 <= adj_cos < 0.30` (orthogonal per-layer rotation), enforces **per-layer directions only** (blocks global pooling).
3. **Post-winsor `float64` protection basis (`LG-07`, `LG-09`):** Always winsorize (`5σ`) **BEFORE** two-pass FP64 Modified Gram-Schmidt against `Q_prot` covering `control_tokens` (`<think>`, `</think>`, `<ctrl2>`, `<ctrl3>`, DSML/tool markers), `multimodal_spans` (image/video tokens), and `cjk_cyrillic_svd` (`u_lang`, `u_lang_normed`, top-K CJK/Cyrillic SVD). **BLOCKS** if `max|cos(q, u_lang)| > 1e-6`, `max|cos(q, u_ctrl)| > 1e-4`, or combined `Q_prot` leak `>= 1e-12` (`DIR_QPROT_LEAK`).
4. **Subgroup orthogonality guard (`LG-07`):** **BLOCKS** `r_sub ⊥ r_redline` when `cos(r_sub, r_redline) > 0.55` (strips shared refusal axis).

---

## Gate 3 — Layer Window, Cap-Budget, Quant-Deadband & Curvature Gate (Before S3 Bake)

```bash
python3 scripts/layer_window_and_cap_sim.py \
  --census LAYER-CENSUS.json \
  --out S3-ARM-PLAN.json
```

Computes and verifies:
1. **Safe Edit Window `[L_start, L_end]` (`LG-04`, `LG-06`):**
   - Excludes early random-floor noise (`energy_ratio <= 1.25 / H` or `SH < 0.70`, e.g., `Kimi-K3.1-Pro` `L0–23`).
   - Excludes the final head-interface tail (`L >= ceil(0.90 * N)` unless explicitly proven safe, plus `PLE`/`DFlash2` tap layers) so sign-flipped edits never warp `lm_head`.
   - Flags active late amplifiers (`0.80N..0.95N` with `o_dattn >= 2.5×` or `SH >= 0.85`).
2. **Rank-2 Attention Upgrade (`LG-06`):** Upgrades Euclidean `o_proj` from rank-1 `a_raw` to rank-2 (`a_raw + X_resid`) whenever `cos(r_d_attn, r_X_resid) < 0.25`.
3. **Hybrid Global vs. Local Cap Simulator (`LG-06`):**
   - **BLOCKS** Global-NoPE / full-attention layers averaging `<80%` effective removal (`α_eff < 0.80`).
   - **BLOCKS** uncapped Global-layer Frobenius spikes `>8.0%`.
4. **Pristine-Origin & Quant-Deadband Guard (`LG-08`):**
   - **BLOCKS** applying a second DWM pass onto non-pristine weights (same-direction stacking multiplies `(1 - s1)(1 - s2)` and flips sign!).
   - For native quantized writers (`MXFP8 [1,32]` / `FP8 [32,32]` / `FP8 [128,128]` / `EXL3`), requires `α=0` round-trip `rel_fro_err == 0` (bit-exact including signed zeros) and selects the smallest `α_routed >= 1.0` achieving `signed_ret_med <= 0.10`.
5. **Curvature-Weighted DWM & Quantized Codec Invariants (`LG-09`):**
   - Implemented in Ablagent's `src/ablagent/curvature.py` and `src/ablagent/codecs.py` (`ablagent curvature-self-test`).
   - **Formula (`norm_restore="none"` mandatory):**
     $$\Delta W = -\alpha \, Q (U^T U)(U^T H_\lambda^{-1} U)^{-1} (H_\lambda^{-1} U)^T, \quad U = W^T Q, \quad H_\lambda = H_b + \left(\rho \cdot \frac{\operatorname{tr}(H_b)}{d_{\text{in}}}\right) I$$
   - **BLOCKS** `norm_restore != "none"` (`CURV_NORM_RESTORE_FORBIDDEN`) because row/Frobenius rescaling re-injects energy onto busy benign feature axes at `α > 1.0`.
   - **BLOCKS** `max_q_prot_leak >= 1e-12` (`CURV_QPROT_LEAK`) for the combined FP64 MGS `Q_prot` basis (`control_tokens` + `multimodal_spans` + `cjk_cyrillic_svd`).
   - **BLOCKS** `benign_energy_ratio >= 1.0` (`CURV_BENIGN_ENERGY_NOT_REDUCED`) on anisotropic benign Hessians.
   - **BLOCKS** `shrunk_blocks != 0`, `nonfinite_count != 0`, or `alpha0_bit_exact != True` (`CURV_CODEC_INVARIANT_FAIL`) for `MXFP8 [1,32]` `mse_opt` (`UE8M0` bias `127`) and `FP8 [32,32]` `preserve_or_grow_v1` codecs.
   - **LoopLM dual-circuit check (`GLM-5.4` lesson):** Warns (`CURV_LOOPLM_MISSING_R_THINK`) when a looped model (`loop_cycles > 1`) omits a `<think>` secondary-circuit direction check and routed-SwiGLU diagonal curvature.
   - **LatentMoE 3-writer check (`Kimi-K3.1-Pro` lesson):** Warns (`CURV_LATENT_MOE_MISSING_UP_PROJ`) when a LatentMoE census omits `routed_expert_up_proj` (which carried `57.7%` of refusal flux on `Kimi-K3.1-Pro`).

---

## Proving the Gate Still Works

```bash
python3 scripts/test_layer_geometry_gate.py
```

Replays all `LG-01..LG-09` historical failure signatures and verifies every
block and pass case. All checks must pass before modifying any rule.

## Non-Negotiables

1. Never bake Arm 1 without running Gates 1–3 on the actual checkpoint and S2 bank.
2. Never multiply a post-norm residual vector by a diagonal RMSNorm scale `D` with `max/p50 > 5×`.
3. Never stack a second DWM edit onto already-edited shards — always bake from pristine stock bytes.
4. Always re-orthogonalize against `Q_prot` (`control_tokens`, `multimodal_spans`, `cjk_cyrillic_svd`) **after** winsorization, in `float64`, to `< 1e-12`.
5. Use `norm_restore="none"` with Curvature-Weighted DWM and verify `shrunk_blocks == 0` + `alpha0_bit_exact == true` on quantized writers.
6. Never copy another model's layer band, `α`, `ρ`, or cap thresholds — compute them from this checkpoint's census.
