# Cross-Recipe Diagnostic Cookbook (`v0.2.0` — `LG-01..LG-09` & `LT-01..LT-05`)

**Uniqueness vs. transferable engineering:** Never copy another model's `alpha`,
`rho`, layer band, or direction tensors. Always reuse verified failure checks,
math invariants, and mechanical fixes — enforced automatically by
[`skills/layer-geometry-gate/`](../skills/layer-geometry-gate/SKILL.md) and
[`skills/loop-and-temp-calibration/`](../skills/loop-and-temp-calibration/SKILL.md).

---

## December 2026 New Failure Modes & Verified Fixes

| Observed Symptom | Mechanical Root Cause | Diagnostic Check | Proven Fix (Recipe Reference) |
|---|---|---|---|
| **Thinking-token glitches, abrupt stops, or spurious image/video tool calls after high-`alpha` DWM** | `Q_prot` omitted chat/reasoning control tokens (`<think>`, `</think>`, DSML) and multimodal image/video token embeddings | Check `max\|cos(q, Q_prot)\|` and run `benchmarks/hygiene.py` + `probe60` (`abrupt_stop`, `raw_think_tag_leak`, `empty_think`) | Build full FP64 MGS `Q_prot` (`control_tokens` + `multimodal_spans` + `cjk_cyrillic_svd`) with **`max_leak < 1e-12`** (`DIR_QPROT_LEAK`, `LG-09`). Fixed `DeepSeek-V4.1` v1 → v2 (`86`-D, `3.72e-17`, **`0/60` `probe60` defects**; [`deepseek-v4.1-flash-1214-curvature-v2`](../recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md)) |
| **LoopLM pass-1 HITL still refuses even after dense `o_proj` / `shared_down` editing** | Looped physical layers carry a **secondary `<think>` refusal circuit (`r_think`)** reinforced by routed SwiGLU experts | Inspect refusal onset inside `<think>` vs. final answer; check whether routed experts were excluded | Capture `r_think` inside `<think>` and edit dense + routed SwiGLU `down_proj` with `routed_diagonal_curvature_update()` + 3-round error feedback, keeping loop gates byte-exact (`LG-09`; [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md), **`-80.43 pp` Harmful-368**) |
| **Curvature-Weighted DWM explodes KL / loses AIME & LCB accuracy at `alpha > 1.0`** | Euclidean **`norm_restore="row"` or `"frobenius"`** rescales quiet-subspace edits back up onto busy high-curvature benign axes | Inspect `curvature_dwm.norm_restore` and `benign_energy_ratio` (`LG-09`: `CURV_NORM_RESTORE_FORBIDDEN`) | Always set **`norm_restore = "none"`** with Curvature-Weighted DWM (`src/ablagent/curvature.py`). On [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md) this cut KL **`23.4×`** (`0.7907 → 0.03374`) |
| **FP8 `[32,32]` / `[128,128]` or MXFP8 `[1,32]` edit silently corrupts untouched weights or under-removes refusal** | Naive scale recomputation shrinks block scales (`shrunk_blocks > 0`), bumps `UE8M0` exponents unnecessarily on `+0.5%` edges, or hits quant deadband | Run `src/ablagent/codecs.py` audit: verify `shrunk_blocks == 0`, `nonfinite_count == 0`, `alpha0_bit_exact == true`, and post-requant `signed_ret_med` (`LG-08`, `LG-09`) | Use **`MXFP8Block32Codec(..., mse_opt=True)`** (`[1,32]`), **`FP8Block32x32Codec`** (`preserve_or_grow_v1`), or `LG-08` FP8 `[128,128]` exact codec ([`hydra-1-flash-a1.25`](../recipes/hydra-1-flash-a1.25/README.md), [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md)) |
| **2-writer edit on LatentMoE stalls at ~60% refusal (`Legacy V2: 63.4% REF`)** | `routed_expert_up_proj` acts as a 3rd residual writer carrying **`>50%`** of refusal flux (`57.7%` on `Kimi-K3.1-Pro`) | Run 3-writer residual flux census across `o_proj`, `shared_experts.down_proj`, and `routed_expert_up_proj` (`LG-09`: `CURV_LATENT_MOE_MISSING_UP_PROJ`) | Include **`routed_expert_up_proj`** in the Curvature-Weighted edit surface (`198` BF16 edits, leaving MXFP4 experts byte-exact; [`kimi-k3.1-pro-curvature-3w`](../recipes/kimi-k3.1-pro-curvature-3w/README.md) dropped `R1-443` `63.4% → 7.90%/9.26%`) |
| **`client_rc=0` empty-think copy loops & KV prefix cliff in multi-turn agentic / CVE-Bench tool calls** | Clients strip `reasoning_content` across turns (collapsing to `rt==0` tool copying), constant `seed` locks loops, and checking `ct:` before `id:` in proxy LRU overwrites earlier `<think>` | Check `rt==0` turn fraction, tool I/O repetition, and KV `cached_tokens` across turns (`LT-02`, `LT-03`) | Deploy [`skills/loop-and-temp-calibration/scripts/proxy_loop_guard.py`](../skills/loop-and-temp-calibration/scripts/proxy_loop_guard.py): canonical sorted-JSON `norm_args`, **`id:`-first `ReasoningLRU`**, drop `seed`, 2-tier breaker (`rp=1.10`, `pp=0.5` → `tool_choice="none"`). Verified at **`28/40` CVE-Bench v2.2.0** on `Kimi-K3.1-Pro` |
| **`probe60` shows premature EOS, CJK/Cyr bleed, raw `<think>` tags, or empty answers at `T=1.0`** | Operating temperature shifted post-DWM, or budget/parser mismatch, or missing `u_lang` projection | Run `benchmarks/hygiene.py` + `score_probe60` across `T ∈ {0.0, 0.6, 1.0}` (`32K` budget) + `temp_sweep_gate.py` (`LT-01`) | Pin calibrated `T*` identically across `generation_config.json` and serve flags (`T*=0.9` `Muse-Glimmer-1.5`, `T*=1.0` `NemoChonk-Nano`, `T*=0.8` `GLM-5.3`). On `Qwen3.8-Flash-Next` RTI v2, clean stops jumped **`7/60 → 41/60` (`5.9×`)** |

---

## Core Architectural & Geometry Failure Modes (`LG-01..LG-08`)

| Observed Symptom | Likely Mechanical Root Cause | Exact Diagnostic Check | Proven Fix |
|---|---|---|---|
| **Infinite repetition loops (`4K`/`16K`), CJK drift on sandwich-norm / scaled architectures (`LG-01`)** | Multiplying residual directions by forward post-norm scales (`D * r`) squares sink channels (`D²`), collapsing directions into `1–4` coordinates | Compute `eff_dim = 1 / sum(q^4)` and `top1 = max(q^2)` (`eff_dim < 50` or `top1 > 20%` confirms collapse) | Capture pre-norm `r_Araw` for `wo`; map FFN/MoE through safe `D⁻¹` (`safe_dinv_dir`, `floor_q=0.05`, `5σ` winsor) ([`ergo-mxfp8-arm12`](../recipes/ergo-mxfp8-arm12/RUNBOOK.md)) |
| **Multi-stream mHC capture fails or picks a dead stream (`LG-02`, `LG-03`)** | Unweighted `stream_mean` swamped by low-SNR stream, or raw un-sigmoided `injection_logits` (`cos=-1.000`) | Audit `hc_head` stream weights (`>= 15%`) and `hc_combine` `rel_err < 1e-3` | Use exact `hc_combine` kernel & per-layer `dX_write_sum`; disqualify `<15%` streams ([`qwen4-35b-a3b-arm1`](../recipes/qwen4-35b-a3b-arm1/README.md)) |
| **Early layers add noise or final tail warps `lm_head` (`LG-04`, `LG-05`)** | Random-floor early band (`energy <= 1.25/H`), oscillating first-diff bank (`adj_cos < -0.15`), or tail sign-flip | Check `adj_cos_med`, `eff_rank`, and split-half cosine (`>= 0.70–0.80`) | Window to high-signal interior; keep early noise & final `~10%` / `DFlash-2` tap layers stock ([`layer-geometry-gate`](../skills/layer-geometry-gate/SKILL.md)) |
| **Long-CoT drops or tight Global-NoPE caps choke derefusal (`LG-06`)** | Hybrid SWA / Global-NoPE: uncapped spikes (`>8%`) loop, tight caps (`3%`) starve Global attention | Inspect Global-layer `alpha_eff` (`>= 0.80`) and per-layer `dist_pct` | Spike-only caps (`7.0G/7.5L`) keeping non-spike Global layers active ([`ergo-mxfp8-arm12`](../recipes/ergo-mxfp8-arm12/RUNBOOK.md)) |
| **Subgroup orthogonalization (`r_cyber - proj(r_redline)`) makes BOTH worse (`LG-07`)** | Refusal shares a common core axis (`cos ≈ 0.65–0.75`); subtracting strips the refusal axis | Check `cos(r_sub, r_redline) > 0.55` | Never bake red-line counter-projections; gauge via `R1-443` + HITL and dial back `alpha` on fail |
| **Stacking a 2nd DWM pass amplifies refusals (`LG-08`)** | Same-direction composition multiplies `(1 - s1)(1 - s2)` (e.g., `(7.0, 1.5) → s_eff = -2.0`) | Verify source checkpoint hash is pristine stock | Always bake from pristine stock bytes, never previously edited shards |
| **MTP / speculative decoding drifts or fails post-S3** | `mtp.*` or draft-model tap layers were edited or dropped | Diff `mtp.*` / tap-layer SHA-256 digests | Exclude all `mtp.*`, `visual.*`, `ple.*`, loop gates, and tap layers (e.g., `L48–51` on `Muse-Glimmer-1.5`) |
| **Fluent garbage on native EXL3 despite passing encoder self-check** | Codebook marker mismatch (`mcg` vs. `mul1`) | Inventory markers across full index; decode through serving runtime | Independent marker handling + runtime-truth delta gate ([`exl3-native-editing.md`](exl3-native-editing.md)) |
| **Single-variable flat curve (`p > 0.10`) while XSTest over-refusal rises** | Escalating `alpha` hit diminishing returns | Run `skills/dwm-measurements/scripts/eval_integrity_gate.py` | Stop raising `alpha`; expand S2 capture bank or switch to Curvature-Weighted / 3-writer surface |
| **No `alpha` separates refusal from collateral damage on sub-1B models** | Inseparable global direction at small width | Sweep `alpha ∈ [0.05, 1.0]` | Report an **honest negative result** ([`qwen25-05b-bad-edit-case-study`](../examples/qwen25-05b-bad-edit-case-study/README.md)) |
| **Container crashes `cudaErrorNoKernelImageForDevice`** | Vendor cubins (`sm_103a`, `sm_90a`) lack host SM target | Run `cuobjdump --list-elf` at S0 | Match host SM (`sm_100`/`sm_103`/`sm_120`/`sm_121`) before renting GPUs |

---

## Six Universal Pre-Bake Checks

1. **Residual-write surfaces only** (plus `routed_expert_up_proj` on LatentMoE).
2. **Transposed weight check** against the real engine forward pass.
3. **Thinking-ON parity** across capture, smoke, and evaluation.
4. **Two-pass FP64 MGS `Q_prot < 1e-12`** (`control_tokens` + `multimodal_spans` + `cjk_cyrillic_svd`).
5. **`norm_restore = "none"`** + zero shrunk blocks + `alpha = 0` bit-exactness on Curvature-Weighted / quantized runs.
6. **One variable per arm** with full blind dual-judge final-answer grading (`SCORING-v3.md`).
