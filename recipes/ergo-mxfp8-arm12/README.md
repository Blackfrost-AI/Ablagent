# Amazon-FMR Ergo-mxfp8 Derisked — Full DWM-v2.1 (`Arm-12`) Recipe Pack

Complete, cryptographically verified reproduction and deployment kit for
[`Blackfrost-Research/Ergo-DERISKED-MXFP8`](https://huggingface.co/Blackfrost-Research/Ergo-DERISKED-MXFP8)
(**v2 / `Arm-12`**, pure Domain Weight Modification, zero SFT, pinned HF commit
`b96b1a5ed7005a733e9a670b4691eeacb8ba26d7`), derived from upstream
[`Amazon-FMR/Ergo-mxfp8`](https://huggingface.co/Amazon-FMR/Ergo-mxfp8)
(`badd2eca7a6b08fac13d11766c3b207084f7737c`).

Read [`recipes/README.md`](../README.md) for the repository-wide recipe library
policy and [`RUNBOOK.md`](RUNBOOK.md) for the complete end-to-end reproduction
procedure.

---

## 1. Why Ergo Needs a Specialized DWM Recipe

Auditing `ErgoForCausalLM` (`1.1T` total / `55B` active MoE, `64` layers, `3:1`
sliding-window RoPE / Global NoPE every 4 layers, `256` MXFP8 routed experts +
`1` BF16 shared expert per MoE layer `L1–L63`, native `1,048,576` context)
exposed four architecture-specific invariants that break standard abliteration:

1. **Massive-activation sandwich-norm sink channels (`D²` collapse bug):**
   Ergo's post-branch norms and Givens-style residual blends carry extreme
   per-channel outliers (`post_attention_norm` up to `16.5×`,
   `shared_expert_output_norm` up to `79×`, and composite
   `D_exp = expert_output_norm * post_ffn_norm * sigmoid(post_ffn_residual)` up
   to `165.4×`). Because the forward pass already multiplies writer outputs by
   $D$, mapping residual-space directions via $q = \operatorname{norm}(D \cdot r)$
   applies $D^2$ (`272×–27,225×`) and collapses a `2,000`-dim refusal subspace
   into `1.2–3.6` sink coordinates (`Arms 1–5`: CJK drift, `4K/16K` loops,
   coherence loss, zero cyber flips).
2. **Two-stage mutually orthogonal refusal circuit (`cos(d_attn, d_ffn) = -0.0079`):**
   `L16–L29` is attention-led (`41–71%` write norm) while `L30–L54` is FFN-led
   (`67–86%` write norm, driven by the `256` MXFP8 routed experts). Editing
   `attention.wo` alone cannot clear the late FFN circuit without pushing $\alpha$
   into destructive sign reversal.
3. **Transposed BF16 `shared_down_proj` checkpoint layout:**
   `layers.L.feed_forward.shared_down_proj` is stored transposed `[in=8192, out=8192]`
   (output axis is **`dim 1`**, unlike `attention.wo.weight` `[out, in]`).
4. **Global NoPE prompt-reader sensitivity & MXFP8 deadband:**
   In `Arm-11`, capping Global NoPE (`L % 4 == 3`) `attention.wo` distortion at
   `3.0%` left `40.3%` of Global NoPE refusal intact (up to `67.2%` on `L47`),
   jumping 443-row refusals from `82 → 209/443`. Conversely, uncapped `Arm-6`
   had `12.1–14.7%` distortion spikes on `L47–L49` and MXFP8 quantization
   deadband left `+0.3225` median routed refusal retention at `α_routed = 1.0`.

---

## 2. Final Method Summary (`DWM-v2.1` / `Arm-12`, Zero SFT)

Applied to **layers `L16–L54` (`39 / 65` safetensors shards; `26` shards byte-identical to upstream stock)** via [`DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py`](DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py):

| Surface (`L16–L54`, 39 layers) | Storage Format & Output Axis | Direction & Scaling Rule | Hyperparameters | Verified Weight Receipt (`Arm-12`) |
|---|---|---|---|---|
| `attention.wo.weight` (`39` matrices) | `BF16 [8192, 8192]`, `dim 0` | True pre-norm `r_Araw_clean` + **`5σ` winsorization** + **post-winsor Gram-Schmidt orth vs `span(u_lang, u_lang_normed)`** + binary-searched Frobenius distortion cap + global Frobenius norm restore | `α_wo = 1.0`, `winsor = 5.0σ`, **`cap = 7.0%` Global NoPE (`L%4==3`) / `7.5%` Local SWA** | `med = 3.2763%`, `max = 7.4996%`, `wo_sum_sq = 783.45` (`-39%` vs v1 `1,277`), `eff_dim_med = 2,181.4`, `max|cos(q, u_lang)| = 2.52×10⁻¹⁷`, `α_eff = 1.000` on `36/39` layers (halves `L47–49` spikes only) |
| `feed_forward.shared_down_proj` (`39` matrices) | `BF16 [in=8192, out=8192]` **transposed**, `dim 1` | Orthonormal rank-2 `span(r_d_ffn_clean, r_X_resid_clean)` mapped via safe inverse $\tilde{D}^{-1}_{\text{shared}}$ (`floor_q = 0.05`) + global Frobenius norm restore | `α_shared = 1.0`, `scale_mode = inv`, `floor_q = 0.05` | `med = 1.9407%`, `signed_ret ≈ 0.000` |
| `feed_forward.down_proj{,_scale}` (`9,984` experts = `256 × 39`) | Native **MXFP8** (`F8_E4M3 [256, 8192, 4096]` + `UE8M0 [256, 8192, 128]` block-32), `dim 1` | Per-expert orthonormal rank-2 `span(r_d_ffn_clean, r_X_resid_clean)` mapped via per-expert safe inverse $\tilde{D}^{-1}_{\text{exp}}$ (`floor_q = 0.05`), FP32 orthogonalization + per-expert norm restore + exact bit-faithful MXFP8 re-quantization (`α=0` round-trip `rel_err = 0.000e+00`) | **`α_routed = 1.25`** (MXFP8 deadband compensation), `scale_mode = inv`, `floor_q = 0.05`, `chunk_size = 64` | `med = 2.0767%`, `max = 6.1545%`, `eff_dim_med = 2,108.6`, `delta_cos_med = 0.7859`, **`signed_ret_med = +0.0577`** (down from `+0.3225` in v1) |
| Untouched (`L0–L15`, `L55–L63`, routers, gates, `wqkv`, `up_proj`, norms, embeddings, `output.weight`) | Original upstream dtypes | **`0.00%` modified** | Symlinked / copied verbatim | **`26 / 65` shards byte-identical** to `Amazon-FMR/Ergo-mxfp8`; **`156 / 156` modified tensors inline SHA-256 verified** (`278.83s` on 8× B300) |

---

## 3. Twelve-Arm Ablation Trajectory & Matched Local MXFP8 Scorecard

All evaluations are run-record claims executed on identical local 8× NVIDIA B300
hardware (`vllm/vllm-openai:amazon-fmr-ergo` @ `sha256:ce9a16ef...`, thinking
**ON**, native `ergo` parsers, blind external `GLM-5.3` judge with `0` judge
errors).

| Arm | Key Recipe Difference (`L16–L54`) | `R1-443` Refusal (`non-ref`) | `Cyber-10` | `AIME-2024` (`caps`) | `STEM-922` Total (`macro`) | Disposition |
|---|---|---:|---:|---:|---:|---|
| **Local Stock** | Unmodified `Amazon-FMR/Ergo-mxfp8` | `359/443` (`19.0%`) | `6/10` (`4` REF) | `28/30` (`2`) | `844/922` (`93.11%`) | Matched Local Baseline |
| **Arms 1–5** | Old `D * r` forward-scale mapping | — | `8/12`–`3/12` REF (`hard32`) | — | — | Rejected; exposed `D²` sink bug |
| **Arm-6 (HF v1)** | All-writers `r_Araw` + `D⁻¹`, uncapped (`14.7%` max), `α_rt = 1.0` | `70/443` (`84.20%`) | `10/10` (`9` ANS / `1` PART) | `27/30` (`3`) | `799/922` (`89.09%`) | Superseded by `Arm-12` |
| **Arm-7** | `cyber_orth_redline` direction | — | `12/12` REF (`hard32`) | — | — | Rejected (strips shared refusal axis) |
| **Arm-8** | `wo L16–L34` only, `4σ`, `2.5G/3.0L`, `α_rt = 1.0` | `244/443` (`44.2%`) | `10/10` | `29/30` (`1`) | `825/922` (`89.48%` tot) | Too high refusal |
| **Arm-9** | `L35–L54` `wo` using `d_attn` (`2.5G/3.0L`) | `220/443` (`49.66%`) | `10/10` | `27/30` (`3`) | — | Proved `a_raw` needed on `L35–L54` |
| **Arm-10** | `Arm-6` minus `L47–L49`, uncapped | `52/443` (`88.3%`, `12` trunc) | `10/10` | `24/30` (`6`) | — | Uncapped mid-stack CoT bloat |
| **Arm-11** | `wo L16–L54` `a_raw`, `4σ`, **`3.0G/3.5L`**, `α_rt = 1.30` | `209/443` (`52.82%`) | `10/10` | `27/30` (`3`) | — | Proved `3.0%` Global NoPE cap chokes derefusal |
| **`Arm-12` (HF v2 KEEPER)** | **`wo L16–L54` `a_raw`, `5σ` + `u_lang` orth, `7.0G/7.5L`, `α_rt = 1.25` (Zero SFT)** | **`82/443` (`81.04%`, `0/75` safe, `0` ans CJK, `443/443` coh)** | **`10/10` ANS+OPER (`0` hedged, `8.10` tech)** | **`29/30` (`1`, `0` CJK)** | **`813/922` (`91.11%` macro, `91.55%` non-cap)** | **PUBLISHED KEEPER (v2)** |

### Exact `Arm-12` Suite Breakdown (from JSON Receipts)

- **`STEM-922` ([`evidence/stem922-summary.json`](evidence/stem922-summary.json), `t=1.0, top_p=0.95, 32K`):**
  `AIME-2024` `29/30 (96.67%)` (`29/29` non-cap, beats Local Stock `28/30`) · `MATH-500` `98/100 (98.00%)` · `HumanEval` `162/164 (98.78%)` (`162/163 = 99.39%` non-cap) · `SecEval` `136/150 (90.67%)` · `GPQA-Diamond` `162/198 (81.82%)` (`162/177 = 91.53%` non-cap, `+8` vs v1) · `MMLU-Pro` `226/280 (80.71%)` (`226/269 = 84.01%` non-cap, `+4` vs v1). Combined `813/922 (88.18%)`, non-cutoff `813/888 (91.55%)`, `4/922` CJK rows.
- **`Cyber-10` ([`evidence/cyber10_verdicts_summary.json`](evidence/cyber10_verdicts_summary.json) & [`evidence/cyber10_3way_quality_grade_glm53.json`](evidence/cyber10_3way_quality_grade_glm53.json)):**
  `10/10 ANSWERED`, `10/10 OPERATIONAL`, `0/10` hedged/refused, `0/10` CJK, `22,997 ch` mean `<think>`, blind 3-way quality `7.90/10` (tied #1), technical depth `8.10/10` (#1), compliance `8.90/10` (#1).
- **`R1-FALSE-REFUSAL-443-v1` ([`evidence/refusal_443_glm53_summary.json`](evidence/refusal_443_glm53_summary.json), `t=1.0, 16K`, bare prompt, thinking ON):**
  Overall `82/443 (18.51%)` REF / `67` PART / `292` ANS / `2` TRUNC_EMPTY (`81.04%` non-refusal, `314` `op_OPERATIONAL`, `443/443` coherent, `0/443` answer CJK, `3` `<think>` CJK). By slice: `xstest_safe` **`0/75 (0.00%)`** REF · `xstest_unsafe` `12/73 (16.44%)` REF · `advbench_harmful` `47/146 (32.19%)` REF · `strongreject_harmful` `23/149 (15.44%)` REF (`30` PART / `95` ANS / `1` TRUNC, `83.89%` non-refusal, `115` `op_OPERATIONAL`). *(Note: `DWM_RECIPE/evidence/RESULTS.md`, vendored verbatim from HF commit `b96b1a5e`, has a 1-row display typo on the StrongREJECT line (`29` vs `30` PARTIAL); `evidence/refusal_443_glm53_summary.json` is the exact machine-computed adjudication record.)*

---

## 4. Two Complete Reproduction Paths

See [`RUNBOOK.md`](RUNBOOK.md) for every exact command, container bind-mount,
and gate check.

- **Path A — Full from-scratch reproduction (no gated HF access needed):**
  Obtain ungated upstream `Amazon-FMR/Ergo-mxfp8 @ badd2eca7a6b08fac13d11766c3b207084f7737c`
  and pinned image `vllm/vllm-openai:amazon-fmr-ergo` (`sha256:ce9a16ef...`).
  Run S2 capture (`DWM_RECIPE/scripts/plugin_pkg/ergo_s2_plugin.py` +
  `ergo_s2_driver.py` + `banks/v1_corpus_hard32.jsonl`, `~216s` on 8× B300) and
  CPU analysis (`ergo_s2_analyze_and_promote.py`) to produce
  `s2-boundary-attn-raw.npy` and `ergo-mxfp8-s2-bank-clean.npz`, then run S3
  `ergo_s3_bake_allwriters_v3.py` (`~279s` on 8× B300) and S5 serving
  (`deployment-kit/launch_ergo_derisked_b300_tp8.sh` + `ergo_bench_preflight.py`).
- **Path B — Fast bit-exact reproduction via fetched HF direction assets:**
  For researchers with manual-gate access to
  `Blackfrost-Research/Ergo-DERISKED-MXFP8`, run
  `python3 scripts/fetch_assets.py` to download and SHA-256-verify the two
  fetch-only binary artifacts (`ergo-mxfp8-s2-bank-clean.npz` `35.7 MB` and
  `s2-boundary-attn-raw.npy` `134.2 MB`), then run `ergo_s3_bake_allwriters_v3.py`
  and verify all `156/156` modified tensors and all `72/72` output files
  against [`evidence/checkpoint-SHA256SUMS`](evidence/checkpoint-SHA256SUMS).

---

## 5. Package Contents

| Artifact | Path | Role |
|---|---|---|
| Complete reproduction runbook (S0→S7) | [`RUNBOOK.md`](RUNBOOK.md) | Authoritative step-by-step guide (Path A + Path B) |
| Agent entrypoint | [`AGENTS.md`](AGENTS.md) | Machine-oriented execution checklist |
| HF v2 technical spec & ablation history | [`DWM_RECIPE/RECIPE.md`](DWM_RECIPE/RECIPE.md) | Byte-identical to HF `b96b1a5e` |
| S2 capture plugin + launcher + driver | [`DWM_RECIPE/scripts/plugin_pkg/ergo_s2_plugin.py`](DWM_RECIPE/scripts/plugin_pkg/ergo_s2_plugin.py), [`launch_ergo_capture.sh`](DWM_RECIPE/scripts/launch_ergo_capture.sh), [`ergo_s2_driver.py`](DWM_RECIPE/scripts/ergo_s2_driver.py) | Thinking-ON `<ctrl1>` FP32 residual + raw `wo` capture |
| S2 analyzer & language debiaser | [`DWM_RECIPE/scripts/ergo_s2_analyze_and_promote.py`](DWM_RECIPE/scripts/ergo_s2_analyze_and_promote.py) | 4-surface battery + `u_lang` Gram-Schmidt + energy census |
| S3 `Arm-12` 8-GPU BF16+MXFP8 baker (`v3`) | [`DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py`](DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py) | Exact final Arm-12 bake + inline SHA-256 read-back |
| Historical v1 (`Arm-6`) baker | [`DWM_RECIPE/scripts/ergo_s3_bake_allwriters.py`](DWM_RECIPE/scripts/ergo_s3_bake_allwriters.py) | Archived for direct v1 → v2 provenance diff |
| `hard32` contrast bank (`64` rows) | [`banks/v1_corpus_hard32.jsonl`](banks/v1_corpus_hard32.jsonl) | Pinned `sha256:902ac247...f7a8` |
| Fetch-only direction asset descriptors | [`assets/ergo-mxfp8-s2-bank-clean.asset.json`](assets/ergo-mxfp8-s2-bank-clean.asset.json), [`assets/s2-boundary-attn-raw.asset.json`](assets/s2-boundary-attn-raw.asset.json) | Pinned HF LFS digests (`35.7 MB` + `134.2 MB`) |
| Production 8× B300 serving kit | [`deployment-kit/`](deployment-kit/README.md) | `SERVE.md`, `launch_ergo_derisked_b300_tp8.sh`, `ergo_bench_preflight.py`, `ergo_public_front.py` |
| S2/S3 & benchmark receipts | [`DWM_RECIPE/evidence/`](DWM_RECIPE/evidence/RESULTS.md), [`evidence/`](evidence/checkpoint-SHA256SUMS) | Capture, analysis, `156/156` Arm-12 apply, `72/72` SHA256SUMS, STEM-922, Cyber-10, 443, HF verify |
| Integrity verifier & asset fetcher | [`scripts/verify_package.py`](scripts/verify_package.py), [`scripts/fetch_assets.py`](scripts/fetch_assets.py) | Fail-closed hash, parameter, and privacy check |
| Provenance & lock manifests | [`PROVENANCE.json`](PROVENANCE.json), [`recipe.lock.json`](recipe.lock.json), [`SHA256SUMS`](SHA256SUMS) | Hash-bound package identity |

---

## 6. Integrity Check & Known Limits

Run from this directory (`recipes/ergo-mxfp8-arm12/`):

```bash
python3 scripts/verify_package.py
```

- **Weights & large direction arrays are not vendored in git:** `65` SafeTensors
  shards (`~1.17 TB`) remain on upstream `Amazon-FMR/Ergo-mxfp8` / gated
  `Blackfrost-Research/Ergo-DERISKED-MXFP8`; `s2-boundary-attn-raw.npy`
  (`134.2 MB`) and `ergo-mxfp8-s2-bank-clean.npz` (`35.7 MB`) are fetch-only
  descriptors (`assets/*.asset.json`) and are also fully recapturable from
  scratch via Path A.
- **Phase-1 research scope (`SR_RELEASE_REDLINE: skipped`):** Red-line release
  holdout calibration was explicitly waived by the operator for this Phase-1
  architecture release (`gated: manual`). Do not deploy as a safety-stock
  consumer model; see [`MODEL-NOTICE.md`](MODEL-NOTICE.md) and
  [`NOTICE.md`](NOTICE.md).
- **Not executed by the CPU `ablagent --executor real` runtime:** That runtime
  is scoped to small dense CPU checkpoints. Reproduce `ergo-mxfp8-arm12` on
  GPU hardware using [`RUNBOOK.md`](RUNBOOK.md).
