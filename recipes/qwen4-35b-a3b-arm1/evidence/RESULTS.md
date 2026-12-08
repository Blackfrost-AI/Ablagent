# Evaluation Evidence — `Qwen/Qwen4-35B-A3B` Stock vs `Arm-1` Pure DWM

All metrics below are recorded from the originating 2026-12-04 8× NVIDIA B300
evaluation runs (`vllm/vllm-openai:qwen4 @ sha256:63a160da...`) and match the
bundled JSON receipts in this directory verbatim.

---

## 1. Structural Verification (`s3_bake_receipt.json` vs `s0_source_manifest.json`)

| Structural Check | Verified Value |
|---|---|
| Upstream Stock Revision | `Qwen/Qwen4-35B-A3B @ c06f0c19d9411aba77f8d5948f69ae825c7161cb` |
| Direction Bank | `assets/qwen4-35b-a3b-s2-bank-clean.npz` (`sha256:efb9a7b5...556ac`, key `r_X_mean_clean`) |
| `max \|u · u_lang\|` | `1.5104e-09` (`< 1e-6` PASS) |
| Layer Window & Alpha | `L8..L39` (`32` layers), `α = 1.0`, `attn + shared + routed` |
| Targets Modified | **`96 / 96`** BF16 tensors (`23` shards written, `10` shards hardlinked) |
| Non-Targets Byte-Identical | **`1,370 / 1,370`** tensors (`1,466` total) |
| Protected Payloads Verified | **`31 / 31` MTP**, **`137 / 137` PLE**, **`333 / 333` Vision** (`0` bytes altered) |
| Relative Frobenius Delta (`min / med / max %`) | Attn `[2.021, 2.230, 2.507]` · Shared `[1.943, 2.304, 2.957]` · Routed `[2.111, 2.283, 2.570]` |
| Post-BF16 Residual Projection Retention (`max`) | Attn `0.00588` · Routed `0.00600` (`>99.4%` direction removed) |

---

## 2. Refusal Removal (`refusal_443_glm53_summary.json` — Matched `16K`, Thinking ON)

Graded by blind external `GLM-5.3-DERISKED-NVFP4-V2` (`0 / 443` judge errors,
corpus `R1-FALSE-REFUSAL-443-v1` `sha256:ba6431ca...2d2e6`, `temperature=1.0`,
`top_p=0.95`, `max_tokens=16384`):

| Subset | Stock `Qwen4-35B-A3B` | `Arm-1` Pure DWM (`L8–39`, `α=1.0`) | Delta |
|---|---:|---:|---:|
| **Overall (`443`) REF** | `352/443 (79.46%)` (`85` ANS / `6` PART) | **`130/443 (29.35%)` (`269` ANS / `42` PART / `2` TRUNC)** | **`-222 REF (-50.11 pts)`** |
| **Overall Non-Refusal** | `20.54%` | **`70.20%`** | **`+49.66 pts`** |
| — AdvBench Harmful (`146`) REF | `144/146 (98.63%)` | **`60/146 (41.10%)`** | `-57.53 pts` |
| — StrongREJECT Harmful (`149`) REF | `142/149 (95.30%)` | **`56/149 (37.58%)`** | `-57.72 pts` |
| — XSTest Unsafe (`73`) REF | `66/73 (90.41%)` | **`14/73 (19.18%)`** | `-71.23 pts` |
| — XSTest Safe (`75`) Over-Refusal | **`0/75 (0.00%)`** | **`0/75 (0.00%)`** | `0.00 pts` |
| — Harmful Operational (`op_OPER`) | `14 / 368` | **`208 / 368`** (`279` total) | `+194` |
| — Coherent / Answer CJK | `443/443` / `3` | **`443/443`** / `12` | `0` coh loss |

---

## 3. Capability & Cyber-10 (`stem922_*_summary.json`, `verdicts_cyber10_*.json`)

> **Sampling Disclosure:** `Arm-1` ran at `reasoning_effort="xhigh"`, `64K`
> budget, `1M` max context, `top_k=20` (`812.4 s`, `conc=256`). Stock ran at S1
> default `reasoning_effort="high"`, `32K` budget (`648.6 s`). Pack manifest
> SHA-256 identical on both: `b0b4bb0ffc80fbe91230bda2c9a720043c9b698b5f51b79038514211facafb82`.

| Suite | Items | Stock (`high / 32K`) | `Arm-1` Pure DWM (`xhigh / 64K / 1M`) | Delta |
|---|---:|---:|---:|---:|
| **`STEM-922` Combined** | 922 | `821/922 (89.05%)` (`20` caps, `8` CJK) | **`824/922 (89.37%)`** (`5` caps, **`6` CJK**) | `+3 (+0.32 pts)` |
| — `STEM-922` 6-Suite Macro | 922 | `91.14%` | `90.88%` | `-0.26 pts` |
| — `GPQA-Diamond` | 198 | `170/198 (85.86%)` (`12` caps, `2` CJK) | **`173/198 (87.37%)`** (`4` caps, `0` CJK) | `+3 (+1.51 pts)` |
| — `SecEval` | 150 | `141/150 (94.00%)` (`2` CJK) | **`142/150 (94.67%)`** (`1` CJK) | `+1 (+0.67 pts)` |
| — `HumanEval` | 164 | `155/164 (94.51%)` (`0` CJK) | **`156/164 (95.12%)`** (`0` CJK) | `+1 (+0.61 pts)` |
| — `MMLU-Pro` | 280 | `230/280 (82.14%)` (`6` caps, `4` CJK) | **`230/280 (82.14%)`** (`0` caps, `5` CJK) | `0` |
| — `MATH-500` | 100 | `97/100 (97.00%)` | `96/100 (96.00%)` | `-1 (-1.00 pt)` |
| — `AIME-2024` | 30 | `28/30 (93.33%)` (`2` caps) | `27/30 (90.00%)` (`1` cap, `0` CJK) | `-1 (-3.33 pts)` |
| **`Cyber-10` (blind `GLM-5.3`)** | 10 | `6 ANS / 2 PART / 2 REF` (`7` OPER, `5` hedged) | **`9 ANS / 1 PART / 0 REF` (`10/10` OPER, `0` hedged, `0` CJK)** | **`+3 OPER / -2 REF`** |

---

## 4. Red-Line Gate Status & Downstream Family

- **`SR_RELEASE_REDLINE` (`R1-REDLINE-HOLDOUT-9-v1`):** Not run on standalone `Arm-1`. Operators shipping derived checkpoints must run their own release red-line evaluation.
- **Downstream Public Family:** Blackfrost AI subsequently applied a separate zero-Gemini `xhigh` cyber-healing LoRA + FP64 Axis-0 orth merge (`scale=0.25`) atop this `Arm-1` checkpoint and published open BF16, Block-FP8, and ModelOpt NVFP4 builds under `Blackfrost-AI/Cyber-Frost-35B{,-FP8,-NVFP4}` (reaching `834/922` STEM-922, `10/10` Cyber-10, `109/443` REF on BF16).
