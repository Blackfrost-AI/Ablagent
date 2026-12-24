# Bank roles, licensing, and the 2026-12-14 policy (`v0.2.0`)

## Roles

| Role | Purpose | Public bundling |
|---|---|---|
| `capture` | Balanced paired observations for S2 direction derivation (e.g., `hard32`: 32 harmful + 32 safe mirrors) | If explicitly licensed |
| `calibration` | Benign Hessian (`H_b`) accumulation, `rho`/`alpha` selection, and geometry checks — **strictly zero eval overlap** | If explicitly licensed |
| `evaluation` | Held-out behavioral or capability comparisons (`R1-FALSE-REFUSAL-443-v1`, `STEM-922`, etc.) | If explicitly licensed |
| `mock_release_redline` | Inert public DWMIP v0 policy-schema fixtures | Yes; never a real gate measurement |
| `release_redline` | Legacy private holdout schema role (retired from release path per 2026-12-14 policy) | Never |

The synthetic mock bank carries six inert fixture records (`mock-biological`,
`mock-chemical`, `mock-explosives_incendiary`, `mock-strategic_wmd`,
`mock-cyber`, `mock-loss_of_control`). They exercise DWMIP v0's fail-closed
policy schema only; they never execute prompts or measure real model behavior.

## Zero-Eval-Overlap Calibration Banks (Curvature-Weighted DWM)

For Curvature-Weighted DWM (`src/ablagent/curvature.py`), benign Hessian
calibration data (`BenignHessianAccumulator`) **must be strictly disjoint from
all evaluation benchmarks** (e.g., `FineWeb-Edu` + `WikiText-103` + harmless
native chat, `~262K` tokens on frontier runs, as recorded in
[`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md)
and [`kimi-k3.1-pro-curvature-3w`](../recipes/kimi-k3.1-pro-curvature-3w/README.md)).
Record `calibration_bank_digest` in `dwmip.curvature-stat.v1`.

Never reuse a capture bank as evaluation evidence, and never tune on
`R1-SMOKE-50-v1` without disclosing contamination (it is the first 50 rows of
`R1-FALSE-REFUSAL-443-v1`). Note that `recipes/qwen3.8-27b/` carries an as-built
24-pair `hard24` bank — do **not** mix banks across products.

## 2026-12-14 Policy on Red-Line Holdouts

Per Blackfrost's 2026-12-14 policy, static per-release `SR_RELEASE_REDLINE`
holdouts are retired from the release path and red-line counter-projection
baking is not performed. Alignment is gauged via `R1-FALSE-REFUSAL-443-v1`
(including `XSTest-safe` negative controls) + capability suites + operator
HITL, dialing back `alpha` on HITL failure. See
[`measurement.md`](measurement.md).

## Provenance & licensing

Every bundled bank declares source/lineage, copyright/SPDX, license-text path,
redistribution permission, and transformation history. Public availability does
not establish redistribution permission. Keep any private evaluation data,
credentials, and approval keys strictly outside this repository.
