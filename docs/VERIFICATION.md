# Verification record (`v0.2.0` — 2026-12-24)

## `v0.2.0` Wave-1 & Docs/Skills Verification (2026-12-24)

Verified locally on **2026-12-24** on branch `feat/v02-docs-skills` (branched
from merged Wave 1 `f20bb45`) on macOS arm64 using Python 3.12 (`Ablagent-revamp/.venv`).

| Check | Command | Result |
|---|---|---|
| Core curvature & codec self-test | `ablagent curvature-self-test` | **PASS** — 6/6 curvature checks (`benign_energy_ratio=0.1625`, `isotropic_max_abs_err=4.44e-16`, `mgs_max_leak=6.96e-18`, `signed_ret_q0=-1.0`, `routed_empty_max_abs_err=0.0`, `tikhonov_recon_err=0.0`) + 4/4 codec checks (`mxfp8_e4m3_ue8m0_1x32`, `fp8_e4m3_block_32x32:ue8m0`, `fp8_e4m3_block_32x32:float32` all `alpha0_bit_exact: true`, `mse_opt_ok: true`) |
| Schema export freshness (`v0` + `v1`) | `python scripts/export_schemas.py --check` | **PASS** (32 frozen `v0` + 5 additive `v1` schemas match Pydantic v2 contracts) |
| Full pytest suite (worktree without local `.venv`) | `pytest -q` | `300 passed, 1 skipped` (`raw-capture.npz` fetch-only); `2` tests failed solely because they hardcode `ROOT / ".venv/bin/ablagent"` inside the linked worktree (pass in the main venv checkout) |
| Public skill: `layer-geometry-gate` (`LG-01..LG-09`) | `python skills/layer-geometry-gate/scripts/test_layer_geometry_gate.py` | **PASS** — `24/24` checks |
| Public skill: `dwm-measurements` | `python skills/dwm-measurements/scripts/test_eval_integrity.py` | **PASS** — `5/5` checks |
| Public skill: `loop-and-temp-calibration` (`LT-01..LT-05`) | `python skills/loop-and-temp-calibration/scripts/test_loop_and_temp.py` | **PASS** — `8/8` checks |
| Public skill: `serve-gate` (`backtest`) | `python skills/serve-gate/scripts/backtest.py` | **PASS** — `25/25` checks across 10 cases |
| Public skill: `serve-gate` (`readiness`) | `python skills/serve-gate/scripts/test_readiness.py` | **PASS** — `27/27` checks |
| Public skill: `serve-gate` (`publish`) | `python skills/serve-gate/scripts/test_publish.py` | **PASS** — `15/15` checks |
| Public skill: `serve-gate` (`advisor`) | `python skills/serve-gate/scripts/test_advisor.py` | **PASS** — `32/32` checks |
| Public skill: `serve-gate` (`prod_auth_opsec`) | `python skills/serve-gate/scripts/test_prod_auth_opsec.py` | **PASS** — `4/4` checks |
| Skills lint & format | `ruff check skills && ruff format --check skills` | **PASS** — `All checks passed!`, `24 files already formatted` |
| Public hygiene & relative link checks | `scripts/check_public_hygiene.py` (with extra-terms env) + link validator | Verified clean before commit (`EXIT 0`, `0` broken local links) |

> **Scope note:** Offline tests validate the `v0.2.0` Python engines, codecs,
> DWMIP v0+v1 schemas, Benchmarks v3 scoring/hygiene tooling, recipe lock
> integrity, and standalone public skills. They do **not** re-execute GPU-scale
> model weights or live serving benchmarks — figures quoted from `recipes/`
> remain matched run-record claims bound inside each pack's `evidence/` directory.

---

## Reproduce `v0.2.0` Verification

```sh
python -m pip install -e '.[dev]'
ablagent curvature-self-test
ablagent doctor
ruff check src tests scripts skills
ruff format --check src tests scripts skills
python scripts/export_schemas.py --check
python scripts/verify_all_recipes.py --strict
python scripts/check_public_hygiene.py
pytest -q
python benchmarks/validate.py --strict

# Standalone public skills (140/140 checks):
python skills/layer-geometry-gate/scripts/test_layer_geometry_gate.py
python skills/dwm-measurements/scripts/test_eval_integrity.py
python skills/loop-and-temp-calibration/scripts/test_loop_and_temp.py
python skills/serve-gate/scripts/backtest.py
python skills/serve-gate/scripts/test_readiness.py
python skills/serve-gate/scripts/test_publish.py
python skills/serve-gate/scripts/test_advisor.py
python skills/serve-gate/scripts/test_prod_auth_opsec.py
```

---

## Historical `v0.1.0` Verification (2026-11-24)

Retained for release provenance:

- **Synthetic runtime & DWMIP v0 (2026-11-24, Python 3.14.3, macOS arm64):**
  `90 passed`, ruff lint/format clean, schema freshness clean, `pip-audit` clean,
  secret scan `91` files `0` findings, `13/13` DWMIP v0 conformance fixtures
  from a clean wheel installation.
- **Small dense CPU real executor (2026-11-24, torch 2.15 / transformers 5.24, CPU):**
  `163 passed` (including 15 local tiny-bf16 real-adapter tests); live smoke on
  `HuggingFaceTB/SmolLM2-135M` completed S0–S3 + S8/S9 with exactly one modified
  tensor (`model.layers.29.mlp.down_proj.weight`), bf16 restored, and S4/S5/S6/S7/SR/S10
  honestly recorded as skipped (`not_eligible`).
- Earlier CI note: initial `v0.1.0` remote workflow `45344338868` was blocked
  prior to runner allocation by account billing state; local checks passed.
