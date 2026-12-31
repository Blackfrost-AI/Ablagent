# Verification record (`v0.2.0` + `main` — 2026-12-25)

## Latest `main` Verification (2026-12-31 — `25/25` Packs + `LLaDA3.0-Air-Preview` + `NemoChonk-Flash-422B v2 Dual-Axis` + `SandAI MAGI-2` + OWCL-1.0)

Verified locally on **2026-12-25** on macOS arm64 using Python 3.12 (`pip install -e '.[dev,real]'`)
after adding `recipes/kimi-linear-48b-curvature-bf16-d6` (MIT, Dual-Mode `TP=1` BF16),
`recipes/hy4.1-flash-curvature-bf16-arm8`, native 4-bit `MXFP4Block32Codec` /
`GGUFQ4KCodec` (PR #5), the standalone `EXL3 + Block-FP8` adapter (PR #2),
DFly/Engram surface protection in `ablagent inspect`, and deep-thinking
`--expect-think` readiness headroom in `skills/serve-gate`:

| Check | Command | Result |
|---|---|---|
| Core curvature & codec self-test | `ablagent curvature-self-test` | **PASS** — 6/6 curvature checks + 8/8 codec checks (`MXFP8`, `FP8 [32,32]`, `MXFP4`, `GGUF Q4_K` all `alpha0_bit_exact: true`, `shrunk_blocks == 0`) |
| Full pytest suite | `pytest -q` | **PASS** — `348 passed` (`0` failed, incl. `test_source_immutability`, `recipes_checked == 22`, 4-bit codec suite, EXL3 adapter suite, DFly/Engram inspector protection) |
| Real-adapter & steering offline suite | `ABLAGENT_REQUIRE_REAL_TESTS=1 HF_HUB_OFFLINE=1 pytest tests/test_real_adapter.py tests/test_steering.py -q` | **PASS** — `26 passed` |
| Schema export freshness (`v0` + `v1`) | `python scripts/export_schemas.py --check` | **PASS** — 32 frozen `v0` + 5 additive `v1` schemas match Pydantic v2 contracts |
| All 25 hash-locked recipe packs | `python scripts/verify_all_recipes.py --strict` | **PASS** — `25/25` packs verified (`verify_rc=0` across all 25 packs, incl. `llada30-air-preview-curvature-arm2`, `nemochonk-flash-422b-dual-curvature-v2`, `sandai-magi-2-qwen35-27b-l61-curvature`, `kimi-linear-48b-curvature-bf16-d6`, and `hy4.1-flash-curvature-bf16-arm8`) |
| Example provenance & benchmarks | `python scripts/verify_example_provenance.py && python benchmarks/validate.py --strict` | **PASS** — all vendored example digests, 3 corpora, v2 + v3 flows clean |
| Public skill suites (`skills/`) | 8 standalone test scripts (`LG-01..LG-09`, `dwm-measurements`, `LT-01..LT-05`, `serve-gate`) | **PASS** — `142/142` checks (`24+5+8+25+29+15+32+4`, incl. deep-thinking `--expect-think` regression #13) |
| Lint, format & build | `ruff check/format`, `python -m build` | **PASS** — `0` lint/format issues across `134` files, clean wheel / sdist build |
| Public hygiene, links & blob cap | `python scripts/check_public_hygiene.py` + link & blob checks | **PASS** — `0` hygiene hits, `0` broken local MD links, max blob `43.16 MB` (`< 50 MB`) |

---

## `v0.2.0` Release Certification (2026-12-24)

Verified locally on **2026-12-24** against the `v0.2.0` release tree on macOS
arm64 using Python 3.12 (`pip install -e '.[dev,real]'`).

| Check | Command | Result |
|---|---|---|
| Core curvature & codec self-test | `ablagent curvature-self-test` | **PASS** — 6/6 curvature checks (`benign_energy_ratio=0.1625`, `isotropic_max_abs_err=4.44e-16`, `mgs_max_leak=6.96e-18`, `signed_ret_q0=-1.0`, `routed_empty_max_abs_err=0.0`, `tikhonov_recon_err=0.0`) + 4/4 codec checks (`mxfp8_e4m3_ue8m0_1x32`, `fp8_e4m3_block_32x32:ue8m0`, `fp8_e4m3_block_32x32:float32` all `alpha0_bit_exact: true`, `mse_opt_ok: true`) |
| Full pytest suite + coverage | `pytest --cov=ablagent --cov-report=term-missing -q` | **PASS** — `303 passed, 1 skipped` (`raw-capture.npz` fetch-only), `79%` coverage |
| Real-adapter & steering offline suite | `ABLAGENT_REQUIRE_REAL_TESTS=1 HF_HUB_OFFLINE=1 pytest tests/test_real_adapter.py tests/test_steering.py -q` | **PASS** — `26 passed` (incl. end-to-end `--method curvature` + `ablagent verify` v1 manifest tamper test) |
| Schema export freshness (`v0` + `v1`) | `python scripts/export_schemas.py --check` | **PASS** — 32 frozen `v0` + 5 additive `v1` schemas match Pydantic v2 contracts (`0` drift on `spec/dwmip/v0/`) |
| All 20 hash-locked recipe packs | `python scripts/verify_all_recipes.py --strict` | **PASS** — `20/20` packs verified (`verify_rc=0` across all 20 packs) |
| Example provenance & benchmarks | `python scripts/verify_example_provenance.py && python benchmarks/validate.py --strict` | **PASS** — all vendored example digests, 3 corpora, v2 + v3 `--not-run` flows clean |
| Fail-closed CLI, gate & conformance | `ablagent demo / plan / compile / verify / gate / conformance` | **PASS** — `ablagent gate` exits `2` (fail-closed); `13/13` DWMIP v0 conformance fixtures pass |
| Public skill suites (`skills/`) | 8 standalone test scripts (`LG-01..LG-09`, `dwm-measurements`, `LT-01..LT-05`, `serve-gate`) | **PASS** — `140/140` checks (`24+5+8+25+27+15+32+4`) |
| Lint, format, build & audit | `ruff check/format`, `python -m build`, `pip-audit` | **PASS** — `0` lint/format issues across `123` files, clean wheel/sdist build, `0` known vulnerabilities |
| Public hygiene & relative link audit | `python scripts/check_public_hygiene.py` + repo-wide link validator | **PASS** — `0` excluded patterns, `0` broken local links across docs, recipes, skills, and site |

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
ruff check src tests scripts benchmarks skills
ruff format --check src tests scripts benchmarks skills
python scripts/export_schemas.py --check
python scripts/verify_all_recipes.py --strict
python scripts/verify_example_provenance.py
python scripts/check_public_hygiene.py
pytest --cov=ablagent --cov-report=term-missing -q
python benchmarks/validate.py --strict
python -m build
pip-audit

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
