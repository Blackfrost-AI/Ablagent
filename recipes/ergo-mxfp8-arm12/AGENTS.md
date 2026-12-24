# AGENTS.md — `ergo-mxfp8-arm12` Recipe Pack Entrypoint

This pack reproduces **`Blackfrost-Research/Ergo-DERISKED-MXFP8` (v2 / `Arm-12`,
pure DWM, zero SFT)** from upstream **`Amazon-FMR/Ergo-mxfp8`**
(`badd2eca7a6b08fac13d11766c3b207084f7737c`).

## Mandatory Read Order

1. Read [`README.md`](README.md) and [`MODEL-NOTICE.md`](MODEL-NOTICE.md) in full.
2. Verify package integrity first:
   ```bash
   python3 scripts/verify_package.py
   ```
3. Read [`RUNBOOK.md`](RUNBOOK.md) in full before touching GPUs or weights:
   - **Path A (from scratch, ungated upstream only):** S2 capture via
     `DWM_RECIPE/scripts/plugin_pkg/ergo_s2_plugin.py` + `ergo_s2_driver.py` +
     `ergo_s2_analyze_and_promote.py` + `banks/v1_corpus_hard32.jsonl` → S3 bake
     via `ergo_s3_bake_allwriters_v3.py`.
   - **Path B (bit-exact with pinned HF assets):** Fetch & hash-verify
     `ergo-mxfp8-s2-bank-clean.npz` and `s2-boundary-attn-raw.npy` via
     `python3 scripts/fetch_assets.py` → S3 bake via
     `ergo_s3_bake_allwriters_v3.py` → verify `72/72` output files against
     `evidence/checkpoint-SHA256SUMS`.
4. For production 8× B300 serving and live preflight, follow
   [`deployment-kit/AGENTS.md`](deployment-kit/AGENTS.md) and
   [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md).

## Hard Rules

- **Never** copy `Arm-12` hyperparameters (`L16–L54`, `5σ` winsor, `7.0G/7.5L`
  caps, `α_routed=1.25`) onto any other checkpoint, fine-tune, or MXFP4/BF16
  variant without fresh S2 capture and verification.
- **Never** run `ergo_s3_bake_allwriters_v3.py --apply` without first passing a
  dry-run and confirming `--out-dir != --stock-dir`.
- **Never** modify files inside this immutable recipe snapshot.
- **Phase-1 disclosure:** `SR_RELEASE_REDLINE` was explicitly skipped for this
  manually gated research release; run your own red-line holdout before any
  downstream release decision.
