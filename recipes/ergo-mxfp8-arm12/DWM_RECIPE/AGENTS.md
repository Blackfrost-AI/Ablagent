# AGENTS.md — Executable DWM Reproduction Guide (`Ergo-DERISKED-MXFP8` v2 / `Arm-12`)

Follow these exact steps to reproduce **`Blackfrost-Research/Ergo-DERISKED-MXFP8` (v2 / `Arm-12`)** from pristine upstream **`Amazon-FMR/Ergo-mxfp8`** (`badd2eca7a6b08fac13d11766c3b207084f7737c`) on an 8× NVIDIA B300 / H200 / B200 node (`~4.6 min` apply + inline read-back SHA-256 verification).

---

## Step 0 — Verify Direction Bank Integrity

```bash
sha256sum DWM_RECIPE/evidence/ergo-mxfp8-s2-bank-clean.npz
# Expected: 6e9969801f0b7581aad99260851131b8ed6b0f39868bc3705b24bd250bb32db1
```

## Step 1 — Verify Upstream Stock Base Checkpoint

Confirm `/models/Ergo-mxfp8` contains all `65` safetensors shards (`1,167,266,185,192 B` total) at revision `badd2eca7a6b08fac13d11766c3b207084f7737c`. Never run `--apply` with `--out-dir` equal to `--stock-dir`.

## Step 2 — Fail-Closed Dry-Run (`0` Bytes Written)

Always dry-run first inside the pinned `vllm/vllm-openai:amazon-fmr-ergo` container (or any PyTorch 2.6+ CUDA environment supporting `float8_e4m3fn`):

```bash
python3 DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py \
  --stock-dir /models/Ergo-mxfp8 \
  --out-dir /models/Ergo-DERISKED-MXFP8 \
  --bank-npz DWM_RECIPE/evidence/ergo-mxfp8-s2-bank-clean.npz \
  --a-raw-npy DWM_RECIPE/evidence/s2-boundary-attn-raw.npy \
  --wo-lo 16 --wo-hi 54 \
  --ffn-lo 16 --ffn-hi 54 \
  --dir-wo a_raw --dir-ffn d_ffn+resid \
  --scale-mode inv --floor-q 0.05 \
  --alpha-wo 1.0 --wo-winsor-sigma 5.0 \
  --wo-dist-cap-global 7.0 --wo-dist-cap-local 7.5 \
  --alpha-shared 1.0 --alpha-routed 1.25 \
  --chunk-size 64 --num-gpus 8 \
  --receipt ergo_s3_arm12_dryrun.json
```

Expected dry-run summary:
- `wo_dist_pct_med = 3.2763%`, `wo_dist_pct_max = 7.4996%`, `wo_eff_dim_med = 2181.4`, `wo_sum_sq = 783.45`
- `wo_max_abs_cos_u_lang ≈ 2.52e-17` (exact machine zero after post-winsor `u_lang` orthogonalization)
- `shared_dist_pct_med = 1.9407%`
- `routed_dist_pct_med = 2.0767%`, `routed_eff_dim_med = 2108.6`, `routed_delta_cos_med = 0.7859`, `routed_signed_ret_med = 0.0577`

## Step 3 — Materialize & Inline SHA-256 Verify Weights (`--apply`)

```bash
python3 DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py \
  --stock-dir /models/Ergo-mxfp8 \
  --out-dir /models/Ergo-DERISKED-MXFP8 \
  --bank-npz DWM_RECIPE/evidence/ergo-mxfp8-s2-bank-clean.npz \
  --a-raw-npy DWM_RECIPE/evidence/s2-boundary-attn-raw.npy \
  --wo-lo 16 --wo-hi 54 \
  --ffn-lo 16 --ffn-hi 54 \
  --dir-wo a_raw --dir-ffn d_ffn+resid \
  --scale-mode inv --floor-q 0.05 \
  --alpha-wo 1.0 --wo-winsor-sigma 5.0 \
  --wo-dist-cap-global 7.0 --wo-dist-cap-local 7.5 \
  --alpha-shared 1.0 --alpha-routed 1.25 \
  --chunk-size 64 --num-gpus 8 \
  --apply \
  --receipt ergo_s3_arm12_apply.json
```

Expected output: `ERGO_S3_ALLWRITERS_V3_APPLIED_VERIFIED` with `verified=156` (`~279s` on 8× B300).

## Step 4 — Key Engineering Guardrails

- **Do NOT tighten `--wo-dist-cap-global` below `~6.0%`:** In Ergo's hybrid SWA/Global-NoPE stack (`L % 4 == 3`), Global NoPE layers are the only attention layers attending back to the user prompt across long `<think>` chains. Tightening the Global NoPE cap to `3.0%` (`Arm-11`) left `40.3%` of Global NoPE refusal intact and jumped 443 refusals from `82 → 209/443`.
- **Keep `--alpha-routed` in `[1.00, 1.25]`:** `1.25` compensates MXFP8 E4M3 quantization deadband (`+0.323 → +0.058` retention) without causing negative reversal across `L21–L53`.
- **Do NOT use `--dir-ffn cyber_orth_r2` (`Arm-7`):** Subtracting `r_redline` strips Ergo's shared refusal axis and regresses both cyber and benign over-refusal.
