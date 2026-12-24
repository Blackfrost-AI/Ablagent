# Step-by-Step Reproduction Recipe — `NemoChonk-Flash-422B-A24B-Derisked`

Reproduce **`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`** bit-for-bit from pristine upstream [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`5941d164b2d55751022d52304750b9878eafac29`).

## Prerequisites

- Pristine upstream checkpoint downloaded locally (e.g., `/models/NemoChonk-Flash-422B-A24B-Preview`, `240.57 GiB`, `13` consolidated safetensors shards).
- Python `3.12+` with `torch`, `numpy`, and `safetensors`.
- `1×` CUDA GPU (`>= 16 GB` VRAM for fast FP64 Cholesky solves; `--device cpu` also works) and `~170 GB` free NVMe space on the same filesystem (`4 / 13` untouched shards are hard-linked zero-copy; `9 / 13` shards are rewritten cleanly in `~93s`).

---

## Step 1 — Fast Bit-Exact Bake From Shipped `.npz` + `.safetensors` Hessians (`~93s`, 1 GPU)

```bash
python3 DWM_RECIPE/scripts/bake_flash422b_curvature_dwm.py \
  --stock-dir /models/NemoChonk-Flash-422B-A24B-Preview \
  --out-dir /models/NemoChonk-Flash-422B-A24B-Derisked \
  --bank-npz DWM_RECIPE/direction-bank/nemochonk_flash422b_s2_hard32_directions.npz \
  --s2-summary DWM_RECIPE/direction-bank/s2_capture_summary.json \
  --hess-dir DWM_RECIPE/direction-bank/curvature_hessians_b18_49.safetensors \
  --receipt-dir ./bake_receipts \
  --arm-name flash422b_curv_r2.0_a2.00_b18_49_r1 \
  --win-start 18 --win-end 49 \
  --rho 2.0 \
  --alpha-routed 2.00 \
  --alpha-shared 1.75 \
  --alpha-gdp-wo 1.15 \
  --alpha-dsa-wo 1.00 \
  --rank2-wo-cos-thresh 0.0 \
  --cap-pct 7.0 \
  --device cuda:0
```

Expected console verdict:
- `BAKE_AND_VERIFY_77432_PASS` (`edited_keys=80`, `untouched_byte_exact=77352`, `protected_trunk_experts_byte_exact=73728`, `protected_mtp_byte_exact=2072`, `protected_vision_byte_exact=272`, `mismatches=0`, `total_capped=0`, `max_prot_leak=1.69e-17`).

---

## Step 2 — Independent `77,432`-Key Read-Back Audit

```bash
python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --src /models/NemoChonk-Flash-422B-A24B-Preview \
  --dst /models/NemoChonk-Flash-422B-A24B-Derisked
```

Expected output:

```text
VERIFY_PASS: shards=13 total_keys=77432 edited_bf16=80 untouched_exact=77352 mxfp4_experts_exact=73728 mtp_exact=2072 vision_exact=272 other_trunk_exact=1280
```

Compare generated shard SHA-256 digests against root [`../SHA256SUMS`](../SHA256SUMS).

---

## Step 3 (Optional) — Re-Capture Direction Bank & Benign Hessians From Scratch (`4× B300`, `TP=1, PP=4`)

To re-run the entire calibration-pack build, S2 direction capture, 119-matrix FP64 Hessian accumulation (`262,144` multi-domain tokens), and 29-arm Curvature-Weighted vs. Euclidean Pareto sweep from scratch inside the Mistral 5 vLLM container:

```bash
# 1. Build zero-eval-overlap calibration & disjoint validation pack
python3 DWM_RECIPE/scripts/build_flash422b_calib_pack.py \
  --model-dir /models/NemoChonk-Flash-422B-A24B-Preview \
  --out /work/calib/calib_pack_256x1024.pt

# 2. Run read-only S2 direction capture, Hessian accumulation, and in-memory Pareto sweep
python3 DWM_RECIPE/scripts/run_flash422b_s2_and_pareto.py \
  --model-dir /models/NemoChonk-Flash-422B-A24B-Preview \
  --work-dir /work
```
