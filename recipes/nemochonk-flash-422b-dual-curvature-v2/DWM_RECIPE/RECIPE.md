# Step-by-Step Reproduction Recipe — `NemoChonk-Flash-422B-A24B-Derisked` (v2)

Reproduce **`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (v2)** bit-for-bit directly from pristine upstream `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`5941d164b2d55751022d52304750b9878eafac29`).

## Prerequisites

- Pristine upstream checkpoint downloaded locally (e.g., `/models/NemoChonk-Flash-422B-A24B-Preview`, `240.57 GiB`, `13` consolidated safetensors shards).
- Python `3.12+` with `torch`, `numpy`, and `safetensors`.
- `1×` CUDA GPU (`>= 16 GB` VRAM; `--device cpu` also works) and `~200 GB` free NVMe space on the same filesystem (`3 / 13` untouched shards are hard-linked zero-copy; `10 / 13` shards are rewritten cleanly in `~116s`).

---

## Step 1 — Fast Bit-Exact Bake From Shipped `.npz` + `.safetensors` Hessians (`~2 min`, 1 GPU)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 DWM_RECIPE/scripts/bake_flash422b_v2_dual_curv_dwm.py \
  --stock-dir /models/NemoChonk-Flash-422B-A24B-Preview \
  --out-dir /models/NemoChonk-Flash-422B-A24B-Derisked \
  --stock-bank-npz DWM_RECIPE/direction-bank/nemochonk_flash422b_s2_hard32_directions.npz \
  --pivot-bank-npz DWM_RECIPE/direction-bank/nemochonk_flash422b_v2_mid_think_pivot.npz \
  --s2-summary DWM_RECIPE/direction-bank/s2_capture_summary.json \
  --hess-safetensors DWM_RECIPE/direction-bank/curvature_hessians_b14_49.safetensors \
  --receipt-dir ./bake_receipts \
  --arm-name flash422b_v2_dual_curv_r2.0_b14_49 \
  --win-start 14 --win-end 49 \
  --rho 2.0 \
  --alpha-routed 1.60 \
  --alpha-shared 1.40 \
  --alpha-gdp-wo 1.00 \
  --alpha-dsa-wo 0.90 \
  --cap-pct 7.0 \
  --device cuda:0
```

Expected console verdict:
- `BAKE_AND_VERIFY_77432_PASS` (`edited_keys=90`, `untouched_byte_exact=77342`, `protected_trunk_experts_byte_exact=73728`, `protected_mtp_byte_exact=2072`, `protected_vision_byte_exact=272`, `mismatches=0`, `total_capped=0`, `max_prot_leak=9.94e-17`).

---

## Step 2 — Independent `77,432`-Key Read-Back Audit

```bash
OMP_NUM_THREADS=1 python3 DWM_RECIPE/scripts/verify_checkpoint_v2.py \
  --src /models/NemoChonk-Flash-422B-A24B-Preview \
  --dst /models/NemoChonk-Flash-422B-A24B-Derisked
```

Expected output:

```text
VERIFY_PASS: shards=13 total_keys=77432 edited_bf16=90 untouched_exact=77342 mxfp4_experts_exact=73728 mtp_exact=2072 vision_exact=272 other_trunk_exact=1270
```

Compare generated shard SHA-256 digests against root [`../SHA256SUMS`](../SHA256SUMS).
