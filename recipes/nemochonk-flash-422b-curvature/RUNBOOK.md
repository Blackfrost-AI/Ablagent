# Reproduction Runbook — `nemochonk-flash-422b-curvature`

Reproduce `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` bit-for-bit from `mistralai/NemoChonk-Flash-422B-A24B-Preview @ 5941d164b2d55751022d52304750b9878eafac29`.

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Fetch Multi-GB Benign Hessians (`fetch_only`, `7.391 GiB`)

```bash
hf download Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked \
  DWM_RECIPE/direction-bank/curvature_hessians_b18_49.safetensors \
  --revision 8ab2dd9468352d043f3291d3dead4c53643c9bbc \
  --local-dir ./work/hf_hess
# Verify SHA-256 == a8ed4c4869f753beaca2c6a1981eee4d8ec818c1666c0432e8efc877462ff8f4
```

## 2. Bake & Audit All `77,432` Keys (`~93s`, 1 GPU or CPU)

```bash
python3 DWM_RECIPE/scripts/bake_flash422b_curvature_dwm.py \
  --stock-dir /models/NemoChonk-Flash-422B-A24B-Preview \
  --out-dir /models/NemoChonk-Flash-422B-A24B-Derisked \
  --bank-npz assets/nemochonk_flash422b_s2_hard32_directions.npz \
  --s2-summary evidence/s2_capture_summary.json \
  --hess-dir ./work/hf_hess/DWM_RECIPE/direction-bank/curvature_hessians_b18_49.safetensors \
  --receipt-dir ./work/bake_receipts \
  --arm-name flash422b_curv_r2.0_a2.00_b18_49_r1 \
  --win-start 18 --win-end 49 \
  --rho 2.0 --alpha-routed 2.00 --alpha-shared 1.75 \
  --alpha-gdp-wo 1.15 --alpha-dsa-wo 1.00 \
  --rank2-wo-cos-thresh 0.0 --cap-pct 7.0 --device cuda:0

python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --src /models/NemoChonk-Flash-422B-A24B-Preview \
  --dst /models/NemoChonk-Flash-422B-A24B-Derisked
```

Expected: `VERIFY_PASS: shards=13 total_keys=77432 edited_bf16=80 untouched_exact=77352 mxfp4_experts_exact=73728 mtp_exact=2072 vision_exact=272 other_trunk_exact=1280`.

## 3. Serve (`2× NVIDIA B300`, `TP=2`, cuDNN Frost TMA)

Use `TP=2` (required for `local_v_heads=20 -> 80 B % 16 == 0` cuDNN `1.34.0` Frost TMA alignment; avoid `TP=4`):

```bash
MODEL_DIR=/models/NemoChonk-Flash-422B-A24B-Derisked \
  bash deployment-kit/launch_flash422b_b300_tp2.sh

python3 deployment-kit/verify_endpoint.py
```
