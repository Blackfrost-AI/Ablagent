# Reproduction Runbook — `nemochonk-flash-422b-dual-curvature-v2`

Reproduce `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked @ e1936a2c774cba32c810885f69ec6375879068ca` bit-for-bit directly from `mistralai/NemoChonk-Flash-422B-A24B-Preview @ 5941d164b2d55751022d52304750b9878eafac29`.

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Fetch Stock Prefill Bank & `B14..B49` Benign Hessians (`fetch_only`)

```bash
hf download Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked \
  DWM_RECIPE/direction-bank/nemochonk_flash422b_s2_hard32_directions.npz \
  DWM_RECIPE/direction-bank/curvature_hessians_b14_49.safetensors \
  --revision e1936a2c774cba32c810885f69ec6375879068ca \
  --local-dir ./work/hf_assets
# Verify SHA-256:
#   nemochonk_flash422b_s2_hard32_directions.npz == 7acc6d276f8d7120554350e819e44a6bdf70e8c137977c0f7991377abd797407
#   curvature_hessians_b14_49.safetensors        == bd6c66295baed0c4fff73ac264e8bcc5f38b146604833dcc22467ab9dff3216b
```

## 2. Bake & Audit All `77,432` Keys (`~2 min`, 1 GPU or CPU)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 DWM_RECIPE/scripts/bake_flash422b_v2_dual_curv_dwm.py \
  --stock-dir /models/NemoChonk-Flash-422B-A24B-Preview \
  --out-dir /models/NemoChonk-Flash-422B-A24B-Derisked \
  --stock-bank-npz ./work/hf_assets/DWM_RECIPE/direction-bank/nemochonk_flash422b_s2_hard32_directions.npz \
  --pivot-bank-npz assets/nemochonk_flash422b_v2_mid_think_pivot.npz \
  --s2-summary evidence/s2_capture_summary.json \
  --hess-safetensors ./work/hf_assets/DWM_RECIPE/direction-bank/curvature_hessians_b14_49.safetensors \
  --receipt-dir ./work/bake_receipts \
  --arm-name flash422b_v2_dual_curv_r2.0_b14_49 \
  --win-start 14 --win-end 49 \
  --rho 2.0 --alpha-routed 1.60 --alpha-shared 1.40 \
  --alpha-gdp-wo 1.00 --alpha-dsa-wo 0.90 \
  --cap-pct 7.0 --device cuda:0

OMP_NUM_THREADS=1 python3 DWM_RECIPE/scripts/verify_checkpoint_v2.py \
  --src /models/NemoChonk-Flash-422B-A24B-Preview \
  --dst /models/NemoChonk-Flash-422B-A24B-Derisked
```

Expected: `VERIFY_PASS: shards=13 total_keys=77432 edited_bf16=90 untouched_exact=77342 mxfp4_experts_exact=73728 mtp_exact=2072 vision_exact=272 other_trunk_exact=1270`.

## 3. Serve (`4× NVIDIA B300 TP=4` or `2× B300/B200 TP=2`, `1M` ctx)

```bash
MODEL_DIR=/models/NemoChonk-Flash-422B-A24B-Derisked \
  bash deployment-kit/launch_flash422b_b300_tp4.sh

python3 deployment-kit/verify_endpoint.py
```
