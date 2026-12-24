# Reproduction Runbook — `deepseek-v4.1-flash-1214-curvature-v2`

Reproduce pure Curvature-Weighted DWM v2 (`Arm F`: `24` FP8 `wo_b`, `L14..L37`, `ρ=15.0`, `α=5.2`, `0` SFT) on pristine [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f477ea07125394e8be834696f6f9b13cfe`).

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Prerequisites

- Local read-only copy of `deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe` at `/models/DeepSeek-V4.1-Flash-1214-Stock` (`48` shards, `510.30 GB`).
- `torch`, `numpy`, `safetensors`, `transformers` on Python `3.12+`.
- `1×` CUDA GPU (`>= 16 GB`) for fast FP64 Cholesky solves (or `--device cpu`), plus `~270 GB` free NVMe on the same filesystem (`24/48` untouched shards are hard-linked zero-copy).

## 2. Capture Calibration Pack & Benign Input Hessians (`262,144` Tokens)

Multi-GB FP64 input Hessians are listed as `fetch_only` / recapturable (not committed to git). To rebuild them from zero-eval-overlap corpora:

```bash
python3 DWM_RECIPE/scripts/build_dsv41_calib_pack.py \
  --model-dir /models/DeepSeek-V4.1-Flash-1214-Stock \
  --out ./work/input/dsv41_calib_pack_v1.pt

python3 DWM_RECIPE/scripts/run_dsv41_s2_and_pareto.py \
  --model-dir /models/DeepSeek-V4.1-Flash-1214-Stock \
  --work-dir ./work
```

Verify calibration/validation SHA-256 digests match `evidence/hessian_capture_receipt.json` (`cal: 8b09b585...`, `val: 5285b5c0...`).

## 3. Bake & Independently Audit All `96,085` Keys (`Arm F`)

Using the bundled `13 MB` FP64 direction bank `assets/dsv41_v2_ctrlmm_bank_fp64.npz` (`sha256: 2cba224b80265fa50b53dd8e83aae8367bc633c154b70fe04748fddf6a34cb9c`) and captured `./work/hessians`:

```bash
python3 DWM_RECIPE/scripts/bake_dsv41_curvature_dwm.py \
  --stock-dir /models/DeepSeek-V4.1-Flash-1214-Stock \
  --out-dir /models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  --bank-npz assets/dsv41_v2_ctrlmm_bank_fp64.npz \
  --hess-dir ./work/hessians \
  --receipt-dir ./work/receipts \
  --arm-name curv_1w_pl_r15_a5.2_L14_37 \
  --dir-mode per_layer \
  --dir-key clean_ffn_input \
  --win-start 14 --win-end 37 \
  --rho 15.0 \
  --alpha-wo-b 5.2 \
  --alpha-shexp-w2 0.0 \
  --cap-pct 14.0 \
  --norm-restore none \
  --device cuda:0
```

Expected receipt verdict (compare against `evidence/armF_bake_verify_receipt.json`):
- `status`: `BAKE_AND_VERIFY_96085_PASS`
- `edited_weight_matrices`: `24` (`48` keys incl. scales), `touched_shards`: `24`, `hardlinked_shards`: `24`
- `untouched_keys_byte_exact`: `96037`, `untouched_mismatches`: `0`, `shrunk_scale_blocks`: `0`
- `max_prot_leak`: `~3.72e-17` (`< 1e-12`), `med_benign_energy_ratio`: `~0.42851`

## 4. Serve & Verify Endpoint (`4× NVIDIA B300`, SGLang `TP=4`)

```bash
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  bash deployment-kit/launch_dsv41_1214_sglang_b300_tp4.sh

python3 deployment-kit/verify_endpoint.py \
  --base-url http://127.0.0.1:8000 \
  --model DeepSeek-V4.1-Flash-1214-Derisked
```
