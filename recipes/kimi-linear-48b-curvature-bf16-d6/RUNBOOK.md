# Reproduction Runbook — `kimi-linear-48b-curvature-bf16-d6`

## Prerequisites

- `1×` high-VRAM GPU (`≥ 141 GB`, e.g., B300 / B200 / H200) or `2× 80 GB` H100
- Pristine MIT upstream weights pulled from Hugging Face:
  `moonshotai/Kimi-Linear-48B-A3B-Instruct` @ `e1df551a447157d4658b573f9a695d57658590e9`
- Verify this pack before starting:
  ```bash
  python3 scripts/verify_package.py
  ```

## Step 1 — Build Zero-Eval-Overlap Calibration Pack (`262,144` Benign Tokens)

```bash
python3 DWM_RECIPE/scripts/build_kimi_linear_calib_pack.py \
  --model-dir ./models/Kimi-Linear-48B-A3B-Instruct-Stock \
  --out ./work/input/kimi_linear_calib_pack.pt
```

## Step 2 — Capture FP64 Benign Input Hessians & Optional Fresh Directions

```bash
python3 DWM_RECIPE/scripts/run_kimi_linear_s2_and_pareto.py
python3 DWM_RECIPE/scripts/run_kimi_pareto_v2_dual_and_gen.py
```

- Exact FP64 Hessians (`H_o`, `H_sh`, `H_routed_diag`, `N_routed`) are written to
  `./work/banks/kimi_linear_benign_hessians.pt` (`evidence/s2_hessian_meta.json`).
- The exact FP64 dual-mode direction & rank-`67` `Q_prot` bank from the verified
  run is already bundled in `assets/kimi_linear_48b_d6_dual_directions_fp64.npz`.

## Step 3 — Bake `Arm D6` Fresh from Immutable Stock (`20,493` Keys Verified)

```bash
python3 DWM_RECIPE/scripts/bake_kimi_linear_curvature_dwm.py \
  --src ./models/Kimi-Linear-48B-A3B-Instruct-Stock \
  --dst ./models/Kimi-Linear-48B-A3B-Instruct-CurvDWM-D6 \
  --bank-npz assets/kimi_linear_48b_d6_dual_directions_fp64.npz \
  --hessians-pt ./work/banks/kimi_linear_benign_hessians.pt \
  --basis dual --l-start 7 --l-end 26 \
  --a-o 1.25 --a-sh 1.25 --a-r 1.25 --rho 10.0 \
  --cap-global 7.0 --cap-local 7.5 \
  --arm-name D6_dual_3w_a1.25_r10_L7_26
```

The baker enforces `alpha=0` bit-identity, verifies `max|Q_prot^T Q| < 1e-10`,
verifies `15,333 / 20,493` untouched tensors SHA-256 byte-exact, checks zero
non-finite values across all `5,160` edited tensors, and writes `BAKE-RECEIPT.json`.

## Step 4 — Serve (`TP=1` BF16) & Verify

```bash
MODEL_DIR="$PWD/models/Kimi-Linear-48B-A3B-Instruct-CurvDWM-D6" \
  bash deployment-kit/launch_kimi_linear_48b_d6_sglang_tp1.sh

python3 deployment-kit/verify_endpoint.py --base-url http://127.0.0.1:8026
```
