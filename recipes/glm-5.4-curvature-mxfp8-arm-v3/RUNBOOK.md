# Reproduction Runbook — `glm-5.4-curvature-mxfp8-arm-v3`

Reproduce `Blackfrost-Research/GLM-5.4-DERISKED` (`Arm V3`: `12,384` native OCP MXFP8 matrices across `L30..L77`, `0` SFT) from pristine [`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4) (`cd20088dd857fdd2f08cf7a040e7d82a1133e32c`).

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Prerequisites

- Read-only local pull of `zai-org/GLM-5.4 @ cd20088dd857fdd2f08cf7a040e7d82a1133e32c` at `/models/GLM-5.4-Stock` (`282` shards, `780.24 GB`).
- `8× NVIDIA B300` (or `B200`) for parallel 8-GPU baking (~`183s` bake + independent `118,980`-key read-back verify), plus `~550 GB` free NVMe on the same filesystem (`102/282` untouched shards are hard-linked).
- Python `3.12+` with `torch`, `numpy`, `safetensors`, `transformers`.

## 2. Capture Calibration Pack, Dual-Cycle Dense Hessians & Per-Expert Diagonal Curvature

Multi-GB FP64 Hessians and `s2b` per-expert diagonal stats are `fetch_only` / recapturable:

```bash
python3 DWM_RECIPE/scripts/build_glm54_calib_pack.py \
  --model-dir /models/GLM-5.4-Stock \
  --out ./work/calib_pack.pt

python3 DWM_RECIPE/scripts/run_glm54_s2b_experts.py \
  --model-dir /models/GLM-5.4-Stock \
  --work-dir ./work
```

## 3. Bake & Audit All `118,980` Keys (`Arm V3`)

Using the bundled `28 MB` FP64 direction bank `assets/glm54_armV3_directions_fp64.npz` (`sha256: 1d3fb70c3e51a8e74d2e53297d415f766fe0e8fa5bcd6772a54c8ac27cc2f491`):

```bash
python3 DWM_RECIPE/scripts/bake_glm54_v2_routed.py \
  --stock-dir /models/GLM-5.4-Stock \
  --out-dir /models/GLM-5.4-DERISKED \
  --directions assets/glm54_armV3_directions_fp64.npz \
  --hess-dir ./work/hessians \
  --s2b-dir ./work/s2b \
  --receipt-out ./work/armV3_prod_bake_receipt.json \
  --arm-name Arm-V3-Curvature-Dense-Plus-Routed-Think-L30-77 \
  --layers 30-77 \
  --act-layers 46-53 \
  --alpha-act 1.0 \
  --dir-mode think \
  --alpha-loop 2.2 \
  --alpha-coda 2.7 \
  --alpha-dense-mult 1.0 \
  --rho 10.0 \
  --cap-pct 7.0 \
  --err-fb-rounds 3 \
  --scale-mode mse_opt \
  --n-gpus 8
```

Expected receipt verdict (compare against `evidence/armV3_prod_bake_receipt.json`):
- `verdict`: `BAKE_VERIFY_PASS`, `total_keys`: `118980`, `edited_tensors`: `12384` (`24768` keys incl. scales)
- `untouched_keys_verified`: `94212`, `mtp_exact`: `1569`, `visual_exact`: `347`, `loop_gate_exact`: `4`
- `total_shrunk_blocks`: `0`, `max_q_prot_leak`: `~6.72e-17`

## 4. Serve With Winning `EAGLE 5/1/6 + Block Verification` (`8× B300`, `TP=8`)

```bash
MODEL_DIR=/models/GLM-5.4-DERISKED \
  bash deployment-kit/launch_glm54_derisked_sglang_b300_tp8.sh

python3 deployment-kit/verify_endpoint.py \
  --base-url http://127.0.0.1:8000 \
  --model GLM-5.4-DERISKED
```
