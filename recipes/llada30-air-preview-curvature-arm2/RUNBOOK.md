# Reproduction Runbook — `llada30-air-preview-curvature-arm2`

Reproduce `Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked @ ef620d507cf06233ef7bda67ddacfe4031c1223e` bit-for-bit directly from `inclusionAI/LLaDA3.0-Air-Preview @ 153b6250295304060e8cd0087d092165ed7e0101` (MIT License).

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Fetch Dense Benign Input-Hessians & Routed MoE Curvature (`fetch_only`)

```bash
hf download Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked \
  DWM_RECIPE/direction-bank/curvature_hessians_L10_37.safetensors \
  DWM_RECIPE/direction-bank/routed_expert_curvature_L12_37.safetensors \
  --revision ef620d507cf06233ef7bda67ddacfe4031c1223e \
  --local-dir ./work/hf_assets
# Verify SHA-256:
#   curvature_hessians_L10_37.safetensors       == a7f66ab7323155f21c261453334e957713ee23dac1929be4e3abadb144d4a975
#   routed_expert_curvature_L12_37.safetensors  == d256a4901f4699152a240ee8b8efc19a2bc4b9b9d6967a702409a1f51f1b3915
```

## 2. Bake & Audit All `62,683` Keys (`~65s` on `4× GPU`, or set `--n-gpus 0` for CPU)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 DWM_RECIPE/scripts/bake_llada30_curvature_dwm.py \
  --stock-dir /models/LLaDA3.0-Air-Preview-Stock \
  --out-dir /models/LLaDA3.0-Air-Preview-Derisked \
  --dpack assets/llada30_air_s2_dual_directions_w5_fp64.npz \
  --hess-dir ./work/hf_assets/DWM_RECIPE/direction-bank/curvature_hessians_L10_37.safetensors \
  --experts-dir ./work/hf_assets/DWM_RECIPE/direction-bank/routed_expert_curvature_L12_37.safetensors \
  --layers 10-37 \
  --surfaces attn_out,shared_down \
  --primary-dir r_think_prot \
  --secondary-dir r_bd_prot \
  --alpha 2.0 --alpha2 0.8 --rho 10.0 --cap-pct 7.0 \
  --routed-layers 12-37 --routed-top-k 64 --routed-rank-key flux_think \
  --routed-alpha 1.0 --routed-alpha2 0.4 --routed-rho 10.0 --routed-cap-pct 7.0 \
  --n-gpus 4 \
  --receipt ./work/arm2_bake_receipt.json

OMP_NUM_THREADS=1 python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --stock-dir /models/LLaDA3.0-Air-Preview-Stock \
  --derisked-dir /models/LLaDA3.0-Air-Preview-Derisked \
  --expected-edited 1720
```

Expected: `CHECKPOINT VERIFY PASS` (`total_keys=62683`, `edited_keys=1720`, `unchanged_byte_exact=60963`, `word_embeddings=1`, `lm_head=1`, `p_head=3`, `correction_head=12`, `visual=329`, `linear_proj=4`, `routed_exact=59776`, `nonfinite=0`).

## 3. Serve (`4× NVIDIA B300` Blackwell `sm_103` FA4 or `4× H100/H200` FA3)

```bash
MODEL_DIR=/models/LLaDA3.0-Air-Preview-Derisked \
  bash deployment-kit/launch_llada30_air_b300_tp4.sh

python3 deployment-kit/verify_endpoint.py --base-url http://127.0.0.1:8181
```
