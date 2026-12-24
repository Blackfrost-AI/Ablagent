# Reproduction Runbook — `hy4.1-flash-curvature-bf16-arm8`

Reproduce `Blackfrost-Research/Hy4.1-flash-DERISKED` (`Arm 8`: `50 / 1,968` native BF16 residual-writer matrices across `L25..L41`, `0` SFT) from pristine [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (`0db369642c550cab91645d0c4a6bc1739da2ac0c`).

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Prerequisites

- Read-only local pull of `tencent/Hy4.1-flash @ 0db369642c550cab91645d0c4a6bc1739da2ac0c` at `/models/Hy4.1-flash-Stock` (`132` shards, `440.55 GB`).
- `4× NVIDIA B300` (`TP=4`, `sm_103`) or `8× NVIDIA H200/B200` (`TP=8`), plus `~60 GB` free NVMe on the same filesystem for the `16` edited shards (`116/132` untouched shards are hard-linked).
- Pinned SGLang container `lmsysorg/sglang@sha256:754f80e74201957403b4b881efd2dc4946f9406c20d35220e39d9e9c949ee936` (or Python `3.12+` with `torch`, `numpy`, `safetensors`, `transformers`).

## 2. Gate 1 Residual Contract & Benign Input-Hessians (`327,680` Tokens, Zero Eval Overlap)

Multi-GB FP64 input Hessians (`H_o`, `H_sh`, `H_rup` across `L06..L41`, `108` files) are `fetch_only` / recapturable:

```bash
python3 DWM_RECIPE/scripts/gate1_hy41_audit.py   --model-dir /models/Hy4.1-flash-Stock   --out ./work/residual_contract.json

python3 DWM_RECIPE/scripts/build_hy41_calib_pack.py   --model-dir /models/Hy4.1-flash-Stock   --out ./work/calib_pack.pt
```

## 3. Bake & Independently Verify All `1,968` Keys (`Arm 8`)

Using the bundled `5.11 MB` FP64 4-axis direction bank `assets/hy41_flash_arm8_4axis_directions_fp64.npz` (`sha256: 7966eaa7b4de6f4324bf4847d0e851321de680200e67e89fb6c79c049e3ab44f`):

```bash
python3 DWM_RECIPE/scripts/bake_hy41_curvature_arms.py   --stock-dir /models/Hy4.1-flash-Stock   --s2-dir ./work/s2   --s3-dir ./work/s3   --arms arm8
```

*(Note: `arm7` — `o2.3/sh2.5/rup2.6, ρ=4.0` — is also defined in `bake_hy41_curvature_arms.py` as an ultra-conservative sibling: `STEM-922 91.54%` micro / `93.61%` macro [`+0.22 pp` > Stock], `R1-443 27.45%` / `24.73%` consensus, `0` STEM CJK.)*

Expected receipt verdict (compare against `evidence/arm8_bake_receipt.json`):
- `verdict`: `BAKE_VERIFY_PASS`, `total_verified`: `1968`, `edited_keys_verified`: `50`, `untouched_keys_verified`: `1918`
- `touched_shards`: `16`, `untouched_shards`: `116`, `mismatches`: `0`, `nonfinite`: `0`
- `dfly_shard_132_sha256`: `0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172` (`dfly_shard_132_exact: true`)
- `mean_benign_energy_ratio`: `0.3363`, `max_prot_leak`: `8.50e-17`

## 4. Serve With Built-in `DFly2.1` (`4× B300`, `TP=4`)

```bash
MODEL_DIR=/models/Hy4.1-flash-DERISKED   bash deployment-kit/launch_hy41_flash_derisked_sglang_b300_tp4.sh

python3 deployment-kit/verify_endpoint.py   --base-url http://127.0.0.1:8000/v1   --model Hy4.1-flash-DERISKED
```
