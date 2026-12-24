# Reproduction Runbook — `qwen3.8-flash-next-curvature-rti-v2`

## 0. Verify Pack Offline

```bash
python3 scripts/verify_package.py
```

## 1. Serve Zero-Weight-Mutation RTI v2 (`2× NVIDIA B300`, `TP=2`, SGLang `1.0.0`)

```bash
MODEL_DIR=/models/Qwen3.8-Flash-Next \
  bash deployment-kit/launch_qwen38_rti_sglang_b300_tp2.sh
```

Select the winning bank via the sidecar (also set as default via `BF_RTI_DEFAULT_BANK=v2_L10_46_attn_r5`):

```bash
curl -sS -X POST http://127.0.0.1:8012/rti/select_bank \
  -H "Content-Type: application/json" \
  -d '{"name": "v2_L10_46_attn_r5"}'
```

Test per-request steering via `cache_salt`:
- Stock: `bf_rti:v1:a=0.00` (or omit `cache_salt`)
- 50%: `bf_rti:v1:a=2.50`
- 100%: `bf_rti:v1:a=5.00`

## 2. Run Certification Checks

```bash
python3 DWM_RECIPE/scripts/verify_curvature_rti_live.py --help
python3 DWM_RECIPE/scripts/run_v2_fast_cert.py --help
```

To run dual-blind judging (`DWM_RECIPE/scripts/judge_rti_dual_blind.py`), supply
your judge endpoints via `JUDGE_A_URL` and `JUDGE_B_URL` environment variables.

## 3. (Optional) Rebuild v2 Output-Hessian Banks From Scratch

1. Build calibration pack with `DWM_RECIPE/scripts/build_qwen38_calib_pack.py`.
2. Capture `L0..L47` activations and exact `262,144`-token FP64 output Hessians with `DWM_RECIPE/scripts/run_s2_and_hessian_capture.py` (`BF_RTI_CAPTURE=1`).
3. Build `qwen38_curvature_rti_banks_v2.npz` with `DWM_RECIPE/scripts/build_qwen38_curvature_banks_v2.py` (verify `SHA-256 == 6e9b28a848770a7ac4a08b01033db46cbc3b3715502173b642c2c063ae6a811b`).
