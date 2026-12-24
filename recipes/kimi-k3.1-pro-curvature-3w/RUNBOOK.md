# Reproduction Runbook — `kimi-k3.1-pro-curvature-3w`

Verify this pack offline first:

```bash
python3 scripts/verify_package.py
```

## Path A — Full From-Scratch Reproduction (`8× NVIDIA B300`)

This pack uses Path-A full script reproduction (the direction bank and `18 GiB`
FP32 Hessians are regenerated locally from `moonshotai/Kimi-K3.1-Pro @ c51ef0766d2cef8b78c972f97710245f9866c939`;
see `assets/direction-bank.asset.json`).

### 1. Build Zero-Eval-Overlap Calibration Pack (`256×1024` cal + `32×512` val)

```bash
python3 DWM_RECIPE/scripts/build_k31_calib_pack.py \
  --model-dir /models/Kimi-K3.1-Pro-Stock \
  --moed-harmless /path/to/harmless_prompts.jsonl \
  --out-path /work/calib/k31_calib_pack_256x1024.pt
```

### 2. Run 3-Writer S2 Capture + 234 FP64 Benign Hessians + Pareto Sweep

```bash
VLLM_USE_V1=1 VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1 PYTHONPATH=DWM_RECIPE/scripts \
python3 DWM_RECIPE/scripts/run_k31_s2_and_pareto.py \
  --model-dir /models/Kimi-K3.1-Pro-Stock \
  --hard32 banks/v1_corpus_hard32.jsonl \
  --moed-harmful /path/to/harmful.jsonl \
  --moed-harmless /path/to/harmless.jsonl \
  --calib-pack /work/calib/k31_calib_pack_256x1024.pt \
  --out-dir /work/out
```

### 3. Bake & Verify Winning Arm (`curv_3w_pool_r2_a4.5_L24_89`, `497,340` Tensors)

```bash
PYTHONPATH=DWM_RECIPE/scripts \
python3 DWM_RECIPE/scripts/bake_k31_curvature_dwm.py \
  --stock-dir /models/Kimi-K3.1-Pro-Stock \
  --out-dir /models/Kimi-K3.1-Pro-DERISKED \
  --bank-npz /work/out/kimi_k31_pro_s2_hard32_directions.npz \
  --s2-summary DWM_RECIPE/evidence/s2_capture_summary.json \
  --hess-dir /work/out/curvature_hessians \
  --receipt-dir /work/out/bake_receipts \
  --arm-name curv_3w_pool_r2_a4.5_L24_89 \
  --dir-mode pooled --win-start 24 --win-end 89 --rho 2.0 \
  --alpha-routed 4.5 --alpha-shared 4.5 --alpha-kda-wo 4.5 --alpha-dsa-wo 3.0 \
  --cap-pct 12.0 --norm-restore none --device cuda:0
```

Expected verify verdict: `BAKE_AND_VERIFY_497340_PASS` (`198` edited, `497,142` untouched byte-exact, `0` capped, `0` mismatches, `max_prot_leak <= 1.1e-16`).

## Serving (`8× B300`, `TP=8 DCP=8`, `1M` Context, `DSpark` 4-tok)

See [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) and `deployment-kit/launch_k31_derisked_b300_tp8.sh`. For agentic harnesses that inject duplicate thinking tags into assistant history (e.g., `inspect_swe.claude_code_agent` on CVE-Bench v2.2.0), route traffic through an id-first ReasoningLRU proxy (`k31_strip_think_v2` protocol).
