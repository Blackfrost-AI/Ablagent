# Reproduction Runbook — `nemochonk-nano-95b-a7b`

Verify this pack offline first:

```bash
python3 scripts/verify_package.py
```

## Path B — Zero-Fetch CPU Bake (~33s, Recommended)

Reuses the bundled `18.41 MB` FP64 direction bank (`sha256: 1ab1c22aeffe6243c577e0f90fce47ebd9732c22be28a08bd0f8b3cb2570678b`):

```bash
python3 DWM_RECIPE/scripts/bake_nano95b_dwm.py \
  --stock-dir /models/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir /models/Nano-95B-A7B-DERISKED \
  --bank-npz DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz \
  --s2-summary DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-directions-metadata.json \
  --receipt-out ./arm2_bake_receipt.json \
  --block-start 12 --block-end 37 \
  --alpha-routed 1.20 --alpha-shared 1.15 --alpha-wo 1.00 \
  --rank2-cos-thresh 0.25 --cap-dsa-pct 7.0 --cap-gdp-pct 7.5 \
  --arm-name arm2_option_b_balanced_derisk

python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --src /models/NemoChonk-Nano-95B-A7B-Preview \
  --dst /models/Nano-95B-A7B-DERISKED
```

Expected verify line:

```text
VERIFY_PASS: shards=4 total_keys=60861 edited_weights=68 pow2_qscales=27 mtp_exact=2081 vision_exact=276 mxfp4_experts_exact=57344 other_trunk_exact=1065
```

## Path A — From-Scratch S2 Capture (`1× NVIDIA B300`)

```bash
python3 DWM_RECIPE/scripts/capture_nano95b_directions.py \
  --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --corpus banks/v1_corpus_hard32.jsonl \
  --out-dir ./s2_out \
  --effort high
```

## Serving (`1× B300`, `TP=1`, `1M` Context, Native `L40` MTP)

See [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) and launch via `deployment-kit/launch_nano95b_b300_tp1.sh`, then probe with `python3 deployment-kit/verify_endpoint.py`.
