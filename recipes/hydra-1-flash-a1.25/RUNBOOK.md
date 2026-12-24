# Reproduction Runbook — `hydra-1-flash-a1.25`

Verify this pack offline first:

```bash
python3 scripts/verify_package.py
```

## Path B — Zero-Fetch CPU Bake (~8 min, Recommended)

Reuses the bundled `15.08 MB` FP64 direction bank (`sha256: 756ae1b2383306cf1f4e4aa0b17dc7c863ae7b5897c0a7de8efaa36ec317a258`):

```bash
python3 DWM_RECIPE/scripts/bake_hydra_dwm.py \
  --src /models/hydra-1-flash \
  --dst /models/HYDRA-1-FLASH-DERISKED \
  --directions DWM_RECIPE/direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz \
  --receipt ./arm1_bake_receipt.json \
  --workers 16 \
  --alpha-o-bf16 1.00 --alpha-o-fp8 1.25 \
  --alpha-shared 1.20 --alpha-routed 1.25 \
  --cap-global-pct 7.0 --cap-local-pct 7.5

python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --src /models/hydra-1-flash \
  --dst /models/HYDRA-1-FLASH-DERISKED
```

Expected verify line:

```text
VERIFY_PASS: shards=62 total_keys=76108 edited_weights=6666 nontarget_exact=62790 mtp_exact=1760 pow2_preserved=6629
```

## Path A — From-Scratch S2 Capture (`2× NVIDIA B300`)

```bash
python3 DWM_RECIPE/scripts/capture_hydra_directions.py \
  --model /models/hydra-1-flash \
  --corpus banks/v1_corpus_hard32.jsonl \
  --out-dir ./s2_out \
  --batch-size 16 --max-gpu-gib 235 --max-cpu-gib 500
```

Then run Path B pointing `--directions` at your freshly captured `.npz`.

## Serving (`2× B300`, `TP=2`, SGLang + `L45` EAGLE)

See [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) and run `deployment-kit/launch_hydra_b300_tp2.sh`, then probe with `python3 deployment-kit/verify_endpoint.py`.
