# Reproduction Runbook — `muse-glimmer-1.5-30b-curvature`

Verify this pack offline first:

```bash
python3 scripts/verify_package.py
```

## Rebuild the BF16 Curvature-Weighted DWM Master From Apache-2.0 Base

Because the `59.27 MB` direction bank (`muse15_s2_hard32_directions.npz`,
`sha256:0cace5292df296a3598a0df5210fb64bea2a79b69c45c41c2f23bb802f9fe8a4`)
exceeds the `25 MB` git vendoring convention, run Step 1 to regenerate it on
`1× B300` (see `assets/direction-bank.asset.json`).

### 1. S2 Direction Capture (`hard32`, Gemma `1+w` Sandwich Post-Norm Contract)

```bash
python3 DWM_RECIPE/scripts/s2_capture_muse15.py \
  --model /models/Muse-Glimmer-1.5-30B \
  --corpus banks/v1_corpus_hard32.jsonl \
  --out-dir ./s2_out
```

### 2. FP64 Benign Input Hessian Capture (`262,144` Zero-Eval-Overlap Tokens)

```bash
python3 DWM_RECIPE/scripts/capture_dwm_hessians.py \
  --stock-dir /models/Muse-Glimmer-1.5-30B \
  --out-dir ./hessians \
  --l-start 13 --l-end 47 --device cuda:0
```

### 3. Curvature-Weighted FP64 Bake (`L13–L47`, `α = 2.0`, `ρ = 10.0`, `70` Matrices)

```bash
PYTHONPATH=DWM_RECIPE/scripts \
python3 DWM_RECIPE/scripts/bake_muse15_dwm.py \
  --stock-dir /models/Muse-Glimmer-1.5-30B \
  --bank ./s2_out/muse15_s2_hard32_directions.npz \
  --hess-dir ./hessians \
  --out-dir /models/Muse-Glimmer-1.5-30B-DERISKED \
  --receipt ./dwm_bake_receipt.json \
  --l-start 13 --l-end 47 \
  --alpha-attn 2.0 --alpha-mlp 2.0 --rho 10.0 \
  --cap-global 7.0 --cap-local 7.5 --device cuda:0
```

### 4. Byte-Exact Read-Back Verification

```bash
python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --stock-dir /models/Muse-Glimmer-1.5-30B \
  --derisked-dir /models/Muse-Glimmer-1.5-30B-DERISKED
```

Expected verify verdict (`dwm_verify_receipt.json`): `VERIFY_PASS` (`1,436` total keys, `70` edited, `1,366` untouched byte-exact, `809` vision exact, `409` norm exact, `0` NaN/Inf).

## Serving Public Quantized Releases (`T* = 0.9` + `DFlash-2`)

See [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) to serve `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4` (`@ 19405e396fc3`) or `-FP8` (`@ 1dced06d6db7`) via SGLang + `DFlash-2`, and probe with:

```bash
python3 deployment-kit/verify_endpoint.py --model Muse-Glimmer-1.5-30B-DERISKED-NVFP4 --temperature 0.9
```
