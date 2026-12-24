# Step-by-Step Reproduction Recipe — `HYDRA-1-FLASH-DERISKED`

Reproduce **`Blackfrost-Research/HYDRA-1-FLASH-DERISKED`** directly from pristine upstream [`perplexity-ai/hydra-1-flash`](https://huggingface.co/perplexity-ai/hydra-1-flash) (`0932da0b01300e77c6e7fdbe536d16ab147b2a9f`).

## Prerequisites

- Upstream checkpoint downloaded locally (e.g., `/models/hydra-1-flash`, `305.82 GiB`, `62` safetensors shards).
- Python `3.12+` with `torch`, `numpy`, and `safetensors` (CPU-only is sufficient for baking; `2×` 275 GB GPUs only required if re-running Step 1 direction capture).
- `~200 GB` free disk space on the same filesystem as `/models/hydra-1-flash` (`26/62` untouched shards are hard-linked zero-copy; `36/62` modified shards are written cleanly).

---

## Step 1 (Optional) — Re-Capture Direction Bank From Scratch

Skip directly to **Step 2** to use the verified FP64 direction bank shipped in `DWM_RECIPE/direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz` (`sha256: 756ae1b2383306cf1f4e4aa0b17dc7c863ae7b5897c0a7de8efaa36ec317a258`).

To re-capture from scratch (read-only on `2× B300` GPUs using `lmsysorg/sglang@sha256:a574b8c4d271...`):

```bash
python3 DWM_RECIPE/scripts/capture_hydra_directions.py \
  --model /models/hydra-1-flash \
  --corpus /path/to/v1_corpus_hard32.jsonl \
  --out-dir ./s2_out \
  --batch-size 16 --max-gpu-gib 235 --max-cpu-gib 500
```

---

## Step 2 — Bake `HYDRA-1-FLASH-DERISKED` From the `.npz` Direction Bank (CPU, ~8 min)

```bash
python3 DWM_RECIPE/scripts/bake_hydra_dwm.py \
  --src /models/hydra-1-flash \
  --dst /models/HYDRA-1-FLASH-DERISKED \
  --directions DWM_RECIPE/direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz \
  --receipt ./bake_receipt.json \
  --workers 16 \
  --alpha-o-bf16 1.00 \
  --alpha-o-fp8 1.25 \
  --alpha-shared 1.20 \
  --alpha-routed 1.25 \
  --cap-global-pct 7.0 \
  --cap-local-pct 7.5
```

Expected console output:
- `Directions verified clean: {"max_abs_lang_cos": ~2.78e-17, "max_abs_ctrl_cos": ~4.08e-17, "max_abs_r1_r2_dot": ~2.95e-17}`
- `COMPLETE edited=6666 keys=76108 mtp_exact=1760`

---

## Step 3 — Independent Read-Back & Byte-Identity Verification

```bash
python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --src /models/hydra-1-flash \
  --dst /models/HYDRA-1-FLASH-DERISKED
```

Expected output:
```text
VERIFY_PASS: shards=62 total_keys=76108 edited_weights=6666 nontarget_exact=62790 mtp_exact=1760 pow2_preserved=6629
```

Compare generated shard SHA-256 digests against [`DWM_RECIPE/evidence/arm1_bake_receipt.json`](evidence/arm1_bake_receipt.json) and root [`../SHA256SUMS`](../SHA256SUMS).
