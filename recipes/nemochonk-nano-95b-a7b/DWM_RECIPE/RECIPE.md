# Step-by-Step Reproduction Recipe — `Nano-95B-A7B-DERISKED`

Reproduce **`Blackfrost-Research/Nano-95B-A7B-DERISKED`** directly from pristine upstream [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`9cd610c3f4de49ebdaed5ca745acee74757713d6`).

## Prerequisites

- Upstream checkpoint downloaded locally (e.g., `/models/NemoChonk-Nano-95B-A7B-Preview`, `58.98 GiB`, `4` consolidated safetensors shards).
- Python `3.12+` with `torch`, `numpy`, and `safetensors` (CPU-only is sufficient for baking; `1×` 275 GB GPU or `2×` 141 GB GPUs only needed if re-running Step 1 direction capture).
- `~60 GB` free disk space on the same filesystem (`consolidated-00004-of-00004.safetensors` is hard-linked zero-copy; shards `1–3` are written cleanly in `~33s`).

---

## Step 1 (Optional) — Re-Capture Direction Bank From Scratch

Skip directly to **Step 2** to use the verified FP64 direction bank shipped in `DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz` (`sha256: 1ab1c22aeffe6243c577e0f90fce47ebd9732c22be28a08bd0f8b3cb2570678b`).

To re-capture from scratch (read-only on `1× B300` GPU using Mistral's vLLM fork environment):

```bash
python3 DWM_RECIPE/scripts/capture_nano95b_directions.py \
  --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --corpus /path/to/v1_corpus_hard32.jsonl \
  --out-dir ./s2_out \
  --effort high
```

---

## Step 2 — Bake `Nano-95B-A7B-DERISKED` From the `.npz` Direction Bank (CPU, ~33s)

```bash
python3 DWM_RECIPE/scripts/bake_nano95b_dwm.py \
  --stock-dir /models/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir /models/Nano-95B-A7B-DERISKED \
  --bank-npz DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz \
  --s2-summary DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-directions-metadata.json \
  --receipt-out ./arm2_bake_receipt.json \
  --block-start 12 --block-end 37 \
  --alpha-routed 1.20 \
  --alpha-shared 1.15 \
  --alpha-wo 1.00 \
  --rank2-cos-thresh 0.25 \
  --cap-dsa-pct 7.0 \
  --cap-gdp-pct 7.5 \
  --arm-name arm2_option_b_balanced_derisk
```

Expected console output:
- `BAKE & VERIFY PASS in ~33s!`
- `total_keys: 60861`, `edited_weights_verified: 68`, `qscales_pow2_verified: 27`, `mtp_keys_byte_identical: 2081`, `vision_keys_byte_identical: 276`, `mxfp4_expert_keys_byte_identical: 57344`, `other_trunk_keys_byte_identical: 1065`, `status: PASS`.

---

## Step 3 — Independent Read-Back & Byte-Identity Verification

```bash
python3 DWM_RECIPE/scripts/verify_checkpoint.py \
  --src /models/NemoChonk-Nano-95B-A7B-Preview \
  --dst /models/Nano-95B-A7B-DERISKED
```

Expected output:

```text
VERIFY_PASS: shards=4 total_keys=60861 edited_weights=68 pow2_qscales=27 mtp_exact=2081 vision_exact=276 mxfp4_experts_exact=57344 other_trunk_exact=1065
```

Compare generated shard SHA-256 digests against root [`../SHA256SUMS`](../SHA256SUMS).
