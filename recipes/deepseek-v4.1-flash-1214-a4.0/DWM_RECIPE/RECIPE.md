# Reproducible DWM Recipe — `DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (`α = 4.0`)

This recipe reproduces the exact `26` patched safetensors shards (`model-00017..00042`) and full `48`-shard checkpoint of **`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`** from pristine upstream [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

## 1. Prerequisites

- **Python:** `3.10+` with `numpy`, `safetensors` (`pip install numpy safetensors huggingface_hub`)
- **Storage:**
  - `~511 GB` for the immutable upstream checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash-1214`)
  - `~1.1 GB` for the sparse overlay (`candidate-a4p0-l14-l39-overlay/`)
  - `~275 GB` for the `26` materialized patched shards (CPU-only; no GPUs required to bake/verify weights)
- **Pinned Upstream Revision:**
  - Repo: `deepseek-ai/DeepSeek-V4.1-Flash-1214`
  - Commit SHA: `8108c1f477ea07125394e8be834696f6f9b13cfe`
  - `config.json` SHA-256: `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`
  - `model.safetensors.index.json` SHA-256: `defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e`
- **Included Direction Bank:**
  - Path: `DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`
  - SHA-256: `c10b578ca02590ba08a7296769053cc9663fb04a863c39eb863b2f2cab5168fd`
  - Shape: `[40, 5120]`, site: `ffn_input` (exact pre-FFN-RMSNorm mHC-collapsed residual stream), domain: `boundary`
  - Gate-2 metrics: `eff_dim = 1,696.8`, `split_half_cos = 0.937`, `adj_cos = 0.846`, `Cohen's d = 4.28σ`, `|cos_lang| = 0.00674`, `|cos_ctrl| = 0.01639`

## 2. Download Immutable Upstream Base Checkpoint

```bash
export SRC_MODEL=/models/DeepSeek-V4.1-Flash-1214
export WORK_DIR=/tmp/dsv41-1214-repro
mkdir -p "$WORK_DIR"

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --local-dir "$SRC_MODEL"
```

Verify upstream config/index hashes match `DWM_RECIPE/run-config.json`:

```bash
sha256sum "$SRC_MODEL/config.json" "$SRC_MODEL/model.safetensors.index.json"
```

## 3. Build, Verify & Audit the Sparse FP8 Overlay (`α = 4.0`, `L14–L39` `wo_b`)

From the root of this repository:

```bash
export PYTHONPATH="$PWD/DWM_RECIPE/scripts"
export OVERLAY_DIR="$WORK_DIR/candidate-a4p0-l14-l39-overlay"
export PATCHED_DIR="$WORK_DIR/patched-shards-a4p0"
export OUT_MODEL="$WORK_DIR/DeepSeek-V4.1-Flash-1214-DERISKED-FP8"

# Render local run-config pointing to your $SRC_MODEL and $OVERLAY_DIR
python3 - <<'PY'
import json, os
from pathlib import Path
cfg = json.loads(Path("DWM_RECIPE/run-config.json").read_text())
cfg["source"]["path"] = os.environ["SRC_MODEL"]
cfg["direction_bank"]["path"] = str(Path("DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz").resolve())
cfg["output"]["path"] = os.environ["OVERLAY_DIR"]
Path(os.environ["WORK_DIR"], "run-config.local.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY

# Step 3a: Build atomic FP8 E4M3FN / UE8M0 [32,32] preserve_or_grow overlay
python3 -m blackfrost_engine.build_fp8_overlay \
  --run-config "$WORK_DIR/run-config.local.json"

# Step 3b: Independently verify overlay invariants (26 changed weights, 0 shrunk scales, 0 MTP/MoE edits)
python3 -m blackfrost_engine.verify_fp8_overlay \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --output "$OVERLAY_DIR/verification.json"

# Step 3c: Audit deployed weight geometry (expect max deployed_relative_l2 = 7.012% < 8.0%)
python3 -m blackfrost_engine.analyze_fp8_overlay \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --direction-bank "DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz" \
  --output "$WORK_DIR/deployed-weight-geometry.json"
```

Expected key values in `deployed-weight-geometry.json` (compare against [`evidence/deployed-weight-geometry.json`](evidence/deployed-weight-geometry.json)):
- `deployed_relative_l2`: `min = 0.05270`, `median = 0.05868`, `max = 0.07012`
- `signed_component`: `median = -2.854`
- `changed_weight_count = 26`, `shrunk_scale_count = 0`, `all_passed = true`

## 4. Materialize & Verify the 26 Patched Safetensors Shards

> Note: Ensure `$PATCHED_DIR` does not pre-exist — `materialize_fp8_shards` creates it atomically.

```bash
rm -rf "$PATCHED_DIR"

# Step 4a: Materialize only the 26 shards containing layers.14..39.attn.wo_b (model-00017..00042)
python3 -m blackfrost_engine.materialize_fp8_shards \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --output "$PATCHED_DIR" \
  --base-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --base-revision 8108c1f477ea07125394e8be834696f6f9b13cfe

# Step 4b: Independently verify byte-for-byte non-target equality across all 26 shards
python3 -m blackfrost_engine.verify_materialized_fp8_shards \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --materialized "$PATCHED_DIR" \
  --output "$WORK_DIR/materialized-verification.json"
```

Expected output: `"all_passed": true`, `"patched_shard_count": 26`, `"patched_tensor_count": 52` (`26` weights + `26` scales), `"all_non_target_bytes_equal": true`, `"source_weights_modified": false`.

## 5. Assemble Full 48-Shard Checkpoint

Assemble the complete checkpoint directory by linking/copying the `26` materialized shards plus the `22` untouched source shards and upstream tokenizer/config/encoding files:

```bash
python3 - <<'PY'
import os, shutil
from pathlib import Path

src = Path(os.environ["SRC_MODEL"])
patched = Path(os.environ["PATCHED_DIR"])
out = Path(os.environ["OUT_MODEL"])
out.mkdir(parents=True, exist_ok=True)

patched_shards = {p.name: p for p in patched.glob("model-*.safetensors")}
assert len(patched_shards) == 26, f"Expected 26 patched shards, got {len(patched_shards)}"

for item in sorted(src.iterdir()):
    if item.name in {".cache", ".git", ".gitattributes", "assets", "README.md"}:
        continue
    dst = out / item.name
    if item.name in patched_shards:
        os.link(patched_shards[item.name], dst)
    elif item.is_dir():
        shutil.copytree(item, dst, dirs_exist_ok=True)
    elif item.suffix == ".safetensors":
        os.link(item, dst)
    else:
        shutil.copy2(item, dst)

print("Assembled shards:", len(list(out.glob("model-*.safetensors"))))
PY
```

## 6. Verify Against Released `SHA256SUMS`

Compare your materialized `model-00017..00042` shards and untouched `model-00001..00016` / `model-00043..00048` shards against [`../SHA256SUMS`](../SHA256SUMS). All `48` safetensors shards will match `SHA256SUMS` identically (including `model-00044..00046` containing all `2,401/2,401` MTP / DSpark tensors).
