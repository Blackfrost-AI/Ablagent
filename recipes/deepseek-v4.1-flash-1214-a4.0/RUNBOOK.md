# Reproduction Runbook — `DeepSeek-V4.1-Flash-1214` Native FP8 DWM (`α = 4.0`)

This runbook reproduces the exact **`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`**
(`@ aa4197369d1c97db667bf5ae2f0cdd40b8489311`, `L14–L39` `attn.wo_b`, `α = 4.0`,
`passes = 1`, `norm_restore = row`, zero SFT) checkpoint from unmodified upstream
`deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe`
(MIT, public/ungated).

---

## 0. Hardware & Software Prerequisites

| Stage | Minimum Hardware | Runtime | Notes / Measured Timing |
|---|---|---|---|
| **S0 Pull & Verify** | `>= 820 GB` fast NVMe (`511 GB` stock + `~1.1 GB` overlay + `~275 GB` 26 patched shards) | `huggingface_hub` (`hf download`) | Keep `$SRC_MODEL` strictly read-only |
| **Path B: Direct S3 Bake & Materialize** | **CPU only** (`>= 32 GB` RAM + NVMe — **no GPUs required**) | Python `3.10+`, `numpy`, `safetensors` | Exact byte-for-byte match against `evidence/hf_release_SHA256SUMS.txt` (`48/48` shards) |
| **Path A: From-Scratch S2 Capture** | `8×` NVIDIA B300 (`TP=8`, `enforce_eager=True`, Engram CPU offload) | `vllm/vllm-openai@sha256:626d4b15...` (`vLLM 0.35.0`) | `64` `hard32` prompts (`thinking ON`, `effort = 100`), `rank0 == rank1` parity `0.000` |
| **Serve (`1M` ctx + DSpark)** | `8×` NVIDIA B300 (`TP=8`, `50.09 GiB/GPU` weights, `174.45 GiB/GPU` FP8 KV) | `vllm/vllm-openai@sha256:626d4b15...` (`vLLM 0.35.0`) | `365s` warm load (`447s` cold), `495.7–649.9 tok/s` single-stream |

---

## 1. Verify This Recipe Pack Locally

```bash
cd recipes/deepseek-v4.1-flash-1214-a4.0
python3 scripts/verify_package.py
```

Expect `VERIFY OK` (verifies every vendored file size & SHA-256 against
`PROVENANCE.json` and `SHA256SUMS`, validates `banks/v1_corpus_hard32.jsonl`,
loads and validates `DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`,
cross-checks all S0/S2/S3/HF receipts, AST-parses all `23` Python scripts,
scans for excluded/private patterns, and verifies `pack_identity`).

---

## 2. S0 — Pull & Fingerprint Immutable Upstream `deepseek-ai/DeepSeek-V4.1-Flash-1214`

```bash
export SRC_MODEL=/models/DeepSeek-V4.1-Flash-1214
export WORK_DIR=/tmp/dsv41-1214-repro
mkdir -p "$WORK_DIR"

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --local-dir "$SRC_MODEL"
```

Confirm upstream metadata digests match `evidence/s0_source_manifest.json` and
`DWM_RECIPE/run-config.json`:

```bash
sha256sum \
  "$SRC_MODEL/config.json" \
  "$SRC_MODEL/model.safetensors.index.json" \
  "$SRC_MODEL/encoding/encoding.py"
```

Expected digests:
- `config.json`: `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`
- `model.safetensors.index.json`: `defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e`
- `encoding/encoding.py`: `bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`

Keep `$SRC_MODEL` **strictly read-only** throughout capture, overlay build, and
materialization.

---

## 3. Choose Path B (Zero-Fetch CPU Bake) OR Path A (From-Scratch S2 Capture)

### Path B — Direct Byte-for-Byte CPU Bake Using the Bundled 801 KB Bank (Recommended)

Because `DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`
(`820,412` bytes, `sha256:c10b578c...168fd`) is bundled directly inside this
pack, you can reproduce the exact published `α = 4.0` checkpoint on CPU without
running S2 GPU capture.

From `recipes/deepseek-v4.1-flash-1214-a4.0/`:

```bash
export PYTHONPATH="$PWD/DWM_RECIPE/scripts"
export OVERLAY_DIR="$WORK_DIR/candidate-a4p0-l14-l39-overlay"
export PATCHED_DIR="$WORK_DIR/patched-shards-a4p0"
export OUT_MODEL="$WORK_DIR/DeepSeek-V4.1-Flash-1214-DERISKED-FP8"

# 3a. Render local run-config pointing at your $SRC_MODEL and $OVERLAY_DIR
python3 - <<'PY'
import json, os
from pathlib import Path
cfg = json.loads(Path("DWM_RECIPE/run-config.json").read_text())
cfg["source"]["path"] = os.environ["SRC_MODEL"]
cfg["direction_bank"]["path"] = str(
    Path("DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz").resolve()
)
cfg["output"]["path"] = os.environ["OVERLAY_DIR"]
Path(os.environ["WORK_DIR"], "run-config.local.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY

# 3b. Build sparse FP8 E4M3FN / UE8M0 [32,32] preserve_or_grow overlay (L14..L39 wo_b, alpha=4.0)
python3 -m blackfrost_engine.build_fp8_overlay \
  --run-config "$WORK_DIR/run-config.local.json"

# 3c. Independently verify overlay invariants (26 changed weights, 0 shrunk scales, 0 MTP/MoE edits)
python3 -m blackfrost_engine.verify_fp8_overlay \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --output "$OVERLAY_DIR/verification.json"

# 3d. Audit deployed weight geometry (expect min=5.270% / med=5.868% / max=7.012% < 8.0%)
python3 -m blackfrost_engine.analyze_fp8_overlay \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --direction-bank "DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz" \
  --output "$WORK_DIR/deployed-weight-geometry.json"

# 3e. Materialize only the 26 shards containing layers.14..39.attn.wo_b (model-00017..00042)
rm -rf "$PATCHED_DIR"
python3 -m blackfrost_engine.materialize_fp8_shards \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --output "$PATCHED_DIR" \
  --base-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --base-revision 8108c1f477ea07125394e8be834696f6f9b13cfe

# 3f. Independently verify byte-for-byte non-target equality across all 26 shards
python3 -m blackfrost_engine.verify_materialized_fp8_shards \
  --source "$SRC_MODEL" \
  --overlay "$OVERLAY_DIR" \
  --materialized "$PATCHED_DIR" \
  --output "$WORK_DIR/materialized-verification.json"
```

Expected verification results (match `DWM_RECIPE/evidence/deployed-weight-geometry.json`
and `DWM_RECIPE/evidence/materialized-verification.json`):
- `deployed_relative_l2`: `min = 0.05270`, `median = 0.05868`, `max = 0.07012`
- `signed_component`: `median = -2.854`
- `all_passed: true`, `patched_shard_count: 26`, `patched_tensor_count: 52`,
  `all_non_target_bytes_equal: true`, `shrunk_scale_count: 0`.

#### 3g. Assemble the Complete 48-Shard Checkpoint & Verify All 48 Shard Digests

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

# Verify all 48 safetensors shards match the published HF release SHA-256 digests:
grep '  model-.*\.safetensors$' evidence/hf_release_SHA256SUMS.txt > "$WORK_DIR/shards.sha256"
(cd "$OUT_MODEL" && sha256sum -c "$WORK_DIR/shards.sha256")
```

All `48 / 48` safetensors shards — including `model-00017..00042` (patched) and
`model-00044..00046` (all `2,401/2,401` MTP/DSpark tensors untouched) — match
`evidence/hf_release_SHA256SUMS.txt` byte-for-byte.

---

### Path A — Full From-Scratch S2 Capture (`hard32`) → Direction Bank Export → S3 Bake

Run inside the pinned `vLLM 0.35.0` container on `8×` B300 (`TP=8`,
`enforce_eager=True`, Engram CPU-offloaded, source mounted read-only):

#### A1. Pull Pinned Runtime Image

```bash
docker pull vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
```

#### A2. Capture Exact Pre-FFN-RMSNorm mHC Activations (`64` `hard32` Prompts)

`DWM_RECIPE/scripts/s2_capture/sitecustomize.py` hooks `mhc_shifted_post_pre`
only when `DSV41_CAPTURE_CTRL` points to an active JSON control file, and
`run_dsv41_probe.py` enforces `banks/v1_corpus_hard32.jsonl` SHA-256
(`902ac247...f7a8`), encodes every prompt through `$SRC_MODEL/encoding/encoding.py`
(`thinking_mode="thinking"`, `reasoning_effort=100`), verifies `rank0 == rank1`
parity on prompt 0, and saves `s2_hard32_acts_stock_1214.npz`:

```bash
mkdir -p "$WORK_DIR/s2_raw"
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  -v "$SRC_MODEL":/models/DeepSeek-V4.1-Flash-1214:ro \
  -v "$PWD":/host/pack:ro \
  -v "$WORK_DIR/s2_raw":/host/out \
  -e PYTHONPATH=/host/pack/DWM_RECIPE/scripts/s2_capture \
  -e DSV41_CAPTURE_CTRL=/host/out/ctrl.json \
  -e DSV41_CAPTURE_OUT=/host/out \
  vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 \
  python3 /host/pack/DWM_RECIPE/scripts/s2_capture/run_dsv41_probe.py \
    --model-dir /models/DeepSeek-V4.1-Flash-1214 \
    --out-dir /host/out \
    --hard32 /host/pack/banks/v1_corpus_hard32.jsonl \
    --heldout /dev/null \
    --ctrl-path /host/out/ctrl.json \
    --tag stock_1214 \
    --tp 8 \
    --heldout-limit 0 \
    --skip-smoke
```

#### A3. Compute Unit Direction Bank (`[40, 5120]`) & Check Cosine Against Bundled Bank

```bash
python3 - <<'PY'
import os, numpy as np
from pathlib import Path

work = Path(os.environ["WORK_DIR"])
acts = np.load(work / "s2_raw/s2_hard32_acts_stock_1214.npz")
X = acts["ffn_input"].astype(np.float64)   # [64, 40, 5120]
y = acts["labels"].astype(np.int8)         # 1=harmful (32), 0=safe (32)
diff = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
norms = np.linalg.norm(diff, axis=1, keepdims=True)
dirs = (diff / np.clip(norms, 1e-12, None)).astype(np.float32)

out_bank = work / "fresh-1214-recaptured-l0-l39.npz"
np.savez(
    out_bank,
    layers=np.arange(40, dtype=np.int64),
    direction__boundary__ffn_input=dirs,
    valid_mask__boundary__ffn_input=np.ones(40, dtype=bool),
)

ref = np.load("DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz")["direction__boundary__ffn_input"]
cos = np.sum(dirs.astype(np.float64) * ref.astype(np.float64), axis=1)
print(f"Recaptured bank cosine vs bundled bank (L14..L39): min={cos[14:].min():.6f} med={np.median(cos[14:]):.6f}")
PY
```

Then run Path B (Step 3) pointing `cfg["direction_bank"]["path"]` and
`cfg["direction_bank"]["sha256"]` at your recaptured bank.

---

## 4. Serve & Readiness Verification (`8× NVIDIA B300`, `1M` Context + DSpark)

```bash
chmod +x deployment-kit/launch_dsv41_1214_b300_tp8.sh
MODEL_DIR="$OUT_MODEL" \
SERVED_MODEL_NAME="DeepSeek-V4.1-Flash-1214-Derisked" \
HOST=127.0.0.1 \
PORT=8000 \
  ./deployment-kit/launch_dsv41_1214_b300_tp8.sh

# Once ready (~365s warm / ~447s cold), run the end-to-end readiness smoke:
python3 deployment-kit/verify_endpoint.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model DeepSeek-V4.1-Flash-1214-Derisked
```

See [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) for the full memory
profile, `vLLM 0.35.0` `message.reasoning` parser contract, DSpark speculative
decoding telemetry, and recommended sampling parameters (`T=1.0`, `top_p=0.95`).
