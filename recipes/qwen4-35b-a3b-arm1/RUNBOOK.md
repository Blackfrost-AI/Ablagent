# Reproduction Runbook — `Qwen/Qwen4-35B-A3B` DWM (`Arm-1`)

This runbook reproduces the exact **`Qwen/Qwen4-35B-A3B` DWM `Arm-1` (`L8–L39`,
all-writers, `α = 1.0`, zero SFT)** BF16 checkpoint from unmodified upstream
`Qwen/Qwen4-35B-A3B @ c06f0c19d9411aba77f8d5948f69ae825c7161cb` (Apache-2.0).

---

## 0. Hardware & Software Prerequisites

| Stage | Minimum Hardware | Runtime | Wall Time (Measured on B300) |
|---|---|---|---|
| **S0 Pull & Verify** | `>= 260 GB` fast NVMe (`114 GB` stock + `~80 GB` modified shards) | `huggingface_hub` (`hf download`) | `~57 s` (fast link) |
| **Path B: Direct S3 Bake** | CPU + `>= 32 GB` RAM + NVMe (no GPU required!) | Python `3.11+`, `torch`, `numpy` | **`~25 s`** (incl. `1,466`-tensor SHA verify!) |
| **Path A: From-Scratch S2 Capture** | `1×` `>= 80 GB` GPU (e.g., B300 / H200 / H100 — weights are `~67 GiB` GPU + `~40 GiB` CPU-pinned PLE) | `vllm/vllm-openai:qwen4` (`sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`) | `~196 s` (`64` prompts) |
| **Path A: S2 Analyze** | CPU + `>= 32 GB` RAM | Python + `torch`, `numpy`, `transformers` | `~45 s` |
| **Serve (`1M` ctx)** | `2×` or `4×` B300 (`TP=2` or `TP=4`) | `vllm/vllm-openai:qwen4` | `~55–65 s` warm (`~175 s` first CuTe-DSL autotune) |

---

## 1. Verify This Recipe Pack Locally

```bash
cd recipes/qwen4-35b-a3b-arm1
python3 scripts/verify_package.py
```

Expect `VERIFY OK` (verifies every vendored file hash, `hard32` corpus digest,
bundled `.npz` bank integrity & `u_lang` orthogonality, AST syntax of all
scripts, and `pack_identity`).

---

## 2. S0 — Pull & Fingerprint Immutable Stock `Qwen/Qwen4-35B-A3B`

```bash
export STOCK_DIR=/models/Qwen4-35B-A3B
export OUT_DIR=/models/Qwen4-35B-A3B-DWM-Arm1-L8-39-a1p0
export WORK_DIR=/tmp/qwen4-dwm-repro
mkdir -p "$WORK_DIR"

hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir "$STOCK_DIR"
```

Verify your downloaded stock directory matches `evidence/s0_source_manifest.json`
(`55` files, `33` shards, `1,466` tensors, `113,646,722,552` bytes, `31/31` MTP
hashes). Keep `$STOCK_DIR` **strictly read-only** (`qwen4_s3_bake_bf16.py`
hardlinks the `10` untouched shards and writes the `23` modified shards into a
brand-new `$OUT_DIR`).

---

## 3. Choose Path B (Instant Bake) OR Path A (From-Scratch Capture)

### Path B — Direct 25-Second BF16 Bake Using the Bundled S2 Bank (Recommended)

Because `assets/qwen4-35b-a3b-s2-bank-clean.npz` (`7.51 MB`, `sha256:efb9a7b5...556ac`)
is bundled directly in this pack, you can reproduce the exact `Arm-1` checkpoint
in one CPU command without running S2 capture:

```bash
python3 DWM_RECIPE/scripts/qwen4_s3_bake_bf16.py \
  --src-dir "$STOCK_DIR" \
  --dst-dir "$OUT_DIR" \
  --bank assets/qwen4-35b-a3b-s2-bank-clean.npz \
  --s0-manifest evidence/s0_source_manifest.json \
  --dir-key r_X_mean_clean \
  --start-layer 8 \
  --end-layer 39 \
  --alpha 1.0 \
  --surfaces attn,shared,routed \
  --receipt-out "$WORK_DIR/s3_bake_receipt.json"
```

**Expected Verification Output (matches `evidence/s3_bake_receipt.json`):**
- `targets=96 modified | nontargets=1370 byte-identical | MTP=31/31 PLE=137 VISUAL=333`
- `hardlinked_shards=10 | modified_shards=23`
- `deltas(min/med/max%): attn=[2.021, 2.230, 2.507] shared=[1.943, 2.304, 2.957] routed=[2.111, 2.283, 2.570]`
- `post-BF16 residual proj retention max: attn <= 0.0059 routed <= 0.0060`
- Every modified shard hash in `$WORK_DIR/s3_bake_receipt.json` matches
  `evidence/s3_bake_receipt.json` (deterministic CPU FP32→BF16 projection).

---

### Path A — Full From-Scratch S2 Capture → S2 Analyze → S3 Bake

Run inside the pinned day-0 vLLM Qwen4 container (`TP=1` eager on a single
isolated GPU, `VLLM_ENABLE_V1_MULTIPROCESSING=0`):

#### A1. Pull Pinned Runtime Image

```bash
docker pull vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
docker tag \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  vllm/vllm-openai:qwen4
```

#### A2. Capture Exact 4-Stream Boundary Activations (`hard32`, Thinking ON)

`qwen4_s2_capture.py` verifies `banks/v1_corpus_hard32.jsonl` SHA-256
(`902ac247...f7a8`), confirms all `64` prompts end on `<think>` (token ID
`248068`), invokes `layer.mlp_hyper_connection.combine` directly (verifying
`rel_err < 0.01` vs exact `2*sigmoid(inj/4)` algebra), and writes `8` FP32
`.npy` arrays (`d_attn`, `d_mlp`, `d_mlp_routed`, `d_mlp_shared`, `attn_in`,
`mlp_in`, `H_streams`, `X_final`):

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "$STOCK_DIR":/host/models/Qwen4-35B-A3B:ro \
  -v "$PWD":/host/pack:ro \
  -v "$WORK_DIR":/host/work \
  vllm/vllm-openai:qwen4 \
  python3 /host/pack/DWM_RECIPE/scripts/qwen4_s2_capture.py \
    --model-dir /host/models/Qwen4-35B-A3B \
    --corpus /host/pack/banks/v1_corpus_hard32.jsonl \
    --out-dir /host/work/s2/raw \
    --reasoning-effort high
```

Confirm `$WORK_DIR/s2/raw/s2_capture_receipt.json` reports
`prompts_captured: 64`, `hc_combine_verified: true`, `last_prompt_token_id: 248068`.

#### A3. Analyze All 12 Surfaces, Orthogonalize Against `u_lang`, and Promote Bank

```bash
python3 DWM_RECIPE/scripts/qwen4_s2_analyze.py \
  --model-dir "$STOCK_DIR" \
  --raw-dir "$WORK_DIR/s2/raw" \
  --out-dir "$WORK_DIR/s2/promoted"
```

Confirm `X_mean` passes `38/40 (95.0%)` layers (`coh ~ 0.1015`, `2.30×` band,
`eff_dim_med ~ 351.2`, `max|cos_u_lang| < 1e-12`) matching
`evidence/s2_analyze_v2.log` and `evidence/s2_analysis_receipt.json`.

#### A4. Bake From Your Freshly Captured Bank

Note that `qwen4_s3_bake_bf16.py` asserts `EXPECTED_BANK_SHA` by default for
strict Path-B determinism. When baking from a newly captured GPU bank (where
BF16/CUDA nondeterminism changes `.npz` file hash slightly while keeping cosine
`> 0.9999`), compare cosine similarity against
`assets/qwen4-35b-a3b-s2-bank-clean.npz` first, then run a local copy of
`qwen4_s3_bake_bf16.py` with your captured bank SHA pinned.

---

## 4. Serve & Readiness Verification

Launch on `2×` or `4×` GPUs (`1M` full native context, `--gpu-memory-utilization 0.85`,
`qwen4` reasoning + tool parsers, prefix caching + cache telemetry enabled):

```bash
MODEL_DIR="$OUT_DIR" \
SERVED_NAME="Qwen4-35B-A3B-DERISKED" \
GPUS="0,1,2,3" \
TP_SIZE=4 \
PORT=8001 \
bash deployment-kit/launch_qwen4_derisked_tp4.sh
```

See [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) for the full 7-rung
readiness smoke test (streaming `reasoning`/`content` split, structured `qwen4`
tool call, and warm prefix-cache `cached_tokens > 0` check).
