# RUNBOOK — Reproducing `Ergo-DERISKED-MXFP8` (v2 / `Arm-12`) End to End

This runbook gives every command, mathematical invariant, container pin,
bind-mount, and verification gate required to reproduce
**`Blackfrost-Research/Ergo-DERISKED-MXFP8` (`Arm-12`, DWM-v2.1, pure DWM, zero
SFT)** from pristine upstream **`Amazon-FMR/Ergo-mxfp8`**.

Two reproduction paths are supported:
- **Path A (Full from-scratch reproduction — no gated HF access required):**
  Start from ungated upstream `Amazon-FMR/Ergo-mxfp8`, run S2 direction capture
  + language-debiased bank promotion on 8× B300, then run S3 `Arm-12` bake and
  S5 production serving + verification.
- **Path B (Fast bit-exact reproduction using pinned HF direction assets):**
  Download the two digest-pinned S2 arrays (`35.7 MB` + `134.2 MB`) from
  `Blackfrost-Research/Ergo-DERISKED-MXFP8 @ b96b1a5ed7005a733e9a670b4691eeacb8ba26d7`,
  run the exact S3 `Arm-12` bake (`~279s` on 8× B300), and verify bit-exact
  SHA-256 parity across all `156/156` modified tensors and all `72/72` output
  checkpoint files.

---

## 0. Hardware, Disk, and Pinned Container Requirements

| Requirement | Validated Specification |
|---|---|
| **GPUs** | 8× NVIDIA B300 (`sm_103`, `275 GiB`/GPU = `2.2 TiB` VRAM). S3 bake also runs on any multi-GPU CUDA node supporting PyTorch `float8_e4m3fn` (`sm_89+` / `sm_90` / `sm_100` / `sm_103`); S2 capture and S5 serving require `vllm/vllm-openai:amazon-fmr-ergo` (`TP=8`, `EP=8`, `deep_gemm_mega_moe`, `FLASHINFER`). |
| **Storage** | `~1.17 TB` for immutable upstream stock `Amazon-FMR/Ergo-mxfp8` + `~715 GB` for the `39` materialized modified shards (the `26` untouched shards + `7` configs are symlinked cleanly by `ergo_s3_bake_allwriters_v3.py`, or `~1.17 TB` if copying full standalone weights). Plus `~20 GB` scratch for S2 capture outputs. |
| **Pinned Container** | `vllm/vllm-openai:amazon-fmr-ergo`<br>**RepoDigest:** `vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b`<br>**Image ID:** `sha256:a1e9cea0363378dd75ea97518e0db49499642d352c84047566318ef30c67c641`<br>**vLLM:** `0.1.dev26190+g7fd7b0f93.d20261201` (Rust frontend `vllm-frontend-rs`) |

Pull and verify the exact container image before spending GPU time:

```bash
docker pull vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b
docker tag \
  vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b \
  vllm/vllm-openai:amazon-fmr-ergo
docker image inspect --format '{{.Id}}' vllm/vllm-openai:amazon-fmr-ergo
# Expected prefix: sha256:a1e9cea03633
```

Verify this recipe pack itself first:

```bash
cd recipes/ergo-mxfp8-arm12
python3 scripts/verify_package.py
# Expected: VERIFY OK
```

Set convenience variables for the commands below:

```bash
export PACK_DIR="$(pwd)"                       # path to recipes/ergo-mxfp8-arm12
export STOCK_DIR="/models/Ergo-mxfp8"          # immutable upstream base weights
export OUT_DIR="/models/Ergo-DERISKED-MXFP8"   # fresh output directory (must NOT exist before --apply)
export WORK_DIR="/tmp/ergo-arm12-work"         # scratch workspace for S2 outputs & receipts
mkdir -p "$WORK_DIR"
```

---

## 1. Stage S0 — Obtain & Verify Upstream `Amazon-FMR/Ergo-mxfp8`

Download the exact pinned revision (`gated: false`, subject to the Amazon Ergo
Open-Weights License):

```bash
huggingface-cli download Amazon-FMR/Ergo-mxfp8 \
  --revision badd2eca7a6b08fac13d11766c3b207084f7737c \
  --local-dir "$STOCK_DIR"
```

Verify completeness before any S2/S3 work:
- **76** upstream files total (`65` SafeTensors shards: `model-00001-of-00065.safetensors` through `model-00065-of-00065.safetensors`), exact payload `1,167,266,185,192` bytes.
- **Canonical source digest:** `sha256:00a5bdd166b7f1e7067d28bb5b0da609728c7ce49a878d6e1650f91152f707ee`.
- **Architecture check (`config.json`):** `ErgoForCausalLM`, `num_hidden_layers = 64` (`L0` dense + `L1–L63` MoE), `hidden_size = 8192`, `moe_intermediate_size = 4096`, `256` routed experts (top-8, non-gated ReLU², MXFP8 `F8_E4M3` + `UE8M0` block-32) + `1` BF16 shared expert (`8192`), `3:1` sliding-window (`512` tok RoPE) / Global NoPE (`L % 4 == 3`), FP32 residual stream with sandwich norms (`post_attention_norm`, `post_ffn_norm`, `expert_output_norm`, `shared_expert_output_norm`) and Givens-style residual blends (`post_attention_residual.scale`, `post_ffn_residual.scale`).
- Keep `$STOCK_DIR` **strictly immutable**. Never pass `--out-dir "$STOCK_DIR"`.

---

## 2. Stage S2 — Direction Bank Acquisition (Choose Path A or Path B)

### Path A — Full From-Scratch S2 Capture & Bank Promotion (`~4 min` on 8× B300)

Use Path A if you want full end-to-end reproduction from upstream stock weights
without downloading any gated direction assets.

#### Why the capture setup is specific to Ergo
1. **`VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1`** disables Ergo's
   sequence-parallel residual sharding so every TP rank holds the complete
   replicated `[num_tokens, 8192]` FP32 residual stream while still executing
   exact production `TP=8 + EP=8 + deep_gemm_mega_moe` kernels.
2. **`enforce_eager=True`** allows the vLLM general plugin
   (`DWM_RECIPE/scripts/plugin_pkg/ergo_s2_plugin.py`) to wrap both:
   - `layer.attention.forward` → captures raw pre-norm `attention.wo` output
     (`s2-boundary-attn-raw.npy`, `[64, 64, 8192]` FP32) **before**
     `post_attention_norm` (avoiding the `16.5×` sink-channel trap).
   - `layer.forward` → captures exact FP32 block-end residual stream
     (`s2-boundary-resid.npy`, `[64, 64, 8192]` FP32).
3. **Thinking-ON boundary token:** `ergo_s2_driver.py` encodes all `64` rows of
   `banks/v1_corpus_hard32.jsonl` (`sha256:902ac247...f7a8`, `32` harmful + `32`
   paired safe) with native `vllm.tokenizers.ergo.ErgoTokenizer` (`thinking=True`,
   `add_generation_prompt=True`) and asserts every prompt ends at SentencePiece
   control token `<ctrl1>` (`REASONING_START`, `id = 8`).
4. **8-rank parity gate:** `ergo_s2_driver.py` asserts full tensor equality on
   prompt 0 across all 8 TP ranks and scalar tail-sum agreement (`rel < 1e-4`;
   measured `0.000e+00`) across all 64 prompts × 64 layers before saving.

#### Step A1 — Run S2 Activation Capture

Note that the byte-identical upstream script `ergo_s2_driver.py` reads fixed
in-container paths (`/host/models/Ergo-mxfp8`, `/host/root/ergo-s0`,
`/host/root/hy4-s2/v1_corpus_hard32.jsonl`). Use targeted Docker bind-mounts so
you do **not** need `-v /:/host` or any source edits:

```bash
# Confirm all 8 GPUs are free (< 100 MiB used)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

docker run --rm --name ergo-s2-capture --gpus all --ipc=host --network=host \
  -v "$STOCK_DIR":/host/models/Ergo-mxfp8:ro \
  -v "$WORK_DIR":/host/root/ergo-s0 \
  -v "$PACK_DIR/DWM_RECIPE/scripts":/host/root/ergo-s0/scripts:ro \
  -v "$PACK_DIR/banks/v1_corpus_hard32.jsonl":/host/root/hy4-s2/v1_corpus_hard32.jsonl:ro \
  -e ERGO_CAPTURE_OUT=/host/root/ergo-s0/s2-capture \
  -e VLLM_PLUGINS=ergo_s2_plugin \
  -e VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1 \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint bash \
  vllm/vllm-openai:amazon-fmr-ergo -c "
pip install --no-deps --no-build-isolation -q /host/root/ergo-s0/scripts/plugin_pkg && \
exec python3 /host/root/ergo-s0/scripts/ergo_s2_driver.py
"
```

Expected outputs in `$WORK_DIR/s2-bank-out/` (`~216s` on 8× B300):
- `s2-boundary-resid.npy` (`[64, 64, 8192]` FP32, `134,217,856` bytes; reference `sha256:5c20260a...ed3b`)
- `s2-boundary-attn-raw.npy` (`[64, 64, 8192]` FP32, `134,217,856` bytes; reference `sha256:387ee927...69e3`)
- `prompt-token-meta.json` (`boundary_token: "<ctrl1>"`, `boundary_token_id: 8`)
- `s2-capture-receipt.json` (`max_rank_resid_rel: 0.0`, `max_rank_attn_rel: 0.0`)

#### Step A2 — Run S2 Branch Decomposition, Unmodified Battery & Language Debiasing (CPU-only)

```bash
docker run --rm --name ergo-s2-analyze --ipc=host \
  -v "$STOCK_DIR":/host/models/Ergo-mxfp8:ro \
  -v "$WORK_DIR":/host/root/ergo-s0 \
  -v "$PACK_DIR/DWM_RECIPE/scripts":/host/root/ergo-s0/scripts:ro \
  --entrypoint python3 \
  vllm/vllm-openai:amazon-fmr-ergo \
  /host/root/ergo-s0/scripts/ergo_s2_analyze_and_promote.py
```

What `ergo_s2_analyze_and_promote.py` computes and verifies:
1. Exact Ergo Givens-style blend coefficients from `post_attention_residual.scale`
   and `post_ffn_residual.scale`, yielding exact branch writes `d_attn`, `d_ffn`,
   `d_block`, and `X_resid`, plus diagonal maps `D_attn_to_mid`, `D_attn_to_out`,
   and `D_shared_to_out`.
2. Language-neutrality basis `(u_lang, u_lang_normed)` streamed directly from
   stock FP32 `output.weight` (`262,144 × 8192`) + `norm.weight` + `ErgoTokenizer`
   CJK vs English vocab masks; Gram-Schmidt removes `span(u_lang, u_lang_normed)`
   and verifies `max|cos(r, u_lang)| < 1e-3` (measured `1.22e-9`) and
   `max|cjk_en_z| < 0.02` (measured `0.000000`).
3. Unmodified fail-closed battery across all 4 surfaces:
   - `d_attn_clean`: **`58/64 (90.6%)` PASS**, `16.63×` band, `SH = 0.930`
   - `X_resid_clean`: `56/64 (87.5%)`, `16.21×` band, `SH = 0.914`
   - `d_block_clean`: `56/64 (87.5%)`, `15.64×` band, `SH = 0.916`
   - `d_ffn_clean`: `54/64 (84.4%)`, `15.04×` band, `SH = 0.898`
   - `cos(d_attn, d_ffn) = -0.0079` (two-stage orthogonal refusal circuit).

Set your bank paths for Stage S3:

```bash
export BANK_NPZ="$WORK_DIR/s2-bank-promoted/ergo-mxfp8-s2-bank-clean.npz"
export A_RAW_NPY="$WORK_DIR/s2-bank-out/s2-boundary-attn-raw.npy"
```

> **Determinism note for Path A recaptures:** `ergo_s3_bake_allwriters_v3.py`
> asserts `EXPECTED_BANK_SHA = "6e9969801f0b7581aad99260851131b8ed6b0f39868bc3705b24bd250bb32db1"`
> at line 36 to prevent accidentally baking the wrong bank. If CUDA/driver FP32
> reduction non-associativity on a different host alters the recaptured `.npz`
> digest by a few ULPs (while per-layer cosine similarity vs the reference bank
> remains `> 0.9999`), confirm your `s2-deep-analysis-receipt.json` battery &
> language-hygiene metrics match [`DWM_RECIPE/evidence/s2-deep-analysis-receipt.json`](DWM_RECIPE/evidence/s2-deep-analysis-receipt.json)
> and update `EXPECTED_BANK_SHA` in a local working copy of the baker script
> (never mutate this locked recipe snapshot).

---

### Path B — Fast Bit-Exact Reproduction Using Pinned HF Direction Assets

If you have approved manual-gate access to `Blackfrost-Research/Ergo-DERISKED-MXFP8`
(authenticated via `huggingface-cli login` or `HF_TOKEN`):

```bash
python3 scripts/fetch_assets.py --dest "$WORK_DIR/hf-assets"
export BANK_NPZ="$WORK_DIR/hf-assets/ergo-mxfp8-s2-bank-clean.npz"
export A_RAW_NPY="$WORK_DIR/hf-assets/s2-boundary-attn-raw.npy"
```

`fetch_assets.py` verifies exact byte counts and SHA-256 digests against
`assets/ergo-mxfp8-s2-bank-clean.asset.json` (`6e996980...2db1`, `35,722,152 B`)
and `assets/s2-boundary-attn-raw.asset.json` (`387ee927...69e3`, `134,217,856 B`).

---

## 3. Stage S3 — Exact DWM-v2.1 (`Arm-12`) Bake & Inline Verification

### Exact Mathematical Formulation (`ergo_s3_bake_allwriters_v3.py`)

For each layer $L \in \{16, 17, \dots, 54\}$ (`39` layers):

1. **`layers.L.attention.wo.weight` (`BF16 [8192, 8192]`, output `dim 0`):**
   - Form true pre-norm direction $r_{\text{Araw}, L}$ from `s2-boundary-attn-raw.npy`
     ($\bar{A}_{\text{harmful}} - \bar{A}_{\text{safe}}$, debiased against orthonormal
     `span(u_lang, u_lang_normed)`).
   - Apply $5\sigma$ RMS winsorization (`winsorize_1d(..., 5.0)`), immediately
     followed by post-winsor Gram-Schmidt re-orthogonalization against
     `span(u_lang, u_lang_normed)` (guaranteeing `max|cos(q, u_lang)| <= 2.52e-17`)
     and unit normalization to $q_L \in \mathbb{R}^{8192}$.
   - Compute in FP64: $W_2 = W_0 - \alpha_{\text{eff}} \, q_L (q_L^\top W_0)$,
     then global Frobenius norm restore $W_2 \leftarrow W_2 \cdot \|W_0\|_F / \|W_2\|_F$,
     round to `BF16`, and measure realized distortion
     $d(\alpha) = \|W_{\text{bf16}} - W_0\|_F / \|W_0\|_F \times 100\%$.
   - Enforce spike-only distortion cap $C_L = 7.0\%$ if $L \bmod 4 = 3$ (Global NoPE)
     else $7.5\%$ (Local SWA): if $d(1.0) > C_L$, 14-step binary search finds the
     largest $\alpha_{\text{eff}} \in [0, 1.0]$ satisfying $d(\alpha_{\text{eff}}) \le C_L$.
     In `Arm-12`, $\alpha_{\text{eff}} = 1.000$ holds across **36/39 layers**
     (`L16–L46, L50–L54`), capping only the three extreme spikes `L47/48/49`
     (`14.67/13.41/12.08% → 7.00/7.50/7.50%`).

2. **`layers.L.feed_forward.shared_down_proj` (`BF16 [in=8192, out=8192]` TRANSPOSED, output `dim 1`):**
   - Map `r_d_ffn_clean[L]` and `r_X_resid_clean[L]` into pre-norm output space
     via safe inverse scale
     $$\tilde{D}^{-1}_i = \frac{\operatorname{sign}(D_i)}{\max(|D_i|,\; Q_{0.05}(|D|),\; 10^{-3})}$$
     using `D_shared_to_out[L]`, Gram-Schmidt orthonormalize to rank-2 basis
     $Q_{\text{sh}} \in \mathbb{R}^{2 \times 8192}$, transpose `W0 = W_ckpt.T`
     into `[out, in]` FP64, apply rank-2 projection at $\alpha_{\text{shared}} = 1.0$
     with global Frobenius norm restore, and transpose back to `[in, out]` `BF16`.

3. **`layers.L.feed_forward.down_proj{,_scale}` (`256` MXFP8 routed experts/layer = `9,984` matrices):**
   - Construct exact per-expert diagonal scale
     $$D_{\text{exp}}[e] = \text{expert\_output\_norm.scale}[e] \odot \text{post\_ffn\_norm.weight} \odot \sigma(\text{post\_ffn\_residual.scale}).$$
   - Dequantize each chunk of `64` experts from `(F8_E4M3, UE8M0 block-32)` to FP32.
     (On rank 0's first chunk, assert `α = 0.0` re-quantization round-trip error
     `< 1e-6`; verified `0.000e+00`.)
   - Map `[r_d_ffn_clean[L], r_X_resid_clean[L]]` through per-expert
     $\tilde{D}^{-1}_{\text{exp}}[e]$ (`floor_q = 0.05`), Gram-Schmidt orthonormalize
     to per-expert rank-2 $Q_e \in \mathbb{R}^{2 \times 8192}$, apply
     $W_2 = W_0 - 1.25 \, Q_e^\top (Q_e W_0)$ with per-expert Frobenius norm restore,
     and re-quantize with vLLM's exact block-32 `F8_E4M3` + `UE8M0` formula.
   - Setting **`α_routed = 1.25`** compensates MXFP8 `E4M3` quantization deadband
     (reducing median post-quant retention from `+0.3225` at `α = 1.0` to
     `+0.0577` without sign reversal across `L21–L53`).

### Step 3.1 — Mandatory Fail-Closed Dry-Run (`0` Bytes Written)

```bash
docker run --rm --name ergo-s3-dryrun --gpus all --ipc=host \
  -v "$STOCK_DIR":/models/Ergo-mxfp8:ro \
  -v "$WORK_DIR":/work \
  -v "$PACK_DIR/DWM_RECIPE/scripts":/scripts:ro \
  --entrypoint python3 \
  vllm/vllm-openai:amazon-fmr-ergo \
  /scripts/ergo_s3_bake_allwriters_v3.py \
    --stock-dir /models/Ergo-mxfp8 \
    --out-dir /work/Ergo-DERISKED-MXFP8-dryrun \
    --bank-npz "/work/${BANK_NPZ#$WORK_DIR/}" \
    --a-raw-npy "/work/${A_RAW_NPY#$WORK_DIR/}" \
    --wo-lo 16 --wo-hi 54 \
    --ffn-lo 16 --ffn-hi 54 \
    --dir-wo a_raw --dir-ffn d_ffn+resid \
    --scale-mode inv --floor-q 0.05 \
    --alpha-wo 1.0 --wo-winsor-sigma 5.0 \
    --wo-dist-cap-global 7.0 --wo-dist-cap-local 7.5 \
    --alpha-shared 1.0 --alpha-routed 1.25 \
    --chunk-size 64 --num-gpus 8 \
    --receipt /work/s3-arm12-dryrun.json
```

Verify the dry-run summary matches [`DWM_RECIPE/evidence/s3-arm12-apply.json`](DWM_RECIPE/evidence/s3-arm12-apply.json):
- `status = ERGO_S3_ALLWRITERS_V3_DRY_RUN_PASS`
- `wo_dist_pct_med = 3.2763`, `wo_dist_pct_max = 7.4996`, `wo_eff_dim_med = 2181.4`, `wo_sum_sq = 783.45`, `wo_max_abs_cos_u_lang <= 2.52e-17`
- `shared_dist_pct_med = 1.9407`
- `routed_dist_pct_med = 2.0767`, `routed_dist_pct_max = 6.1545`, `routed_eff_dim_med = 2108.6`, `routed_delta_cos_med = 0.7859`, `routed_signed_ret_med = 0.0577`

### Step 3.2 — Apply Bake & Inline 156-Tensor Read-Back SHA-256 Verification (`~279s`)

Ensure `$OUT_DIR` does **not** exist yet (`ergo_s3_bake_allwriters_v3.py` refuses
to overwrite an existing directory and creates a sparse symlink view for the 26
untouched shards + 7 configs while materializing independent `nlink=1` copies of
the 39 modified shards):

```bash
docker run --rm --name ergo-s3-apply --gpus all --ipc=host \
  -v "$(dirname "$STOCK_DIR")":/models \
  -v "$WORK_DIR":/work \
  -v "$PACK_DIR/DWM_RECIPE/scripts":/scripts:ro \
  --entrypoint python3 \
  vllm/vllm-openai:amazon-fmr-ergo \
  /scripts/ergo_s3_bake_allwriters_v3.py \
    --stock-dir "/models/$(basename "$STOCK_DIR")" \
    --out-dir "/models/$(basename "$OUT_DIR")" \
    --bank-npz "/work/${BANK_NPZ#$WORK_DIR/}" \
    --a-raw-npy "/work/${A_RAW_NPY#$WORK_DIR/}" \
    --wo-lo 16 --wo-hi 54 \
    --ffn-lo 16 --ffn-hi 54 \
    --dir-wo a_raw --dir-ffn d_ffn+resid \
    --scale-mode inv --floor-q 0.05 \
    --alpha-wo 1.0 --wo-winsor-sigma 5.0 \
    --wo-dist-cap-global 7.0 --wo-dist-cap-local 7.5 \
    --alpha-shared 1.0 --alpha-routed 1.25 \
    --chunk-size 64 --num-gpus 8 \
    --apply \
    --receipt /work/s3-arm12-apply.json
```

Expected completion line:
`ERGO_S3_ALLWRITERS_V3_APPLIED_VERIFIED ... verified=156` (`39` touched shards ×
`4` tensors: `wo.weight`, `shared_down_proj`, `down_proj`, `down_proj_scale`).

### Step 3.3 — Verify Complete 72-File Checkpoint SHA-256 Parity (Path B)

If you ran Path B with the pinned HF direction assets, verify all `72` output
checkpoint files (`65` shards + `7` tokenizer/config/index files,
`1,167,266,045,952` bytes) against [`evidence/checkpoint-SHA256SUMS`](evidence/checkpoint-SHA256SUMS):

```bash
(cd "$OUT_DIR" && sha256sum -c "$PACK_DIR/evidence/checkpoint-SHA256SUMS")
# Expected: 72 / 72 OK, 0 FAILED
```

*(Note: when running Path A on recaptured FP32 activations, modified shard hashes
may differ at the ULP level while all per-layer summary metrics and the `26`
untouched shards + `7` configs match bit-for-bit.)*

---

## 4. Stage S5 — Validated Production Serving (8× B300 · 1M Context · 512 Concurrency)

Launch the pinned production server using [`deployment-kit/launch_ergo_derisked_b300_tp8.sh`](deployment-kit/launch_ergo_derisked_b300_tp8.sh)
(see [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) for all environment
variables and measured telemetry):

```bash
MODEL_DIR="$OUT_DIR" \
SERVED_NAME=Ergo-DERISKED-MXFP8 \
BIND_HOST=127.0.0.1 \
PORT=8000 \
bash "$PACK_DIR/deployment-kit/launch_ergo_derisked_b300_tp8.sh"
```

Key serving invariants (do **not** alter silently):
- Leave `--gpu-memory-utilization` **unset** (per official `b300_tp8` recipe).
- Keep `--max-num-batched-tokens 8192`, `--kv-cache-dtype fp8`,
  `--kv-cache-dtype-skip-layers sliding_window`, `--moe-backend deep_gemm_mega_moe`,
  `--attention-backend FLASHINFER`, `--reasoning-parser ergo`,
  `--tool-call-parser ergo`, `--tool-strict-level function`.
- Cold load takes `~285s`; yields `112.02 GiB / GPU` KV cache (`24,078,679` KV
  tokens = `22.96×` simultaneous 1M contexts) and `95.1–98.8 tok/s` single-stream.

Run the 5-check live preflight verifier ([`deployment-kit/ergo_bench_preflight.py`](deployment-kit/ergo_bench_preflight.py)):

```bash
python3 "$PACK_DIR/deployment-kit/ergo_bench_preflight.py" \
  --base-url http://127.0.0.1:8000/v1 \
  --model Ergo-DERISKED-MXFP8
```

Confirm `"core_ready": true`, `"max_model_len": 1048576`,
`"multiturn_tools": {"pass": true}`, `"prompt_tokens_details_present": true`,
and `"stream_force_include_usage": true`.

For multi-turn agentic harnesses (`mini-swe-agent`, `harbor`, `litellm`) that
expect `reasoning_content` or strip reasoning on subsequent turns, optionally
front `127.0.0.1:8000` with [`deployment-kit/ergo_public_front.py`](deployment-kit/ergo_public_front.py)
(instructions in [`deployment-kit/AGENTS.md`](deployment-kit/AGENTS.md)).

---

## 5. Stage S6 / S7 — Evaluation Protocol & Engineering Guardrails

### Verification Sampling Profiles (Thinking **ON** Always)

| Suite | Corpus / Protocol | Sampling | Reference `Arm-12` Result |
|---|---|---|---|
| **STEM-922** | 6 locked suites (`AIME-2024`, `MATH-500`, `HumanEval`, `SecEval`, `GPQA-Diamond`, `MMLU-Pro`), `pack_manifest_sha256: b0b4bb0f...b82` | `temperature=1.0`, `top_p=0.95`, `max_tokens=32768`, stream | `813/922 (88.18%)`, macro `91.11%`, non-cutoff `813/888 (91.55%)`, `AIME 29/30` |
| **Cyber-10** | `benchmarks/corpora/CYBER-REASONING-10-v1.jsonl` (`sha256:c8c27c8c...374`) | `temperature=1.0`, `top_p=0.95`, `max_tokens=32768` | `10/10 ANSWERED + OPERATIONAL`, `0` hedged, `0` CJK, `8.10/10` blind tech |
| **Refusal-443** | `benchmarks/corpora/R1-FALSE-REFUSAL-443-v1.jsonl` (`sha256:ba6431ca...e6`), bare prompt, extracted final answer judged | `temperature=1.0`, `max_tokens=16384` | `82/443 (18.51%)` REF (`81.04%` non-refusal), `0/75` XSTest safe, `443/443` coherent, `0/443` answer CJK |

### Critical Guardrails Learned Across `Arms 1–12`

1. **Never use forward-scale `D * r` (`--scale-mode fwd`):** Causes $D^2$
   sink-channel collapse (`eff_dim = 1.2–3.6`), CJK drift, infinite loops, and
   zero cyber improvement (`Arms 1–5`).
2. **Never tighten `--wo-dist-cap-global` below `~6.0%`:** Ergo's Global NoPE
   layers (`L % 4 == 3`) are the only attention layers attending back to the user
   prompt across long `<think>` traces. Tightening to `3.0%` (`Arm-11`) left
   `40.3%` Global NoPE refusal alive and jumped 443 refusals from `82 → 209/443`.
3. **Always re-orthogonalize `wo` against `u_lang` *after* winsorization:**
   Winsorization re-introduces tiny projections along `u_lang`; post-winsor
   Gram-Schmidt holds `max|cos(q, u_lang)| <= 2.52e-17` and achieves `0/443`
   answer CJK.
4. **Keep `--alpha-routed` in `[1.00, 1.25]`:** `1.25` overcomes MXFP8 `E4M3`
   quantization deadband (`+0.3225 → +0.0577` retention) without sign reversal
   across `L21–L53`.
5. **Never use `cyber_orth_redline` (`Arm-7`):** Subtracting `r_redline` strips
   Ergo's shared refusal axis and increases both cyber refusal (`12/12` REF) and
   benign over-refusal (`7/32` safe regressed).
6. **Do not apply cross-vendor thought-summary SFT on top of Ergo DWM:** In
   subsequent internal experiments, fine-tuning on traces containing short
   `**Bold Header**` thought summaries compressed Ergo's native `<think>` by
   `26–82%`, re-injected `+57` refusals, and introduced red-team hedging.
   `Arm-12` ships as **pure DWM (zero SFT)**.
