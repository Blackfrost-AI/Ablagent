# Navigating architectures without guessing (`v0.2.0`)

A tensor name is not an architecture. Matching dimensions do not establish
compatible spaces. Always begin with read-only inspection (`ablagent inspect`)
and forward-pass contract verification (`skills/layer-geometry-gate/scripts/arch_residual_contract.py`).

## Read-only `ablagent inspect` (any checkpoint size)

```bash
ablagent inspect <HF URL, repo id, or local dir>
```

`src/ablagent/inspect_model.py` inspects **without downloading weight shards**:

- Local directories: reads `config.json`, `tokenizer_config.json`,
  `chat_template.jinja`, `model.safetensors.index.json`, or 8-byte `safetensors`
  headers directly.
- Remote Hugging Face repos: fetches metadata/index JSONs — **and supports
  single-shard remote HTTP Range header inspection** when no index JSON exists.
- Classifies `residual_write` surfaces vs. `input_side` projections,
  protected non-targets (`mtp.*`, `dfly_layers.*`, `.engram.*`, `visual.*`, `vision_*`, `audio_*`, `.ple.*`,
  norms, routers, hyper-connection markers), dtype/quant hints, CPU envelope fit,
  and sibling reference recipes.

## Adapter qualification contract

Every executable adapter declares `GraphSpec`, `SpaceSpec`, `WriterSpec`,
`SiteCoordinate`, exact capture timing, pre/post normalization semantics, codec
identity, and serving identity. Missing semantics fail closed (`UNSUPPORTED`).

---

## Architecture Families Covered in `v0.2.0` Recipes

### 1. LoopLM (looped physical layers — e.g., `GLM-5.4`, `Inkling-2`)

- **Key config fields:** `loop_cycles`, `loop_start_layer..loop_end_layer`, and
  loop-region gate tensors.
- **Byte-exact invariant:** Keep **all loop gates** byte-identical (`4/4` on
  [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md),
  plus `1,569/1,569` Layer-78 NextN MTP and `347/347` ViT).
- **Dual-circuit discovery:** A physical layer executed multiple times can hide
  a **secondary `<think>` refusal circuit (`r_think`)** inside routed SwiGLU
  experts even after dense editing clears surface refusals. Audit `r_think` and
  apply `routed_diagonal_curvature_update()` with 3-round error feedback
  (`L30–77`, `12,384` OCP MXFP8 matrices on `GLM-5.4`).
- **Reference packs:** [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md),
  [`inkling-2-mini-a2.5`](../recipes/inkling-2-mini-a2.5/README.md),
  [`inkling-2-small-a3.8`](../recipes/inkling-2-small-a3.8/README.md).

### 2. LatentMoE (3-writer decomposition — e.g., `Kimi-K3.1-Pro`, `Hy4.1-flash`)

- **Critical discovery:** Legacy 2-writer edits (`o_proj` +
  `shared_experts.down_proj`) miss **`routed_expert_up_proj`** — the native
  BF16 projection shared across all sparse routed experts (`896` MXFP4 experts
  on `Kimi-K3.1-Pro`, `512` BF16 LatentMoE experts on `Hy4.1-flash`) that
  expands latent expert outputs back into residual space.
- On [`kimi-k3.1-pro-curvature-3w`](../recipes/kimi-k3.1-pro-curvature-3w/README.md),
  3-writer S2 decomposition measured **`routed_expert_up_proj` carrying `57.7%`
  (`+143.32`) of total refusal flux**, vs. `23.2%` (`+57.68`) in `self_attn.o_proj`
  and `19.1%` (`+47.32`) in `shared_experts.down_proj`.
- On [`hy4.1-flash-curvature-bf16-arm8`](../recipes/hy4.1-flash-curvature-bf16-arm8/README.md)
  (Hybrid DSA/SWA + `4`-stream `iHC` + `512→1536` LatentMoE + `63.5B` Engram +
  `DFly2.1`), `routed_expert_up_proj` (`[3072, 1536]`) is the residual-stream
  exit while `routed_expert_down_proj` (`[1536, 3072]`) is the latent input
  bottleneck. Editing ONLY `50 / 1,968` residual-writer matrices across `L25–41`
  (`o_proj` skips `L36`, `~0.38%` of `220.27B` params) with 4-axis Curvature-Weighted
  DWM cut Rank-3 Val KL **`6.54×`** vs. Euclidean and left `1,918/1,968` keys —
  all `512×41` routed experts, all `63.5B` Engram tables (`0.00–0.07` refusal
  flux), all `441` ViT keys, and `DFly2.1` shard 132 — **100% byte-identical**.
- **Huge win for hybrid quantization:** Editing those `198` BF16 matrices across
  `L24–89` leaves **`497,142 / 497,340`** keys (all MXFP4 routed experts + MTP)
  100% byte-identical!
- Also note: `NemoChonk-Flash-422B` and `NemoChonk-Nano-95B` similarly leave
  `73,728` / `57,344` MXFP4 routed experts untouched while editing
  `routed_expert_up_proj` + `shared_experts.w2` + `wo`.

### 3. Multi-stream Hyper-Connections (`mHC` — e.g., `Qwen4-35B-A3B`, `DeepSeek-V4.1`)

- **Protected non-targets:** `hc_combine`, `mlp_hyper_connection`,
  `attn_hyper_connection`, `hyper_connection`, `hc_head`, `hc_scale` are
  **strictly protected non-targets** in `inspect_model.py` (`_MHC_MARKERS`).
- **Capture traps (`LG-02`, `LG-03`):**
  - Never pool across an unweighted stream mean — verify `hc_head` stream share
    (`>= 15%`).
  - Never multiply raw un-sigmoided `injection_logits` — call the model's exact
    `hc_combine` / `mhc_shifted_post_pre` kernel and assert `rel_err < 1e-3`
    (`cos(d_mlp, X_mean) > -0.95`).
- **Reference packs:** [`qwen4-35b-a3b-arm1`](../recipes/qwen4-35b-a3b-arm1/README.md),
  [`deepseek-v4.1-flash-1214-curvature-v2`](../recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md).

### 4. GDN + DSA / KDA + Global MLA / SWA + Global-NoPE Hybrids (`HYDRA-1-FLASH`, `Kimi-Linear-48B`, `NemoChonk`, `Muse-Glimmer-1.5`)

- Hybrids alternate fast linear/sliding-window layers (GDN, KDA, SWA) with
  sparse/full global attention layers (DSA, QSA, Global MLA, Global-NoPE).
- Global layers carry long-context prompt attention across `<think>` chains and
  can exhibit extreme benign input Hessian anisotropy (up to **`249,558×`** at
  `L26` Global MLA on [`kimi-linear-48b-curvature-bf16-d6`](../recipes/kimi-linear-48b-curvature-bf16-d6/README.md)):
  **never over-cap Global layers** (`alpha_eff < 0.80` chokes derefusal, `LG-06`),
  use FP64 Curvature-Weighted DWM (`rho=10.0`) with dual-boundary
  `orth([r_think, r_native]) ⊥ Q_prot` when a model supports both thinking and
  native-Instruct boundaries, and protect draft-model tap layers (e.g., `L48–51`
  incl. `DFlash-2` tap `L49` on [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md)).
- Note mixed codecs across branches in the same model (e.g.,
  [`hydra-1-flash-a1.25`](../recipes/hydra-1-flash-a1.25/README.md): BF16 GDN
  `out_proj` + FP8 `[128,128]` DSA `o_proj` + FP8 shared & routed `down_proj`).

### 5. Dense Residual Networks & Multimodal Models

- Dense CPU `dense_out_in` `safetensors` (`llama`/`qwen`/`mistral`/`gemma`) fit
  the CLI `--executor real` envelope (`≤ ~900 MiB` float32 surface). `Conv1D`
  families (`gpt2`/`gpt_neo`/`gptj`) fail closed at intake.
- On multimodal models (`ViT`, `Pixtral`, omni), keep all vision/audio encoders
  byte-identical **and include `multimodal_spans` embeddings in `Q_prot`**
  (`max_leak < 1e-12`) to prevent spurious image/video tool calls.

### 6. Quantized & Fused Formats

Do not infer codec semantics from file extensions. Use `src/ablagent/codecs.py`
(`MXFP8Block32Codec`, `FP8Block32x32Codec`, `MXFP4Block32Codec`, `GGUFQ4KCodec`)
or pack-verified codecs with `shrunk_blocks == 0`, `nonfinite_count == 0`, and
`alpha0_bit_exact == true`. See [DWM across precision and quantization formats](formats.md),
[EXL3 + Block-FP8 adapter](exl3-blockfp8.md), and
[EXL3 native editing](exl3-native-editing.md).

## Negative results to retain

- A zero/null intervention is a result — never copy a sibling recipe's `alpha`.
- Magnitude rankings are correlational, not causal proof.
- Structural/round-trip verification does not prove behavioral efficacy.
