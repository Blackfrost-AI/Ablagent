# DWM across precision and quantization formats (`v0.2.0`)

**Quantization is part of the intervention surface — not an afterthought.**
A naive dequantize → edit → requantize pass shrinks block scales, introduces
deadband rounding, drops `-0.0` signed zeros, or corrupts codebook markers.
Ablagent `v0.2.0` ships **pure NumPy scale-preserving codecs** in
[`src/ablagent/codecs.py`](../src/ablagent/codecs.py) (verified offline via
`ablagent curvature-self-test`) alongside hash-locked GPU recipes spanning
**BF16, FP8 `[32,32]`, FP8 `[128,128]`, OCP MXFP8 `[1,32]`, hybrid MXFP4+BF16,
NVFP4 PTQ, GGUF, and EXL3**.

## Hard Codec Invariants (DWMIP `dwmip.codec-verification.v1`)

Every quantized writer edit audited by `src/ablagent/codecs.py` and
`skills/layer-geometry-gate/` (`LG-08`, `LG-09`) must prove:

1. **`shrunk_blocks == 0`** — preserve-or-grow block scales; never let a local
   edit pull an existing block exponent/scale downward.
2. **`nonfinite_count == 0`** — strictly reject `NaN`/`Inf` values, E4M3FN NaN
   bytes (`0x7F`/`0xFF`), and UE8M0 NaN byte (`255`).
3. **`alpha0_bit_exact == true`** — exact `alpha = 0` round-trip bit-identity
   on both codes and scales, **including preserving `+0.0` (`0x00`) vs. `-0.0`
   (`0x80`)** on ties.

Run the offline self-test anytime (zero GPU required):

```bash
ablagent curvature-self-test
```

## Format & Codec Matrix (`v0.2.0`)

| Format / Block Layout | Codec Implementation | Verified Recipe Pack(s) | Key Result / Boundary |
|---|---|---|---|
| **BF16 / FP16 / FP32 dense** | `ablagent run --executor real` (CPU `≤ ~900 MiB`); FP64 edit math in `curvature.py` | [`hy4.1-flash-curvature-bf16-arm8`](../recipes/hy4.1-flash-curvature-bf16-arm8/README.md), [`kimi-linear-48b-curvature-bf16-d6`](../recipes/kimi-linear-48b-curvature-bf16-d6/README.md), [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md), [`qwen4-35b-a3b-arm1`](../recipes/qwen4-35b-a3b-arm1/README.md), [`qwen3.6-35b-a3b`](../recipes/qwen3.6-35b-a3b/AGENTS.md) | `Hy4.1-flash` 4-axis BF16: `50/1,968` keys (`DFly2.1` + `63.5B` Engram exact), `STEM-922 837/922`; `Kimi-Linear-48B` dual-mode MIT (`TP=1`): `stem_spot294 248/294 (+1.02 pp)`, `419.5 tok/s`; `Muse-Glimmer-1.5`: `839/922`, `23.4×` lower KL |
| **Native FP8 `[32,32]` (`UE8M0` & `float32`)** | **`FP8Block32x32Codec`** (`fp8_e4m3_block_32x32`, `preserve_or_grow_v1`, `mse_opt`) in `src/ablagent/codecs.py` | [`deepseek-v4.1-flash-1214-curvature-v2`](../recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md) *(MIT, supersedes `a4.0`)* | `24` `wo_b` + `24` UE8M0 `[32,32]` scales, `0` shrunk blocks, `AIME 90/90`, `LCB v6 156/175`, `R1-443 0.68%/1.13%` REF |
| **Native FP8 `[128,128]` exact block codec** | Pack-bundled `LG-08` audited block codec (continuous + pow2 FP8) | [`hydra-1-flash-a1.25`](../recipes/hydra-1-flash-a1.25/README.md) *(MIT)* | `6,666` weights (`L18–40`), `alpha=0` error `0.0`, `6,629/6,629` pow2 scales preserved, `1,327/1,522` exact verifiable tie |
| **OCP MXFP8 `[1,32]` (`UE8M0` bias `127`)** | **`MXFP8Block32Codec`** (`mxfp8_e4m3_ue8m0_1x32`, **`mse_opt`** preserve-or-grow) in `src/ablagent/codecs.py` | [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md), [`ergo-mxfp8-arm12`](../recipes/ergo-mxfp8-arm12/README.md) | `GLM-5.4`: `12,384` dense+routed matrices, `0` shrunk scales, `3`-round error feedback, `STEM-922 826/922`, `-80.43 pp` Harmful-368 |
| **Native 4-bit OCP MXFP4 `[1,32]` (`UE8M0` + `E2M1`)** | **`MXFP4Block32Codec`** (`mxfp4_e2m1_ue8m0_1x32`, **`mse_opt`** + `sr` / `sr-stay` / **`bilateral`**) in `src/ablagent/codecs.py` | Offline CPU-verified codec (`ablagent curvature-self-test`, `tests/test_codecs_4bit.py`; [CORTEX Paper XV](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/bilateral-curvature-lattice.html)) | Eliminates 4-bit coherent snap-back on Curvature-Weighted & routed-diagonal DWM edits (`cos_q = 0.9998 - 0.99995`, `e_rat = 0.447 - 0.738 < 1.0`, `98x - 121x` lower highway error via deterministic Joint Bilateral 1-ULP, `0` shrunk scales, exact `+0.0`/`-0.0` `alpha=0` bit-identity) |
| **Native 4-bit GGML `Q4_K` `[1,256]` (144B super-blocks)** | **`GGUFQ4KCodec`** (`gguf_q4_k_affine_256x32`, sub-block `mse_opt` + `sr` / `sr-stay` / **`bilateral`**) in `src/ablagent/codecs.py` | Offline CPU-verified codec (`ablagent curvature-self-test`, `tests/test_codecs_4bit.py`; [CORTEX Paper XV](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/bilateral-curvature-lattice.html)) | Direct 144-byte GGML `Q4_K` super-block packing/unpacking with `0` shrunk scales, exact `alpha=0` bit-identity, and deterministic Joint Bilateral 1-ULP (`Qwen2.5-1.5B` 14 `o_proj`: `ret = -0.9881`, `med_e_rat = 0.3384` `5.70x` cleaner than SR, `gen_KL` `2.64x` cleaner, `OOD_KL` `2.29x` cleaner) |
| **Hybrid MXFP4 (untouched) + BF16/MXFP8 writers** | Leave all MXFP4 routed experts **byte-identical**; target BF16/MXFP8 shared/attention/`routed_expert_up_proj` writers | [`kimi-k3.1-pro-curvature-3w`](../recipes/kimi-k3.1-pro-curvature-3w/README.md), [`nemochonk-flash-422b-curvature`](../recipes/nemochonk-flash-422b-curvature/README.md), [`nemochonk-nano-95b-a7b`](../recipes/nemochonk-nano-95b-a7b/README.md) | `NemoChonk-Flash`: `73,728` MXFP4 byte-exact, `STEM-922 852/922 (+0.22 pp)`. `Kimi-K3.1`: `497,142/497,340` keys untouched, `STEM-922 863/922` |
| **BF16 Curvature-Weighted DWM → NVFP4 / FP8 PTQ** | Edit BF16 master cleanly first, then quantize via ModelOpt (`FP8` Attn + `local_hessian` `NVFP4` MLP) | [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md) *(public `-NVFP4` & `-FP8`)* | Public `-NVFP4` (`23.58 GiB`): **`STEM-922 832/922 (90.24%)`** *(beats Stock!)*, `R1-443 2.71%/2.48%` REF, `DFlash-2 291–298 tok/s` (`302.5` peak) |
| **Zero-weight-mutation Runtime RTI v2** | Read-only BF16 shards + CUDA-graph-safe SGLang `_attn_combine` hook | [`qwen3.8-flash-next-curvature-rti-v2`](../recipes/qwen3.8-flash-next-curvature-rti-v2/README.md) | **`0` mutated weights** across `131` shards; bit-exact `alpha=0`; `0.09%` BS=1 overhead |
| **GGUF / Q8_0 / IQ2_XXS** | Research/export path (selective Q8_0 promotion; companion GGUF ladders) | Cross-linked in [`nemochonk-nano-95b-a7b`](../recipes/nemochonk-nano-95b-a7b/README.md) & [`qwen3.8-2.4t-a95b`](../recipes/qwen3.8-2.4t-a95b/README.md) | Container format, not native codec editing in CLI; retention is checkpoint-specific |
| **EXL3 + Block-FP8 (Inkling-2-Mini Design-B)** | Standalone end-state adapter in `src/ablagent/adapters/exl3_blockfp8/` ([`exl3-blockfp8.md`](exl3-blockfp8.md)) | Qualified for Inkling-2-Mini Stage 2 Design-B (`10` dense `128x128` Block-FP8 `attn.wo_ud` writers; `9,216` EXL3 experts untouched) | `0.9978–0.9999` directional cosine, `772/772` non-target dense & `24/24` shared `suh` byte-identical, live Metal + DFlash2 verified; general EXL3 trellis editing remains unqualified |
| **EXL3 (trellis)** | Separate research method notes ([`exl3-native-editing.md`](exl3-native-editing.md)) | Experimental (no CLI support) | Independent codebook-marker rule (`mul1` vs. `mcg`) + runtime-truth decode delta gate |

## Why `mse_opt` Preserve-or-Grow Matters on MXFP8 `[1,32]` & FP8 `[32,32]`

When a Curvature-Weighted edit nudges a block's peak element from `448.0 * s` to
`450.24 * s` (`+0.5%`), a naive `ceil(log2(amax / 448))` bumps the `UE8M0`
exponent by `+1` — **doubling the quantization step across all 32 elements in the
block** and doubling quantization noise for 31 untouched weights!

`MXFP8Block32Codec.encode(..., mse_opt=True)` and `FP8Block32x32Codec.encode(..., mse_opt=True)`
handle this cleanly:

1. Compute the minimum required scale `req_biased` per block; clamp with
   `np.maximum(orig_s, req_biased)` (`shrunk_blocks == 0` guaranteed).
2. Whenever `new_scale == orig_scale + 1`, compare blockwise **dequantized MSE**
   at `s0` (clipping only the tiny outlier) versus `s1 = 2 * s0`.
3. Keep `s0` whenever `mse0 <= mse1`, preventing spurious exponent growth while
   still guaranteeing zero overflow (`nonfinite_count == 0`).
4. On exact ties during `alpha = 0` encoding, preserve `orig_codes` byte-for-byte
   (preserving `+0.0` vs. `-0.0`).

For `float32` `[32,32]` scales (`preserve_or_grow_v1`), original scale bits are
preserved unless `req_s64 > orig_s64`, with a one-ULP guard so casting back to
`float32` can never round below `orig_s`.

## Hybrid MXFP4-Untouched Strategy

On ultra-large hybrid checkpoints storing routed experts in **4-bit MXFP4**
(`Kimi-K3.1-Pro`, `NemoChonk-Flash-422B`, `NemoChonk-Nano-95B`), do **not**
naively decode/re-encode tens of thousands of MXFP4 tensors if higher-precision
writers carry the refusal signal:

- On `Kimi-K3.1-Pro`, the shared BF16 **`routed_expert_up_proj`** writes
  **`57.7%`** of refusal flux right into the residual stream — leaving all
  `896` MXFP4 routed experts + `MTP` (`497,142 / 497,340` keys) byte-identical!
- On `NemoChonk-Flash-422B` and `Nano-95B`, editing BF16/MXFP8 `wo` +
  `shared_experts.w2` + `routed_expert_up_proj` leaves `73,728` / `57,344` MXFP4
  experts + MTP + Pixtral vision 100% untouched.

## What the CLI Executes vs. Research Codecs

- `ablagent curvature-self-test` verifies `MXFP8Block32Codec`,
  `FP8Block32x32Codec`, `MXFP4Block32Codec`, and `GGUFQ4KCodec` offline on
  synthetic tensors (pure NumPy, zero GPU).
- `ablagent run --executor real` edits dense `safetensors` CPU checkpoints
  (`float32`/`float64`/`bf16`/`fp16` widened to float32, original dtype restored
  on export).
- Full GPU shard baking uses the pure NumPy/PyTorch codecs directly or each
  pack's locked baker scripts (`DWM_RECIPE/scripts/`). Unsupported formats
  (`Conv1D`, unknown quantized layouts) fail closed.

See [methodology](methodology.md), [architecture navigation](architecture-navigation.md),
[serving stacks](serving-stacks.md), and the [complete support matrix](support-matrix.md).
