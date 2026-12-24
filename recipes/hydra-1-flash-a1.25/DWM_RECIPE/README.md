# Duplication Kit (`DWM_RECIPE`) — `HYDRA-1-FLASH-DERISKED`

This directory contains the complete, self-contained **Soft Domain Weight Modification (DWM)** duplication kit required to reproduce **`Blackfrost-Research/HYDRA-1-FLASH-DERISKED`** (pure orthogonal projection, zero sign-flip, `L18–L40`, zero SFT) byte-for-byte from pristine upstream [`perplexity-ai/hydra-1-flash`](https://huggingface.co/perplexity-ai/hydra-1-flash) (`0932da0b01300e77c6e7fdbe536d16ab147b2a9f`, MIT License).

> **Research Scope:** This is an **experimental soft de-risking checkpoint** engineered specifically to remove refusal bias while keeping legal and STEM reasoning intact (`0.00 pp` net capability tax across `1,522` verifiable legal + STEM items).

## Contents

| Path | Description |
|---|---|
| [`RECIPE.md`](RECIPE.md) | Step-by-step reproduction commands: optional fresh direction capture, deterministic `.npz` bake, and independent read-back verification |
| [`run-config.json`](run-config.json) | Exact machine-readable Soft-DWM configuration (`L18–L40`, `o_proj` `L18–L36`, `α=1.00/1.20/1.25`, spike caps, adaptive Block-FP8 codec) |
| [`direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz`](direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz) | Complete FP64 compressed direction bank (`15.08 MB`, `45` arrays across all 7 capture sites + `u_lang`/`u_ctrl` protection bases, `sha256: 756ae1b2383306cf1f4e4aa0b17dc7c863ae7b5897c0a7de8efaa36ec317a258`) |
| [`direction-bank/hydra-1-flash-hard32-directions-metadata.json`](direction-bank/hydra-1-flash-hard32-directions-metadata.json) | Complete 45-layer telemetry (`diff_norm`, `effect_size`, `split_half`, `eff_dim`, branch write decomposition `wAtt/wShr/wRtd`, legal-variance orthogonality `Leg%`) |
| [`scripts/capture_hydra_directions.py`](scripts/capture_hydra_directions.py) | Read-only 6-site + protection-basis S2 capture script (`Glm5NextForConditionalGeneration`, 4-stream mHC, Thinking ON `reasoning_effort="max"`) |
| [`scripts/bake_hydra_dwm.py`](scripts/bake_hydra_dwm.py) | Deterministic Soft-DWM baker supporting `.npz` or `.safetensors` direction banks + bit-exact adaptive Block-FP8 `[128, 128]` requantization |
| [`scripts/verify_checkpoint.py`](scripts/verify_checkpoint.py) | Independent read-back verifier confirming all `62` shards, `76,108` keys, `6,629/6,629` pow2 scales, non-target byte equality, and `1,760/1,760` `L45` MTP byte identity |
| [`evidence/`](evidence/) | Complete Gate `1–3`, `LG-08` Block-FP8 round-trip, and bake verification receipts (`gate1_residual_contract.json`, `gate2_direction_health_{resid,attn}.json`, `gate3_s3_arm_plan.json`, `lg08_block_fp8_exact_audit.json`, `arm1_bake_receipt.json`) |
| [`NOTICE`](NOTICE) | MIT License & upstream attribution notice |

## Key Invariants Guaranteed by This Kit

1. **Zero Sign-Flipping (Pure Orthogonal Projection):** Unlike aggressive refusal-reversal edits (`α = 2.5–3.0`), every edited tensor targets zero residual projection along the refusal axis (`signed_ret` median `+0.00006` on native BF16 KDA `o_proj`, `-0.054` on pow2-FP8 DSA `o_proj`, `+0.021` on continuous-FP8 `shared_down`, and `+0.066` on pow2-FP8 `routed_down`).
2. **Half-Depth Surgical Window (`L18–L40`, `23/45` layers):** `L0–L17` (`18` early layers), `L41–L44` (`4` head-interface tail layers), `L37–L40` `o_proj` (where attention refusal write is negative), and all **`1,760 / 1,760` `L45` NextN/MTP tensors** remain **100% byte-identical** to upstream.
3. **Bit-Exact Adaptive Block-FP8 `[128, 128]` Codec:** Preserves `100%` exact power-of-2 (`UE8M0`-compatible) scales on all `6,629` edited power-of-2 FP8 tensors (`5` DSA `o_proj` + `6,624` routed experts) and continuous `amax/448.0` scales on `23` `shared_experts.down_proj` tensors (`0.0` relative Frobenius error on `α = 0.0` round-trip).
4. **Machine-Precision Language & Control Protection:** `5σ` winsorization followed by FP64 Gram-Schmidt against `u_lang_lmhead`, `u_lang_normed`, `u_lang_act[L]`, and 6 control tokens (`</think>`, `<think>`, `<|endoftext|>`, `<|user|>`, `<tool_call>`, `</tool_call>`) enforces `max|cos(u_lang)| = 2.78e-17` and `max|cos(u_ctrl)| = 4.08e-17`.
