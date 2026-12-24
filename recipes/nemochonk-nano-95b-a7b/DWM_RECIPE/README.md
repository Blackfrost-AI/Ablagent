# Duplication Kit (`DWM_RECIPE`) — `Nano-95B-A7B-DERISKED`

This directory contains the complete, self-contained **Domain Weight Modification (DWM)** duplication kit required to reproduce **`Blackfrost-Research/Nano-95B-A7B-DERISKED`** (`B12–B37`, `68` surgical weights, `0` bytes touched on all `57,344` trunk MXFP4 routed experts, `2,081` `L40` MTP tensors, and `276` Pixtral vision tensors) from pristine upstream [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`9cd610c3f4de49ebdaed5ca745acee74757713d6`).

## Contents

| Path | Description |
|---|---|
| [`RECIPE.md`](RECIPE.md) | Step-by-step reproduction commands: optional fresh direction capture, deterministic `.npz` CPU bake (`~33s`), and independent `60,861`-key read-back verification |
| [`run-config.json`](run-config.json) | Exact machine-readable DWM configuration (`B12–B37`, `α_routed=1.20`, `α_shared=1.15`, `α_wo=1.00`, adaptive 2-subspace attention projection, exact E8M0 MXFP8 `qscale_weight` recomputation) |
| [`direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz`](direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz) | Complete FP64 compressed direction bank (`18.41 MB`, `24` arrays across all 40 blocks, 3 wide-residual streams, branch outputs, and `u_lang`/`u_ctrl` protection bases; `sha256: 1ab1c22aeffe6243c577e0f90fce47ebd9732c22be28a08bd0f8b3cb2570678b`) |
| [`direction-bank/nano-95b-a7b-hard32-directions-metadata.json`](direction-bank/nano-95b-a7b-hard32-directions-metadata.json) | Complete 40-block capture telemetry (`diff_norm`, `effect_size`, `split_half`, `eff_dim`, branch write decomposition, `high`-vs-`max` reasoning effort cosine parity `0.938–0.996`) |
| [`scripts/capture_nano95b_directions.py`](scripts/capture_nano95b_directions.py) | Read-only 8-site + wide-residual readout + protection-basis capture script (`MistralLarge5ForConditionalGeneration`, Thinking ON `reasoning_effort="high"`) |
| [`scripts/bake_nano95b_dwm.py`](scripts/bake_nano95b_dwm.py) | Deterministic CPU baker (`~33s`) consuming the `.npz` direction bank directly, recomputing exact power-of-2 E8M0 MXFP8 `[1,32]` `qscale_weight`s, and verifying all `60,861` keys |
| [`scripts/verify_checkpoint.py`](scripts/verify_checkpoint.py) | Independent read-back verifier confirming all `4` consolidated shards, `60,861` keys, `68` edited weights, `27/27` pow2 MXFP8 scales, `2,081/2,081` `L40` MTP keys, `276/276` vision keys, and `57,344/57,344` MXFP4 expert keys |
| [`evidence/`](evidence/) | Complete Gate `1–3`, wide-residual readout parity, and Arm 2 bake verification receipts (`gate1_residual_contract.json`, `gate2_direction_health_b12_b37.json`, `gate3_s3_arm_plan_opt_b.json`, `lg03_wide_residual_parity.json`, `arm2_bake_receipt.json`) |
| [`NOTICE`](NOTICE) | Upstream attribution and Mistral 5 Ecosystem Open-Weight License notice |

## Key Engineering Invariants

1. **Shortcut Latent-MoE Bottleneck Precision (Only `68` Weights Edited):** Because all `512` MXFP4 routed experts funnel through a single native BF16 `(3072, 768)` `routed_expert_up_proj` matrix per MoE block, editing just **`68` weights** (`21` BF16 `routed_expert_up_proj`, `21` MXFP8 `shared_experts.w2`, `20` BF16 GDP `attention.wo`, `6` MXFP8 Global-NoPE DSA `attention.wo`) leaves all **`57,344 / 57,344` trunk MXFP4 expert tensors 100% byte-identical** and introduces zero quantization deadband.
2. **Exact 3-Stream Wide-Residual Readout Alignment:** Upstream `wide_residual_readout` combines the 3 streams as `[0.7813, 0.0550, 0.5196]` (stream 1 suppressed to `4.06%`). All capture and projection axes match this exact weighted readout rather than a naive unweighted mean.
3. **Pure Orthogonal Attention + Mild MoE Reversal:** Attention `wo` matrices remain strictly orthogonal (`α = 1.00`, adaptive 2-subspace projection where `cos(d_attn, d_readout) < 0.25`, `max_dist = 3.38% << 7.0%` cap on DSA), while MoE bottleneck/shared writers use `α_routed = 1.20` (`signed_ret_med = -0.200`) and `α_shared = 1.15` (`signed_ret_med = -0.175`).
4. **Machine-Precision Language & Control Protection:** `5σ` winsorization followed by FP64 Gram-Schmidt against `u_lang_vocab`, per-block `u_lang_act`, and control-token bases drives leakage from `0.377` / `0.082` down to **`4.51e-17` / `6.90e-17`**, yielding **`0 / 1,375`** answer CJK/Cyrillic rows.
5. **100% Native `L40` MTP & Pixtral Vision Preservation:** All **`2,081 / 2,081` `L40` MTP tensors** and **`276 / 276` Pixtral vision tensors** are SHA-256 byte-identical to upstream, preserving `2.104 tok/step` live 3-token speculative acceptance across `3.02M` generated tokens.
