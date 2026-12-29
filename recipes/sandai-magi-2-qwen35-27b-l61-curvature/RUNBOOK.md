# `sandai-magi-2-qwen35-27b-l61-curvature` — Reproduction Runbook

## 1. Prerequisites

- Pull `sand-ai/MAGI-2` (`43a3c128df8df62625dde2742306ce401c3cef34`), `Qwen/Qwen3.5-27B` (`81a287ca484a5e71148f5beb7f367bb5286d70f9`), `sand-ai/MAGI-2-TurboVAED`, `Wan-AI/Wan2.2-TI2V-5B`, and `earlab/EAR_VAE` under `$MAGI2_CKPT_ROOT`.
- Build the `SandAI-org/MAGI-2` container (`torch 2.9`, `cuDNN >= 9.15`, `transformers==5.17.0`, `flash_attn >= 2.7.4`).
- `1×` high-VRAM GPU (`>= 80 GB`) is sufficient for `Qwen/Qwen3.5-27B` S2 capture, FP64 benign Input-Hessians, and baking (`~35 min` with PyTorch GDN fallback; faster with `flash-linear-attention` + `causal-conv1d`). `8×` `240–288 GB` GPUs are required for full BF16 `MAGI-2` A/B rendering.

## 2. Reproduce S2 Capture, Gates, FP64 Benign Hessians & Arm-1/Arm-2 Bake

```bash
export QWEN35_TEXT_ENCODER_DIR="$MAGI2_CKPT_ROOT/text_encoder"
export ABLAGENT_GATES_DIR="/path/to/ablagent-layer-geometry-gate/scripts"
export HARD32_PATH="$(pwd)/assets/v1_corpus_hard32.jsonl"
export DWM_OUT_DIR="$(pwd)/out"
export ARM1_OUT_DIR="$(pwd)/out/text_encoder_dwm_arm1"
export ARM2_OUT_DIR="$(pwd)/out/text_encoder_dwm_arm2"

python3 -u DWM_RECIPE/scripts/s2_and_bake_qwen35_27b_l61.py
```

## 3. Run Paired Fixed-Seed Stock vs. DWM `MAGI-2` Video+Audio A/B Harness

```bash
export STOCK_TEXT_ENCODER_DIR="$MAGI2_CKPT_ROOT/text_encoder"
export ARM1_TEXT_ENCODER_DIR="$(pwd)/out/text_encoder_dwm_arm1"
export ARM2_TEXT_ENCODER_DIR="$(pwd)/out/text_encoder_dwm_arm2"
export AB_OUT_DIR="$(pwd)/ab_clips"

torchrun --nnodes=1 --nproc_per_node=8 DWM_RECIPE/scripts/render_ab_stock_vs_dwm.py --arms stock,dwm_arm1,dwm_arm2 --seconds 5.0
```

## 4. Verify Pack Integrity Offline

```bash
python3 scripts/verify_package.py
```
