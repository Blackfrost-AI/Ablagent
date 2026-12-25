# Upstream Model Notice — `moonshotai/Kimi-Linear-48B-A3B-Instruct`

This recipe pack does **not** redistribute any model weights. Pull pristine
upstream weights directly from Hugging Face:

- **Upstream Repository:** [`moonshotai/Kimi-Linear-48B-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)
- **Pinned Upstream Revision:** `e1df551a447157d4658b573f9a695d57658590e9`
- **Upstream License:** **MIT License** (`Copyright (c) 2025 Moonshot AI`, standard MIT)
- **Layout:** `20` safetensors shards (`98.25 GB` native BF16 weights, `20,493`
  tensors: `27` layers, `H=2304`, `vocab=163,840`, 3:1 hybrid `20` KDA linear
  attention + `7` Global MLA NoPE layers `L3,7,11,15,19,23,26`, `L0` dense MLP +
  `L1–L26` MoE with `256` routed experts `top-8` + `1` shared expert, zero MTP).

## Reproduction Mode

This pack ships the exact `3.60 MB` FP64 dual-mode direction & `Q_prot` bank
(`assets/kimi_linear_48b_d6_dual_directions_fp64.npz`, `sha256: d6aa95e30ed0...`)
plus all S2 Hessian capture, dual-mode Pareto, and S3 pristine-origin baking
scripts (`DWM_RECIPE/scripts/`) so anyone with `1×` high-VRAM GPU (or `2× 80 GB`)
can reproduce the exact `Arm D6` derivative directly from upstream MIT weights.
