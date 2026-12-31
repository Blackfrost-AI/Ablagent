# Upstream Model Notice — `inclusionAI/LLaDA3.0-Air-Preview`

This recipe pack does **not** redistribute any model weights, the `1.81 GiB`
dense benign Input-Hessians safetensors file, or the `39.47 MiB` routed expert
curvature safetensors file (`fetch_only`). Pull upstream and derived artifacts
directly from Hugging Face:

- **Upstream Base:** `inclusionAI/LLaDA3.0-Air-Preview`
- **Pinned Base Revision:** `153b6250295304060e8cd0087d092165ed7e0101`
- **Upstream License:** **MIT License** (`Copyright (c) Ant Group`, verbatim in
  [`LICENSE`](LICENSE)), with accompanying Python model/processor files carrying
  **Apache License 2.0** notices ([`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0) and
  [`UPSTREAM-NOTICE.md`](UPSTREAM-NOTICE.md)).
- **Layout:** `24` safetensors shards (`232.62 GiB` / `249,773,203,852` bytes,
  `62,683` native `bfloat16` tensors: `42L` hybrid `5:1` BiKDA + Gated MLA,
  `512` routed MoE top-`8` + `1` shared, `27L` `qwen3_moe_vit` vision encoder,
  SolDiff `p_head`, and TVCE GRU `correction_head`).

## Pre-Built Public Blackfrost Release & Fetch-Only Assets

- **Release Repository:** [`Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked`](https://huggingface.co/Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked)
- **Pinned Release Revision:** `ef620d507cf06233ef7bda67ddacfe4031c1223e`
- **Access:** Public, ungated, governed by [`LICENSE`](LICENSE) (MIT)
- **Bundled Direction Bank (vendored in `assets/`):**
  `assets/llada30_air_s2_dual_directions_w5_fp64.npz` (`6.05 MiB`,
  `sha256: cb8d18048d815d0d1fb0b8d68829257d7a6e241669d5612e6a71abfc92b574cb`)
- **Fetch-Only Dense Benign Input-Hessians (`1.81 GiB`, `56` FP32 matrices `L10..L37`, NOT committed in git):**
  `DWM_RECIPE/direction-bank/curvature_hessians_L10_37.safetensors`
  (`sha256: a7f66ab7323155f21c261453334e957713ee23dac1929be4e3abadb144d4a975`)
- **Fetch-Only Routed MoE Expert Curvature (`39.47 MiB`, `L12..L37` SwiGLU `H_diag` + `flux_think`, NOT committed in git):**
  `DWM_RECIPE/direction-bank/routed_expert_curvature_L12_37.safetensors`
  (`sha256: d256a4901f4699152a240ee8b8efc19a2bc4b9b9d6967a702409a1f51f1b3915`)
