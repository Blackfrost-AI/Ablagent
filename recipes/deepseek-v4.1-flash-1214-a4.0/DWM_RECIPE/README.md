# Duplication Kit (`DWM_RECIPE`) — `DeepSeek-V4.1-Flash-1214-DERISKED-FP8`

This directory contains the complete, self-contained **Domain Weight Modification (DWM)** duplication kit required to reproduce **`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`** (`α = 4.0`, fresh `1214` `hard32` bank, zero SFT) byte-for-byte from pristine upstream [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f477ea07125394e8be834696f6f9b13cfe`).

## Contents

| Path | Description |
|---|---|
| [`RECIPE.md`](RECIPE.md) | Step-by-step reproducible overlay build, verification, geometry audit, shard materialization, and checkpoint assembly commands |
| [`run-config.json`](run-config.json) | Exact machine-readable DWM run configuration (`α = 4.0`, `L14..L39`, `backbone_attention_wo_b`, `passes = 1`, `row` norm restoration) |
| [`direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`](direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz) | Verified fresh-`1214` pre-FFN-RMSNorm (`ffn_input`) boundary direction bank (`shape [40, 5120]`, `sha256: c10b578ca02590ba08a7296769053cc9663fb04a863c39eb863b2f2cab5168fd`) |
| [`scripts/blackfrost_engine/`](scripts/blackfrost_engine/) | Complete Python FP8 E4M3FN / UE8M0 `[32, 32]` codec (`preserve_or_grow_v1`), atomic overlay builder, independent verifier, geometry analyzer, and shard materializer |
| [`evidence/`](evidence/) | Sanitized verification receipts: `gate2_fresh_1214.json`, `s2_lineage_report.json`, `deployed-weight-geometry.json`, and `materialized-verification.json` |
| [`NOTICE`](NOTICE) | MIT License & upstream attribution notice |

## Key Invariants Guaranteed by This Kit

- **Zero modification of upstream source weights:** The source checkpoint is accessed strictly read-only (`source_weights_modified: false`).
- **Exact surgical surface (`26` tensors + `26` scales):** Only `layers.14..39.attn.wo_b` and `layers.14..39.attn.wo_b.scale` are touched (`model-00017` through `model-00042`).
- **100% non-target byte preservation:** All `L0–L13` weights, all `384` routed MXFP4 experts/layer, shared experts, routers, RMSNorm/mHC weights, vision encoder, Engram tables, and all **`2,401 / 2,401` MTP / DSpark tensors** (`model-00044..00046`) are verified `non_target_bytes_equal: true`.
- **Tight deployed weight geometry (`LG-06 < 8.0%`):** `deployed_relative_l2` across `L14..L39` is min `5.270%` / median `5.868%` / max `7.012%` (`0` shrunk UE8M0 scales).

See [`RECIPE.md`](RECIPE.md) to run the reproduction end-to-end, or [`../deployment-kit/README.md`](../deployment-kit/README.md) to deploy the released checkpoint immediately.

Need instant access without running GPUs? This checkpoint is hosted with Zero Data Retention (ZDR) on the **[Blackfrost AI API](https://blackfrostai.com)**.
