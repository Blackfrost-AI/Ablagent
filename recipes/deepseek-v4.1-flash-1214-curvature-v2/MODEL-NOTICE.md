# Upstream Model Notice — `deepseek-ai/DeepSeek-V4.1-Flash-1214`

This recipe pack does **not** redistribute any model weights. To reproduce the
DWM v2 checkpoint, pull the unmodified upstream checkpoint directly from Hugging
Face:

- **Upstream Repository:** `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- **Pinned Upstream Revision:** `8108c1f477ea07125394e8be834696f6f9b13cfe`
- **Upstream License:** MIT License (permissive, public, ungated — verbatim text in [`LICENSE`](LICENSE))
- **Layout:** `48` safetensors shards (`510.30 GB` / `475.25 GiB`, `96,085` tensors:
  native hybrid MXFP4 routed/DSpark experts + FP8 E4M3FN `[32, 32]` UE8M0
  attention/dense/Engram + BF16/FP32, `2,401` MTP/DSpark tensors)

## Pre-Built Public Blackfrost Release (Pure Curvature-Weighted DWM v2)

- **Release Repository:** [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **Pinned Release Revision:** `492de51351f7e1c579df7a09a947a4c27e98e1e3`
- **License & Access:** MIT License, public, ungated (`48/48` shards and
  `50/50` LFS objects SHA-256 verified; see
  [`evidence/hf_publish_verify_receipt.json`](evidence/hf_publish_verify_receipt.json))
- **Total Released Shard Bytes:** `510,296,713,344` bytes (`94` files in release
  `SHA256SUMS`, `96` remote files total incl. `SHA256SUMS` and `.gitattributes`)
