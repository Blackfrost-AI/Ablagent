# Upstream Model Notice — `deepseek-ai/DeepSeek-V4.1-Flash-1214`

This recipe pack does **not** redistribute any model weights. To reproduce the
DWM checkpoint, pull the unmodified upstream checkpoint directly from Hugging
Face:

- **Upstream Repository:** `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- **Pinned Upstream Revision:** `8108c1f477ea07125394e8be834696f6f9b13cfe`
- **Upstream License:** MIT License (permissive, public, ungated)
- **Size & Layout:** `48` safetensors shards (`510,296,712,944` bytes / `510.30 GB`,
  `96,085` tensors: native hybrid MXFP4 routed/DSpark experts + FP8 E4M3FN
  `[32, 32]` UE8M0 attention/dense/Engram + BF16/FP32, `2,401` MTP/DSpark tensors)

Verify your local pull against `evidence/s0_source_manifest.json` before
running S2 capture or S3 overlay baking.

## Pre-Built Public Blackfrost Release (Exact Output of This Recipe)

If you want the pre-built, publicly verified `48`-shard weights produced
byte-for-byte by this exact `α = 4.0` recipe (with zero SFT), download directly
from Hugging Face:

- **Release Repository:** [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **Pinned Release Revision:** `aa4197369d1c97db667bf5ae2f0cdd40b8489311`
- **License & Access:** MIT License, public, ungated (`48/48` shards and
  `58/58` LFS objects independently verified; see `evidence/hf_publish_verify_receipt.json`)

This exact checkpoint is also hosted with Zero Data Retention (ZDR), native
`1,048,576` context, and DSpark 5-token speculative decoding on the
**[Blackfrost AI API](https://blackfrostai.com)**.
