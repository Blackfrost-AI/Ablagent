# Upstream Model Notice — `zai-org/GLM-5.4`

This recipe pack does **not** redistribute any model weights. Pull pristine
upstream weights directly from Hugging Face:

- **Upstream Repository:** `zai-org/GLM-5.4`
- **Pinned Upstream Revision:** `cd20088dd857fdd2f08cf7a040e7d82a1133e32c`
- **Upstream License:** **GLM-5.4 License** (`Copyright (c) 2026 Z.AI`) — full
  verbatim bilingual text included in [`UPSTREAM-LICENSE.txt`](UPSTREAM-LICENSE.txt).
  Review Section 2 regarding the commercial Model-as-a-Service security review
  requirement for entities exceeding $10B aggregate 12-month revenue.
- **Layout:** `282` safetensors shards (`780.24 GB` weights, `118,980` tensors:
  native OCP MXFP8 `F8_E4M3` + `[1, 32]` `UE8M0` `weight_scale_inv`, LoopLM
  `78` physical layers / `106` effective depth slots + Layer-78 NextN MTP +
  24-layer ViT)

## Pre-Built Public Blackfrost Release (Exact Output of This Recipe)

- **Release Repository:** [`Blackfrost-Research/GLM-5.4-DERISKED`](https://huggingface.co/Blackfrost-Research/GLM-5.4-DERISKED)
- **Pinned Release Revision:** `100b653e5c986f2fda9adc7b44301a1b4f27b9dc`
- **License & Access:** GLM-5.4 License, public, ungated (`282/282` shards,
  `285/285` LFS objects, and `17/17` non-LFS files SHA-256 verified;
  `780,238,652,828` shard bytes; see
  [`evidence/hf_publish_verify_receipt.json`](evidence/hf_publish_verify_receipt.json))
