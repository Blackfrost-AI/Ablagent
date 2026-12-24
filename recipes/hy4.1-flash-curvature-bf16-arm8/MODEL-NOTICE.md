# Upstream Model Notice — `tencent/Hy4.1-flash`

This recipe pack does **not** redistribute any model weights. Pull pristine
upstream weights directly from Hugging Face:

- **Upstream Repository:** `tencent/Hy4.1-flash`
- **Pinned Upstream Revision:** `0db369642c550cab91645d0c4a6bc1739da2ac0c`
- **Upstream License:** **Tencent Hy License, Version 1.0** — full verbatim
  text included in [`UPSTREAM-LICENSE.txt`](UPSTREAM-LICENSE.txt). Review
  Section 10 regarding additional commercial terms for large Model-as-a-Service
  businesses.
- **Layout:** `132` safetensors shards (`440.55 GB` native BF16 weights, `1,968`
  tensors: `42`-layer Hybrid `12` DSA / `30` SWA + `4`-stream `iHC` +
  `512->1536` LatentMoE + `63.5B` Engram + `0.85B` `DFly2.1` speculative head
  isolated in `model-00132-of-00132.safetensors` + SigLIP2 ViT)

## Pre-Built Public Blackfrost Release (Exact Output of This Recipe)

- **Release Repository:** [`Blackfrost-Research/Hy4.1-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Hy4.1-flash-DERISKED)
- **Pinned Release Revision:** `7b551c3bd6fea8db2df37846b3c4be3c26a1dd17`
- **License & Access:** Tencent Hy License, Version 1.0, public, ungated
  (`132/132` shards, `133/133` LFS objects, and `19/19` non-LFS files SHA-256
  verified; `440,533,923,756` shard bytes; `DFly2.1` shard 132 SHA-256
  `0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172` byte-exact; see
  [`evidence/hf_publish_verify_receipt.json`](evidence/hf_publish_verify_receipt.json))
