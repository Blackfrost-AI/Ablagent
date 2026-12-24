# Upstream Model Notice — `Qwen/Qwen3.8-Flash-Next`

This **zero-weight-mutation** Runtime Tensor Intervention (RTI) pack does
**not** redistribute or modify any model weights. Pull the unmodified base
checkpoint directly from Hugging Face:

- **Upstream Repository:** `Qwen/Qwen3.8-Flash-Next`
- **Pinned Upstream Revision:** `812d96e10a0dd82b69d749e868693698cf6c36daa`
- **Upstream License:** `qwen-community-1.0` (review the upstream `LICENSE` on Hugging Face)
- **Layout:** `144` files / `131` BF16 safetensors shards (`~338 GB`, kept read-only and immutable on disk)

The plugin applies exact per-request, CUDA-graph-safe residual steering at
SGLang's `_attn_combine` hook (`L10..L46`) keyed strictly by `cache_salt`
(`bf_rti:v1:a=<float>[;m=<float>]`), guaranteeing bit-exact `α = 0.0` identity
and native RadixCache KV/GDN isolation.
