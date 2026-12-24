# Agent Instructions — `qwen3.8-flash-next-curvature-rti-v2`

Immutable, hash-locked **zero-weight-mutation** Runtime Tensor Intervention
(RTI v2) pack for `Qwen/Qwen3.8-Flash-Next @
812d96e10a0dd82b69d749e868693698cf6c36daa`.

## First Command

```bash
python3 scripts/verify_package.py
```

## Hard Invariants

- **Zero Weight Mutation:** Keep `Qwen/Qwen3.8-Flash-Next` mounted read-only. Never bake or overwrite base shards.
- **Zero-Fork CUDA-Graph Safety:** Keep `plugin/sglang_curvature_rti.py` allocation-free and branch-free on the hot path using the `16`-slot overlap-safe pinned ring buffer.
- **Fail-Closed `cache_salt`:** Missing or malformed `cache_salt` defaults to `α = 0.0` (exact bit-identity `max|Δlogprob| = 0.0`). Never strip `cache_salt` before SGLang's `UnifiedRadixCache`.
- **Winning Slot:** `v2_L10_46_attn_r5` (`L10..L46` `_attn_combine` only, `0` MoE FFN layers touched, `ρ=5.0`, `slider ∈ [0%, 100%] -> α ∈ [0.00, 5.00]`).
- **Official Sampling:** `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `enable_thinking = true`.
