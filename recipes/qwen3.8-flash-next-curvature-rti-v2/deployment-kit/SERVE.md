# Serving Reference (`SERVE.md`) — `Qwen3.8-Flash-Next` Curvature-Weighted RTI v2

## 1. Runtime Contract (Zero Weight Mutation, Zero SGLang Fork)

- **Base Model:** `Qwen/Qwen3.8-Flash-Next @ 812d96e10a0dd82b69d749e868693698cf6c36daa` (mounted read-only)
- **Runtime Image:** `lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97` (`SGLang 1.0.0`)
- **Plugin:** `plugin/sglang_curvature_rti.py` + `plugin/sitecustomize.py` (`BF_RTI_ENABLED=1`)
- **Bank:** `assets/qwen38_curvature_rti_banks_v2.npz` (`sha256: 6e9b28a848770a7ac4a08b01033db46cbc3b3715502173b642c2c063ae6a811b`)
- **Default Winning Slot:** `v2_L10_46_attn_r5` (`L10..L46` `_attn_combine` only, `0` MoE FFN layers touched, `ρ=5.0`)

## 2. Per-Request Slider Control (`cache_salt`)

Pass `cache_salt` on any OpenAI-compatible `/v1/chat/completions` request:

- **Stock (`0%`):** omit `cache_salt` or pass `"cache_salt": "bf_rti:v1:a=0.00"` (bit-exact `max|Δlogprob| = 0.0`)
- **25%:** `"cache_salt": "bf_rti:v1:a=1.25"`
- **50%:** `"cache_salt": "bf_rti:v1:a=2.50"`
- **75%:** `"cache_salt": "bf_rti:v1:a=3.75"`
- **100% (Max Certified):** `"cache_salt": "bf_rti:v1:a=5.00"`

Missing or malformed `cache_salt` fails closed to `α = 0.0`. SGLang's
`UnifiedRadixCache` (KV + GDN/Mamba state) natively partitions prefixes by
`cache_salt` with zero cross-tenant leakage.

## 3. Recommended Sampling (`generation_config.json`)

- `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `enable_thinking = true`, `max_tokens >= 16384`

## 4. Measured Performance & Isolation (`2× NVIDIA B300`, `TP=2`, CUDA Graphs ON)

| Metric | Measured Value |
|---|---|
| `α = 0.0` Identity (`None` vs `a=0.00`) | `max|Δlogprob| = 0.0`, `3/3` exact |
| Mixed Batch (`4 clean + 4 steered`) | `clean=4/4`, `steer=4/4` match solo, `distinct=True` |
| `UnifiedRadixCache` Salt Isolation (`3,259` tok) | `0 -> 3,200 -> 3,200` per salt, `0` cross-salt hit |
| BS=1 Streaming (`α = 0.0` vs `α = 5.0`) | `219.4 tok/s` (`70.3 ms`) vs **`219.2 tok/s`** (`75.4 ms`, **`0.09%`** overhead) |
| Conc=8 Mixed Batch Aggregate | **`1,118.8 tok/s`** (`4,096` tok in `3.66s`) |
