# Agent Instructions — `hy4.1-flash-curvature-bf16-arm8`

Immutable, hash-locked recipe pack reproducing **`Blackfrost-Research/Hy4.1-flash-DERISKED`** (`7b551c3bd6fea8db2df37846b3c4be3c26a1dd17`) from `tencent/Hy4.1-flash @ 0db369642c550cab91645d0c4a6bc1739da2ac0c`.

## First Command

```bash
python3 scripts/verify_package.py
```

## Hard Invariants

- **Upstream License:** Governed by the **Tencent Hy License, Version 1.0** (`UPSTREAM-LICENSE.txt`). Do not strip Section 10 MaaS terms.
- **LatentMoE Polarity (`routed_expert_up_proj` is the residual writer):** On `HYV4FlashForConditionalGeneration`, `routed_expert_down_proj` (`[1536, 3072]`) is the latent input bottleneck and **`routed_expert_up_proj` (`[3072, 1536]`)** is the single shared residual-stream exit for all `512` routed experts per MoE layer. Edit ONLY `o_proj` (`L25..41 \ {36}`), `shared_experts.down_proj`, and `routed_expert_up_proj` (`50 / 1,968` keys = `~0.38%` of params). Never touch `L36.self_attn.o_proj` (sole negative refusal-flux attention layer) or `L18..24`.
- **Protected Subsystems Byte-Exact:** `1,918 / 1,968` keys (`116 / 132` shards), **`DFly2.1` shard 132** (`0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172`), all **`512 × 41` routed experts**, all **`63.5B` Engram tables**, and all **`441` ViT keys** must stay byte-identical.
- **Speculative Decoding:** Enable built-in `DFly2.1` (`--speculative-algorithm DFLY`, KV Share + Index Share, `0` extra KV VRAM): **`329.8` mean / `420.3` peak tok/s** at `T=0.9`, **`399.3` mean / `494.8` peak tok/s** at `T=0.0`, **`1,171.3 tok/s`** at `BS=8`.
- **Sampling:** `temperature = 0.9`, `top_p = 1.0`, `reasoning_effort = "high"`, `max_tokens >= 2048` (`>= 24K–32K` for complex reasoning; tool calling verified `10/10` at `T=0.6–0.9`).
