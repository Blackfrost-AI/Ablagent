# Kimi-K3.1-Pro-DERISKED — Verified Serving Contract

- **Pinned Image:** `vllm/vllm-openai@sha256:f81998764e8594d71b40788c5285ae112acf9230129d5d0d238b5df83da5acf6` (`vllm 0.1.dev24218+g78e9a0c28`, `torch 2.14.0+cu130`, `transformers 5.21.1`, native `sm_103` / `sm_103a` SASS)
- **Companion Drafter:** `Inferact/Kimi-K3.1-Pro-DSpark @ 50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (`4.62 GiB`)
- **Topology:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.59 GiB`/GPU), `TP=8`, `DCP=8` (`a2a`), `1,048,576` max context, FP8 KV cache (`26.88 GiB`/GPU + `186.25 GiB`/rank = `1.49 TiB` CPU KV offload), `255.1 GiB / 275.0 GiB` VRAM per GPU (`26–32°C`), MoonViT-V2 vision ON, `latency_specialized` decode backend.
- **Official Sampling:** `temperature = 1.0`, `top_p = 0.95`, Thinking ON (`reasoning_effort = "max"` default).
- **Measured Performance:**
  - Cold compile load: `1,107s` (cached in `VLLM_CACHE_ROOT` for fast restarts)
  - BS=1 streaming decode: **`315.5–388.3 tok/s`** (`TTFT = 0.357–0.622s`)
  - Multi-turn `9K–210K` agentic stress: **`356.0–504.2 tok/s`** (`94.8%` prefix cache hit rate at `210K` tokens)
  - Cumulative DSpark 4-token acceptance across `1,073,037` real draft steps (`>3.1M` tokens): **`2.916 tokens/step`** (`pos 0–3: 75.72% / 53.67% / 36.96% / 25.22%`).
  - Note: vLLM `0.1.dev24218` `--reasoning-parser kimi_k3` emits separated reasoning in `message.reasoning` (streaming `delta.reasoning`); clients should read `reasoning` or `reasoning_content` and preserve `reasoning_content` across multi-turn agentic history.
