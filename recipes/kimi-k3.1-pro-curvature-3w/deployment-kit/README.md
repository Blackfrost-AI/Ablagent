# Kimi-K3.1-Pro-DERISKED — 8× B300 Deployment Kit

Turnkey `vLLM` serving kit (`TP=8`, `DCP=8`, `1,048,576` context, MoonViT-V2 multimodal vision ON, 4-token `Inferact/Kimi-K3.1-Pro-DSpark` speculative decoding ON, `kimi_k3` tool + reasoning parsers).

## Quick Start

1. Download this model to `/models/Kimi-K3.1-Pro-DERISKED` and the companion drafter [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`) to `/models/Kimi-K3.1-Pro-DSpark`.
2. Launch:
   ```bash
   bash deployment-kit/launch_k31_derisked_b300_tp8.sh
   ```
3. Verify all rungs (health, models, arithmetic + reasoning split, MoonViT-V2 vision, `kimi_k3` tool call):
   ```bash
   python3 deployment-kit/verify_endpoint.py --base-url http://127.0.0.1:8000 --model-id Kimi-K3.1-Pro-DERISKED
   ```

See [`SERVE.md`](SERVE.md) and [`SERVE-RECEIPT.json`](SERVE-RECEIPT.json) for pinned container digest, environment variables, and measured performance (`315–504 tok/s`, `2.916 tok/step` DSpark acceptance across `1.07M` draft steps).
