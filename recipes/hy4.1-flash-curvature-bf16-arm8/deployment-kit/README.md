# Hy4.1-flash-DERISKED — Deployment Kit

Turnkey SGLang deployment and verification kit for [`Blackfrost-Research/Hy4.1-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Hy4.1-flash-DERISKED) (native BF16, `1,048,576` native context, `DFly2.1` speculative head preserved byte-exact).

## Files

- [`launch_hy41_flash_derisked_sglang_b300_tp4.sh`](launch_hy41_flash_derisked_sglang_b300_tp4.sh) — Pinned SGLang `TP=4` Docker launcher for `4× NVIDIA B300` (`sm_103`), with built-in **`DFly2.1` enabled by default** (`DFLY=1`: `329.8` mean / `420.3` peak tok/s at `T=0.9`, `399.3` mean / `494.8` peak at `T=0.0`, `1,171.3 tok/s` BS=8; set `DFLY=0` for Balanced `223–225 tok/s`).
- [`SERVE.md`](SERVE.md) — Verified hardware topology, pinned image digest, parser/sampling guidance, and measured telemetry.
- [`verify_endpoint.py`](verify_endpoint.py) — End-to-end 5-check verifier (`/v1/models`, deterministic `"391"` + `reasoning_content`, warm RadixAttention `cached_tokens`, streaming TTFT/tok/s at `T=0.9`, multi-turn recall, and structured `tool_calls`).

## Quickstart

```bash
chmod +x launch_hy41_flash_derisked_sglang_b300_tp4.sh verify_endpoint.py
MODEL_DIR=/models/Hy4.1-flash-DERISKED ./launch_hy41_flash_derisked_sglang_b300_tp4.sh
# Wait for /health == 200 (~340s cold load), then verify:
python3 verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --model Hy4.1-flash-DERISKED
```
