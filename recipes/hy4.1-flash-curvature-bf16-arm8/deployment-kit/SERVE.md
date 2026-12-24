# Serving `Blackfrost-Research/Hy4.1-flash-DERISKED`

## Verified Runtime & Topology

| Setting | Verified Value |
|---|---|
| **Engine &amp; Pinned Digest** | `lmsysorg/sglang@sha256:754f80e74201957403b4b881efd2dc4946f9406c20d35220e39d9e9c949ee936` (`lmsysorg/sglang:hy4.1-flash`) |
| **Hardware** | `4× NVIDIA B300 SXM6 AC` (`sm_103`, `275,040 MiB` VRAM/GPU, `TP=4`) — or `8× NVIDIA H200 / B200` (`TP=8`) |
| **Precision &amp; Context** | Native BF16 (`440.55 GB`, `132` shards) · `max_model_len = 1,048,576` (`2,244,672` KV tokens `DFly2.1` / `2,251,648` Balanced) |
| **Parsers** | `--reasoning-parser auto --tool-call-parser auto` (auto-resolves to `hunyuan` reasoning &amp; tool parsers) |
| **Recommended Sampling** | `temperature = 0.9`, `top_p = 1.0`, `chat_template_kwargs = {"reasoning_effort": "high"}` |
| **Cold Load Time** | `345 s` `DFly2.1` (default) · `340 s` Balanced |
| **Measured Throughput (`BS=1`, `1024` tok)** | **`DFly2.1` (`T=0.9`):** **`329.8` mean / `319.7` med / `420.3` peak tok/s** (`255.7 ms` TTFT) · **`DFly2.1` (`T=0.0`):** **`399.3` mean / `400.3` med / `494.8` peak tok/s** (`246.6 ms` TTFT) · **Balanced:** `223.4–225.3 tok/s` |
| **Concurrent Throughput (`DFly2.1`, `T=0.9`)** | **`BS=4`:** **`750.5 tok/s`** (`187.6 tok/s/user`, `687.2 ms` TTFT) · **`BS=8`:** **`1,171.3 tok/s`** (`146.4 tok/s/user`, `645.8 ms` TTFT, peak batch `1,459.6 tok/s`) |

## Launch (`DFly2.1` Default vs. Balanced)

```bash
# DFly2.1 speculative decoding (default — +47% faster at T=0.9, +78% at T=0.0, 0 extra KV VRAM):
MODEL_DIR=/models/Hy4.1-flash-DERISKED ./launch_hy41_flash_derisked_sglang_b300_tp4.sh

# Balanced mode (disable speculative decoding):
DFLY=0 MODEL_DIR=/models/Hy4.1-flash-DERISKED ./launch_hy41_flash_derisked_sglang_b300_tp4.sh
```

## Verification &amp; Operational Notes

1. Wait until `GET /health` returns `HTTP 200` (do not assume readiness on TCP open alone).
2. Run `python3 verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --model Hy4.1-flash-DERISKED`.
3. Set `max_tokens >= 2048` on short prompts (deep `<think>` traces typically consume `~75–100` tokens even on simple arithmetic) and `>= 24K–32K` on complex STEM/cyber tasks. Run tool calling at `temperature = 0.6 – 0.9`.
4. Shutdown: `docker rm -f hy41-derisked-serve`.
