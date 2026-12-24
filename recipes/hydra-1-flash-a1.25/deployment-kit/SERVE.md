# Serving Guide — `Blackfrost-Research/HYDRA-1-FLASH-DERISKED` (`SGLang · TP=2`)

- **Validated Engine Image:** `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` (`v0.5.24.dev1+gcd1dc28`, CUDA `13.0.3`, native `sm_103a` kernels)
- **Validated Hardware:** `2× NVIDIA B300 SXM6` (`275,040 MiB` VRAM/GPU, `--tp-size 2`)
- **Context Length:** `262,144` (`262K` default in launcher; `9.68M` FP8 KV pool supports scaling up to full native context)
- **Reasoning & Tool Parsers:** `--reasoning-parser glm45` (`reasoning_content`) and `--tool-call-parser glm47`
- **Speculative Decoding:** Native `L45` NextN/MTP preserved 100% byte-identical (`--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec`)

## Measured Capacity & Performance (`2× NVIDIA B300`, `TP=2`)

| Metric | Measured Value |
|---|---|
| **Main FP8 Weights / GPU** | `150.32 GB / GPU` (`30.15s` prefetched load) |
| **Native `L45` MTP Weights / GPU** | `4.56 GB / GPU` (`1.45s` load) |
| **FP8 DSA KV Cache Pool** | **`9,683,200` tokens** (`9.23×` 1M context) |
| **Mamba FP32 State Pool** | `max_mamba_cache_size = 128` (`--mamba-full-memory-ratio 0.35`) |
| **VRAM Free Headroom** | **`38.20 GB / GPU`** (`235.2 / 275.0 GiB` used; all 3 CUDA graphs captured `bs=[1..32]`) |
| **Warm Load Time (Cached JIT)** | **`110.7s`** (`~423s` first cold compile) |
| **Single-Stream Legal Smoke Decode** | **`275.2 tok/s`** (`4,096` tokens in `14.88s`, `T=1.0`, `top_p=0.95`) |
| **Arithmetic Readiness Smoke** | `0.53s` (`17 * 23 = 391`, `rt=41`, `finish=stop`) |
| **MTP `spec_accept_length`** | `2.98 – 3.60` tokens/step |

## Notes

1. **Thinking Budget:** `chat_template.jinja` defaults to `reasoning_effort = "max"`. Set `max_tokens >= 8192` for standard queries and `32768–65536` for deep legal, math, or security reasoning tasks so responses do not truncate inside `<think>`.
2. **Sysbox / Container Runtimes:** Omit `--ulimit memlock=-1` on Sysbox user-namespace hosts (`rlimit type 8` restriction).
3. **JIT Cache Persistence:** Mount persistent directories for `/root/.cache/sglang`, `/root/.cache/flashinfer`, `/root/.triton`, and `/root/.tilelang` to drop restart times from ~7 min to `<2 min`.
