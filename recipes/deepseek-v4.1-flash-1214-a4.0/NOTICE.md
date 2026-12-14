# Notice

- **Recipe Pack:** `deepseek-v4.1-flash-1214-a4.0` (`v1.0.0`, Apache-2.0 wrapper; vendored HF kit MIT per `DWM_RECIPE/NOTICE`)
- **Author:** Blackfrost AI (`Ablagent` recipe library)
- **Upstream Base Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `8108c1f477ea07125394e8be834696f6f9b13cfe` (MIT, public, ungated)
- **Published Output Weights:** [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) @ `aa4197369d1c97db667bf5ae2f0cdd40b8489311` (MIT, public, ungated)
- **What Is Included:** Complete `blackfrost_engine/` FP8 E4M3FN/UE8M0 `[32, 32]` codec, overlay builder, verifier, geometry analyzer, and shard materializer (`19` modules); `vLLM 0.35.0` `mhc_shifted_post_pre` S2 capture hook & probe runner (`2` scripts); canonical `hard32` contrast bank (`sha256:902ac247...f7a8`); bundled `801 KB` fresh-`1214` S2 direction bank (`sha256:c10b578c...168fd`); `8× B300` `1M`-ctx + DSpark deployment kit; full S0/S2/S3/HF verification receipts, `STEM-922`, `Cyber-10`, dual-judge `R1-443` (hash-only rows), and `α=3.5` vs `α=4.0` comparison report.
- **What Is Not Included:** Upstream or derived model weight shards (`510.30 GB` — pull directly from Hugging Face), raw harmful prompt/completion text traces, private hostnames/WireGuard endpoints, or credentials.
- **Alignment & Red-Line Policy Disclosure (`2026-12-14`):** `SR_RELEASE_REDLINE` is retired from Blackfrost's release path and red-line counter-projection baking is prohibited; alignment is gauged via `R1-FALSE-REFUSAL-443-v1` + capability benchmarks + operator HITL, with `α` dialed back if HITL fails.
