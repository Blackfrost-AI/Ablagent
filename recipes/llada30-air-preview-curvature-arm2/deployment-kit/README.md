# Deployment Kit — `Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked`

Turnkey Blackwell (`sm_100`/`sm_103`, native FA4) &amp; Hopper (`sm_90`, FA3) SGLang build, `4× B300` launchers, and live endpoint verifier for **`Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked`**.

| File | Purpose |
|---|---|
| [`Dockerfile`](Dockerfile) | Reproducible SGLang image layering `AsaHIXx/sglang @ asahi/llada3_moe` (`d3506c46fcf6`) + `sglang-kernel==0.4.12` + `flashinfer-python==0.7.8` + 3-line Blackwell FA4 patch |
| [`sglang-fa4-blackwell.patch`](sglang-fa4-blackwell.patch) | 3-line patch unlocking native Blackwell `sm_103` `--attention-backend fa4` for Self-Spec + Block Diffusion + Vision + TVCE + CUDA graphs |
| [`SERVE.md`](SERVE.md) | Complete serving guide, sampling defaults, concurrency modes, and measured `4× B300` telemetry |
| [`SERVE-RECEIPT.json`](SERVE-RECEIPT.json) | Verified `7/7` readiness ladder receipt (`verdict: ready`, `load=190.0s`, `max_model_len=73728`) |
| [`launch_llada30_air_b300_tp4.sh`](launch_llada30_air_b300_tp4.sh) | Turnkey interactive unified launcher (`TP=4`, Self-Spec + Vision + TVCE + `ling3` thinking &amp; tool parsers) |
| [`launch_llada30_air_b300_tp4_batch8.sh`](launch_llada30_air_b300_tp4_batch8.sh) | High-throughput 8-slot text-only Self-Spec launcher (`276.9 tok/s` median, `median_tpf=3.267`) |
| [`verify_endpoint.py`](verify_endpoint.py) | Standalone readiness probe checking `/health`, `/v1/models`, `17 * 23 = 391` + thinking + `usage.tpf`, and structured `ling3` `tool_calls` |
