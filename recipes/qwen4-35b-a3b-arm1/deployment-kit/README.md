# Deployment Kit — `Qwen4-35B-A3B-DERISKED` (`Arm-1`)

Sanitized production-grade serving kit for the reproduced BF16 checkpoint.

- [`SERVE.md`](SERVE.md) — Hardware envelope, pinned `vllm/vllm-openai:qwen4` image digest, sampling contract (`xhigh`/`64K`/`1M` ctx), multi-instance VRAM guard (`--gpu-memory-utilization 0.85`), and 7-rung readiness checks.
- [`launch_qwen4_derisked_tp4.sh`](launch_qwen4_derisked_tp4.sh) — Parameterized Docker launch script with `qwen4` tokenizer, reasoning parser, tool-call parser, `1M` native context, prefix caching, and cache-token usage reporting.
