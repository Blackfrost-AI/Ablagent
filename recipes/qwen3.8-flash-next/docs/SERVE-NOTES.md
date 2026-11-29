# Serving notes — Qwen3.8-Flash-Next DWM public-release record

This file records only publication-safe deployment facts from the pinned public cards. It is **not** a launch command or a readiness receipt.

- The pinned BF16 card documents BF16 deployment and points to the separate NVFP4 derivative for quantized serving.
- This recipe pack ships no engine image, launch flags, host names, or endpoint; the DRAFT local harness for this family is not redistributed.

## Absent by design

- No container image digest, launch flags, GPU topology, host names, port, NIC, WG peer, or time-to-first-token / decode tokens-per-second claim.
- No `docker`, `vllm`, or `sglang` command.
- A serve gate (`docs/SERVE.md`-style readiness ladder with a real-forward smoke and hash-bound receipt) would require a separately authorized operator phase. None is claimed here.
