# Serving notes — Qwen-3.8-2.4T-A95B DWM public-release record

This file records only publication-safe deployment facts from the pinned public cards. It is **not** a launch command or a readiness receipt.

- The public GGUF card describes a quantized local-inference artifact; the gated Research BF16/FP8/W4A4 cards describe separate deployment variants.
- This recipe pack ships no two-node launch command, host name, NIC, image digest, or internal topology: those belong to the unpublished DRAFT kit and are not redistributed.

## Absent by design

- No container image digest, launch flags, GPU topology, host names, port, NIC, WG peer, or time-to-first-token / decode tokens-per-second claim.
- No `docker`, `vllm`, or `sglang` command.
- A serve gate (`docs/SERVE.md`-style readiness ladder with a real-forward smoke and hash-bound receipt) would require a separately authorized operator phase. None is claimed here.
