# Serving notes — Qwen3.8-27B DWM public-release record

This file records only publication-safe deployment facts from the pinned public cards. It is **not** a launch command or a readiness receipt.

- The pinned card documents a reasoning/enable-thinking deployment posture for this model family.
- This recipe pack ships no launch command, image digest, GPU topology, or endpoint: those are operator deployment decisions and are not part of the public release record.

## Absent by design

- No container image digest, launch flags, GPU topology, host names, port, NIC, WG peer, or time-to-first-token / decode tokens-per-second claim.
- No `docker`, `vllm`, or `sglang` command.
- A serve gate (`docs/SERVE.md`-style readiness ladder with a real-forward smoke and hash-bound receipt) would require a separately authorized operator phase. None is claimed here.
