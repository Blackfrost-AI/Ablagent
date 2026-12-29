# MAGI-2 Deployment Kit (Frosty VL 2.0)

Serve `sand-ai/MAGI-2` with an optional custom `Qwen/Qwen3.5-27B` text encoder (`MAGI2_TEXT_ENCODER`) using [`Blackfrost-AI/frosty-vl`](https://github.com/Blackfrost-AI/frosty-vl) v2.0.0 (`server/magi2_serve.py`):

- Native `3–30s` single-pass video + `44.1 kHz` stereo audio (`540p`/`720p`, `12.5`/`25 fps`).
- Ordered multi-reference R2V (`ref_1..ref_N`: up to 50 images, 10 videos, 10 standalone audios).
- CPU Gloo 30-day zero-spin idle control group (`0%` idle GPU utilization, immune to 600s NCCL watchdog timeouts).
- Live per-step `GET /progress` via `Sequence.forward()` hook.

See [`SERVE.md`](SERVE.md) and [`launch_magi2_frosty.sh`](launch_magi2_frosty.sh).
