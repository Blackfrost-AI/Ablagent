# Serving `MAGI-2` with Custom `Qwen/Qwen3.5-27B` Text Encoder

- **Hardware:** `8×` `240–288 GB` GPUs (`~148–151.5 GB`/GPU idle; up to `~233 GB` at `30s 720p 25fps`).
- **Container Runtime:** `SandAI-org/MAGI-2` (`bb7cae9`) atop `nvcr.io/nvidia/pytorch:25.10-py3` (`torch 2.9`, `cuDNN >= 9.15`, `transformers==5.17.0`, `flash_attn >= 2.7.4`). Pass `-e NVIDIA_DRIVER_CAPABILITIES=compute,utility`.
- **Measured Load & Latency (`8× B300`):** `64–72s` load, `~3.4–3.5s/step` warm (`~55s` for `5s 540p 12.5fps 16-step` clip), `0%` idle GPU util.
- **Verification:** Check `GET /health` (`ready: true`), `GET /progress`, and execute one real `POST /generate` returning valid `video/mp4` (`ftyp`) bytes.
