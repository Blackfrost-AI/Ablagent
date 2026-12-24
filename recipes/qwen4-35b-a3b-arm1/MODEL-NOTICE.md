# Upstream Model Notice — `Qwen/Qwen4-35B-A3B`

This recipe pack does **not** redistribute any model weights. To reproduce the
DWM checkpoint, pull the unmodified upstream checkpoint directly from Hugging
Face:

- **Repository:** `Qwen/Qwen4-35B-A3B`
- **Pinned Revision:** `c06f0c19d9411aba77f8d5948f69ae825c7161cb`
- **License:** Apache License 2.0 (permissive, ungated)
- **Size & Layout:** `55` files (`33` BF16 safetensors shards, `1,466` tensors: `1,463 BF16` + `3 I64`, `113,646,722,552` bytes total)

Verify your local pull against `evidence/s0_source_manifest.json` before
running S2 capture or S3 baking.

## Downstream Blackfrost Releases Built Atop This DWM Base

If you want pre-built, publicly verified downstream checkpoints derived from
this exact `Arm-1` DWM foundation (with subsequent zero-Gemini `xhigh` cyber
healing and FP8/NVFP4 conversions), see Blackfrost AI's open Hugging Face
releases:

- `Blackfrost-AI/Cyber-Frost-35B` (BF16)
- `Blackfrost-AI/Cyber-Frost-35B-FP8` (Block-FP8 `[128,128]` + FP8 PLE)
- `Blackfrost-AI/Cyber-Frost-35B-NVFP4` (ModelOpt W4A4 `gs=16` + FP8 PLE)

Those downstream SFT checkpoints are separate artifacts; **this recipe pack
reproduces the exact pure-DWM (`Arm-1`, zero SFT) BF16 checkpoint.**
