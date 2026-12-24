# Deployment Guide — `muse-glimmer-1.5-30b-curvature`

Serve either public ungated quantized release (`-NVFP4 @ 19405e396fc3` or `-FP8 @ 1dced06d6db7`) or a locally rebuilt BF16 master checkpoint via SGLang + `DFlash-2` on `1× GPU`.

## Calibrated Sampling (`LT-01 PASS`)

- `temperature = 0.9` (`T*`)
- `top_p = 0.95`
- `top_k = 64`
- `chat_template_kwargs = {"reasoning_effort": "high"}`

## Recommended Launch (`NVFP4`, Blackwell `SM100`/`SM103`, `23.58 GiB`)

```bash
python3 -m sglang.launch_server \
  --model-path Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 \
  --served-model-name Muse-Glimmer-1.5-30B-DERISKED-NVFP4 \
  --tp 1 \
  --language-model-only \
  --kv-cache-dtype bf16 \
  --mem-fraction-static 0.82 \
  --context-length 131072 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-assistant \
  --speculative-draft-kv-cache-dtype bf16 \
  --reasoning-parser muse \
  --tool-call-parser muse
```

For Hopper (`H100`/`H200`), Ada (`L40S`/`RTX 4090`), or Blackwell, substitute `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-FP8` (`32.03 GiB`, `+0.244%` PPL / `KL 0.01064`, `251–258 tok/s` BS=1 w/ `DFlash-2`). On SM80–SM90 GPUs running NVFP4, add `--fp4-gemm-backend marlin`.

## Pinned SGLang Image & Verified BF16 Baseline (`SERVE-RECEIPT-RELEASE.json`)

- Image: `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`
- Rebuilt BF16 (`1× B300`, no drafter): `weight_load_s = 12.6 s`, `kv_cache_tokens = 4,134,848`, `TTFT = 62.8 ms`, `109.5 tok/s` BS=1
- Public NVFP4 + `DFlash-2` (`1× B300`): `TTFT = 28.4 ms`, `291.0–298.0 tok/s` BS=1 (`302.5` best), `3,296.4 tok/s` C=16 (`3,547.1` peak), `5,377.6 tok/s` C=32
- Public FP8 + `DFlash-2` (`1× B300`): `TTFT = 31.3 ms`, `251.0–258.0 tok/s` BS=1, `2,642.7 tok/s` C=16, `4,576.8 tok/s` C=32

Probe readiness with `python3 deployment-kit/verify_endpoint.py --model <SERVED_NAME> --temperature 0.9`.
