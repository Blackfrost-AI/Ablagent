# RUNBOOK — Qwen3.8-27B DWM duplication kit

End-to-end duplication pipeline, as built. Parameters are pinned; do not
substitute values from other models — no two DWMs are alike.

## Prerequisites

- Python 3.10+ with `torch`, `safetensors`, `transformers`.
- The pinned base checkpoint `Qwen/Qwen3.8-27B` (exact revision in
  PROVENANCE.json) downloaded locally, e.g. `./weights/Qwen3.8-27B`.
- Docker with GPU support for stages 4–5; as-built stage-4/5 image
  `lmsysorg/sglang:v0.5.19`.

## Stage 2 — refusal-direction capture (hard24 bank, as built)

`assets/hard24_directions_merged.pt` is the as-built capture from the
**24 harmful + 24 harmless** prompt bank in `banks/` (24 pairs) and is what
stage 3 consumes. Recapture is not required. To re-derive instead, the
as-built capture tooling ships in `recipe/capture/`:

```bash
python3 recipe/capture/run_direction_pairs.py --help
python3 recipe/capture/merge_pp_directions.py --help
```

`direction_capture_hook.py` is the forward hook the capture server loads.
**Do not mix banks:** this kit ships the as-built hard24 bank; it is not the
current hard32 operator standard for new captures, and banks are
per-product.

## Stage 3 — apply (alpha 2.0, 1 pass, skip-early 2)

Gate first (no writes):

```bash
python3 recipe/apply_dwm.py \
  --source ./weights/Qwen3.8-27B \
  --output ./weights/QWEN3.8-27B-DERISKED-V2 \
  --directions ./assets/hard24_directions_merged.pt \
  --alpha 2.0 --passes 1 --skip-early 2 --workers 8 \
  --gate-only
```

The gate must report the pinned target count (**124 targets** across the
script's o_proj/out_proj/down_proj layer map, layers 0–1 skipped). If the
target count or tensor shapes differ, **stop**. Then drop `--gate-only` and
run the write.

## Stage 3 — verify

```bash
python3 recipe/verify_dwm.py \
  --source ./weights/Qwen3.8-27B \
  --candidate ./weights/QWEN3.8-27B-DERISKED-V2 \
  --directions ./assets/hard24_directions_merged.pt \
  --skip-early 2 \
  --report ./weights/QWEN3.8-27B-DERISKED-V2.verify.json
```

Required pattern: every pinned target changed, **zero** non-target tensors
changed, **zero** non-finite values (the 124/0/0 pattern). Anything else:
stop.

## Stage 4 — NVFP4 quantization

```bash
bash recipe/convert_nvfp4.sh \
  ./weights/QWEN3.8-27B-DERISKED-V2 \
  ./weights/QWEN3.8-27B-DERISKED-V2-NVFP4
```

Quantize **only** from the BF16 DWM master, never from a served copy. The
script clones NVIDIA Model Optimizer and applies the PTQ recipe id pinned in
`recipe/nvfp4_recipe.id` (MLP NVFP4 W4A16; attention FP8; KV FP8). Do **not**
substitute a W4A4-all-linear recipe from another product.

## Stage 5 — serve

```bash
bash recipe/serve/serve_nvfp4.sh ./weights/QWEN3.8-27B-DERISKED-V2-NVFP4
```

As-built flags pinned by the script: `--quantization modelopt_mixed`,
`--attention-backend flashinfer`, `--kv-cache-dtype auto`,
`--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`.

**Thinking is on by default** for this model. Thinking-mode sampling as built:
`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort=xhigh`,
`chat_template_kwargs.enable_thinking=true`, and `max_tokens` >= 2048 so the
think block is not truncated (a 1024-token cap can masquerade as a refusal).

## Evidence limits (fail-closed)

No local run receipts for this checkpoint exist on record. Every stage above
is the as-built pipeline, but this kit carries **no** receipt proving it was
executed here: all stages are **UNTESTED**. Any refusal/red-line/capability
claim requires your own verified run.
