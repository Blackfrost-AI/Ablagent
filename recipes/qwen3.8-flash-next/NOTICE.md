# NOTICE — Qwen3.8-Flash-Next DWM duplication kit

This kit is part of the Blackfrost-AI/Ablagent repository, licensed under the
Apache License 2.0 (see the repository LICENSE file).

## Base model

The Qwen base checkpoint referenced by this kit is **not** redistributed here.
It remains subject to its own license as published on its Hugging Face model
card. Obtain the pinned base checkpoint revision yourself; the kit's
PROVENANCE.json records the exact pinned revisions.

## Third-party components invoked by the kit scripts

- **NVIDIA Model Optimizer** (quantize stage, where shipped) — Apache-2.0,
  upstream: https://github.com/NVIDIA/Model-Optimizer
- **SGLang** (serve stage) — Apache-2.0, upstream:
  https://github.com/sgl-project/sglang
- **PyTorch / safetensors / transformers / vLLM** — under their own upstream
  licenses.

Container image references inside the scripts are as-built evidence, not
redistributions. Where an as-built image is a private build that is not
publicly pullable, the RUNBOOK says so; build an equivalent from upstream
sources under their licenses.

## No warranty

This kit is provided "as is", without warranty of any kind. The direction
assets are **correlational** contrast evidence, not certified safety
artifacts, and carry no capability or release-eligibility claim.
