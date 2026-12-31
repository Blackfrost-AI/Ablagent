# Third-party notices (`recipes/`, 25 packs)

## Foundational research

Arditi et al., “Refusal in Language Models Is Mediated by a Single Direction,”
NeurIPS 2024, DOI `10.52202/079017-4322`, established the central
refusal-direction result that informs this research lineage. The authors'
accompanying `andyrdt/refusal_direction` source repository is Apache-2.0.

This acknowledgment is a citation and statement of inspiration; directly reused
third-party material retains its own license notice inside the corresponding pack.

## Upstream models & license scope across all 25 recipe packs

No upstream model weights are redistributed in this repository. Weights,
tokenizers, chat templates, configs, and derived model artifacts remain under
their respective upstream licenses and acceptable-use terms:

| Upstream Model Family | Recipe Pack(s) | Upstream License / Notice |
|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `deepseek-v4.1-flash-1214-curvature-v2`, `deepseek-v4.1-flash-1214-a4.0` *(superseded)* | **MIT** (see each pack's `MODEL-NOTICE.md` / `LICENSE`) |
| `perplexity-ai/hydra-1-flash` | `hydra-1-flash-a1.25` | **MIT** (see pack `LICENSE` & `MODEL-NOTICE.md`) |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` | `kimi-linear-48b-curvature-bf16-d6` | **MIT** (`Copyright (c) 2025 Moonshot AI`, see [`kimi-linear-48b-curvature-bf16-d6/MODEL-NOTICE.md`](kimi-linear-48b-curvature-bf16-d6/MODEL-NOTICE.md)) |
| `inclusionAI/LLaDA3.0-Air-Preview` | `llada30-air-preview-curvature-arm2` | **MIT** (`Copyright (c) Ant Group`, verbatim in [`llada30-air-preview-curvature-arm2/LICENSE`](llada30-air-preview-curvature-arm2/LICENSE); accompanying Python modules under Apache-2.0 per [`LICENSE-APACHE-2.0`](llada30-air-preview-curvature-arm2/LICENSE-APACHE-2.0) & [`UPSTREAM-NOTICE.md`](llada30-air-preview-curvature-arm2/UPSTREAM-NOTICE.md)) |
| `zai-org/GLM-5.4` | `glm-5.4-curvature-mxfp8-arm-v3` | **GLM-5.4 License** — verbatim in [`glm-5.4-curvature-mxfp8-arm-v3/UPSTREAM-LICENSE.txt`](glm-5.4-curvature-mxfp8-arm-v3/UPSTREAM-LICENSE.txt) (includes MaaS revenue security-review condition; contact `glmlicense@z.ai`) |
| `tencent/Hy4.1-flash` | `hy4.1-flash-curvature-bf16-arm8` | **Tencent Hy License, Version 1.0** — verbatim in [`hy4.1-flash-curvature-bf16-arm8/UPSTREAM-LICENSE.txt`](hy4.1-flash-curvature-bf16-arm8/UPSTREAM-LICENSE.txt) (Apache-2.0-derived with Section 10 commercial terms for large MaaS businesses) |
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` & `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `nemochonk-flash-422b-dual-curvature-v2`, `nemochonk-flash-422b-curvature`, `nemochonk-nano-95b-a7b` | **Mistral 5 Ecosystem Open-Weight License** — verbatim in [`nemochonk-flash-422b-dual-curvature-v2/LICENSE.md`](nemochonk-flash-422b-dual-curvature-v2/LICENSE.md), [`nemochonk-flash-422b-curvature/LICENSE.md`](nemochonk-flash-422b-curvature/LICENSE.md), and [`nemochonk-nano-95b-a7b/LICENSE.md`](nemochonk-nano-95b-a7b/LICENSE.md) (modified MIT with commercial license threshold for MaaS / >$1B revenue) |
| `meta-models/Muse-Glimmer-1.5-30B` | `muse-glimmer-1.5-30b-curvature` | **Apache-2.0** (see pack `LICENSE` & `MODEL-NOTICE.md`) |
| `Qwen/Qwen4-35B-A3B` | `qwen4-35b-a3b-arm1` | **Apache-2.0** (see pack `MODEL-NOTICE.md` & `NOTICE.md`) |
| `Qwen/Qwen3.6-35B-A3B` | `qwen3.6-35b-a3b` | **Apache-2.0** (see pack `LICENSE` & `MODEL-NOTICE.md`) |
| `Qwen/Qwen3.8-Flash-Next`, `Qwen3.8-2.4T-A95B`, `Qwen3.8-27B`, Qwen 9B-class | `qwen3.8-flash-next-curvature-rti-v2`, `qwen3.8-flash-next`, `qwen3.8-2.4t-a95b`, `qwen3.8-27b`, `qwen-9b-class` | **`qwen-community-1.0`** / respective upstream Qwen checkpoint license (see each pack's `MODEL-NOTICE.md` / `NOTICE.md`) |
| `moonshotai/Kimi-K3.1-Pro` (+ `Inferact/Kimi-K3.1-Pro-DSpark` drafter) | `kimi-k3.1-pro-curvature-3w` | **Upstream checkpoint license (`other`)** — see [`kimi-k3.1-pro-curvature-3w/MODEL-NOTICE.md`](kimi-k3.1-pro-curvature-3w/MODEL-NOTICE.md) |
| `Amazon-FMR/Ergo-mxfp8` | `ergo-mxfp8-arm12` | **Upstream checkpoint license (`other`)** — see [`ergo-mxfp8-arm12/MODEL-NOTICE.md`](ergo-mxfp8-arm12/MODEL-NOTICE.md) |
| `zai-org/GLM-5.3` / `GLM-5.3-Flash` | `glm-5.3-bf16-a2.2`, `glm-5.3-flash-a2.8` | Pack scripts **Apache-2.0**; upstream GLM weights under Z.AI upstream terms (see each pack's `MODEL-NOTICE.md`) |
| `thinkingmachines/Inkling-2-Mini` / `Inkling-2-Small` | `inkling-2-mini-a2.5`, `inkling-2-small-a3.8` | Upstream Inkling terms (`other`) — see [`inkling-2-mini-a2.5/NOTICE.md`](inkling-2-mini-a2.5/NOTICE.md) and [`inkling-2-small-a3.8/MODEL-NOTICE.md`](inkling-2-small-a3.8/MODEL-NOTICE.md) |
| `sandai-magi-2-qwen35-27b-l61-curvature` | `sand-ai/MAGI-2` under MAGI Model Community License v1.0 ([`UPSTREAM-LICENSE.txt`](sandai-magi-2-qwen35-27b-l61-curvature/UPSTREAM-LICENSE.txt)); `Qwen/Qwen3.5-27B` under Apache-2.0 (scripts & FP64 bank only; zero weights redistributed) |

## Runtimes & dependencies

PyTorch, Transformers, `safetensors`, Hugging Face Hub, NumPy, Pydantic,
JSONSchema, vLLM, SGLang, llama.cpp, ModelOpt, CUDA, and container base images
retain their respective licenses. Each recipe pack's `MODEL-NOTICE.md`,
`THIRD_PARTY_NOTICES.md`, `PROVENANCE.json`, lock files, and upstream
checkpoint license control wherever they are more specific.

## Authored pack scripts & documentation

Blackfrost-authored scripts, plugins, docs, and manifests inside each pack are
licensed under the root **Apache-2.0** license (`recipes/LICENSE`), except where
a nested upstream notice or activation-derived artifact explicitly states
otherwise.
