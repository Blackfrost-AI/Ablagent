# Support matrix (`v0.2.0`)

| Capability | Status | Evidence / Boundary |
|---|---|---|
| Canonical manifest identities | Implemented | Local canonical JSON v1 |
| DWMIP v0 contracts | Implemented (frozen) | 32 unchanged schemas under `spec/dwmip/v0/schema/` |
| DWMIP v1 additive contracts | Implemented | 5 additive schemas under `spec/dwmip/v1/schema/` (`src/ablagent/v1_contracts.py`) |
| Curvature-Weighted DWM engine | Implemented (FP64 NumPy + optional PyTorch helpers) | `src/ablagent/curvature.py`: `BenignHessianAccumulator`, Tikhonov Cholesky, `curvature_update()`, `routed_diagonal_curvature_update()`, MGS `project_orthogonal()`, `safe_dinv_dir()`; verified by `ablagent curvature-self-test` |
| Scale-preserving quantized codecs | Implemented (pure NumPy offline) | `src/ablagent/codecs.py`: `MXFP8Block32Codec` (`[1,32]` `UE8M0` `mse_opt`), `FP8Block32x32Codec` (`[32,32]` `UE8M0`/`float32` `preserve_or_grow_v1`); `shrunk_blocks == 0`, `nonfinite_count == 0`, `alpha0_bit_exact == true` |
| Read-only checkpoint inspector | Implemented (any size) | `ablagent inspect <model>`: local headers + remote HF index & **single-shard HTTP Range header** inspection, zero shard downloads |
| Dense CPU real checkpoint executor | Implemented (qualified envelope) | `ablagent run --executor real --method {curvature,euclidean} --curvature-rho RHO`; CPU-only `dense_out_in` `safetensors` (`≤ ~900 MiB` float32 surface) |
| Proposal-only rule planner & replay verifier | Implemented | Independent graph, tensor, observation, and trial verification |
| Fail-closed eligibility gate | Implemented | Policy conformance only; never authorizes release (`release_eligible: false`) |
| Benchmarks v3 | Implemented (offline tooling + prompt corpora) | `SCORING-v3.md`, `scoring_v3.py`, `hygiene.py`, `probe60`, `frontier_receipt.v1`; prompt-only `443` / `smoke-50` / `cyber-10` |
| Recipe library | Implemented (21 hash-locked packs) | `recipes/catalog.json` + `recipes/snapshots.lock.json` verified via `scripts/verify_all_recipes.py --strict` |
| Standalone public agent skills | Implemented (Apache-2.0) | `skills/`: `layer-geometry-gate` (`LG-01..LG-09`), `dwm-measurements`, `serve-gate`, `loop-and-temp-calibration` (`140/140` offline checks passing) |
| Public hygiene CI gate | Implemented | `scripts/check_public_hygiene.py` (stdlib-only, dynamic regexes, `ABLAGENT_HYGIENE_EXTRA_TERMS`) |
| Multi-writer GPU baking (MoE / LatentMoE / LoopLM / mHC) | **Recipe-pack scripts (Mode 2)** | Executed via pack runbooks on GPU hosts; not inside the CPU `--executor real` envelope |
| FP8 `[128,128]` / NVFP4 PTQ / GGUF / EXL3 CLI codecs | **Not implemented in CLI** | FP8 `[128,128]` in `hydra-1-flash-a1.25` pack; NVFP4 PTQ via ModelOpt; EXL3 experimental method notes ([`exl3-native-editing.md`](exl3-native-editing.md)) |
| Conv1D (`gpt2`/`gpt_neo`/`gptj`) | **Fails closed** | No transpose heuristic; rejected at intake |
| Serving engine execution inside CLI | **Not implemented in CLI** | Gated externally via [`skills/serve-gate/`](../skills/serve-gate/SKILL.md) and [`serving-stacks.md`](serving-stacks.md); CLI records S5 skipped |
| Live behavioral efficacy / release approval | **Not executed by CLI** | Real CLI runs record S4/S5/S6/S7/SR/S10 skipped and end `not_eligible`; recipe numbers are matched run-record claims |
| LLM provider integration / remote publish API | **Not implemented** | Planner is offline & deterministic; no publish command exists |

See [AGENTS.md](../AGENTS.md), [methodology.md](methodology.md), [formats.md](formats.md),
[measurement.md](measurement.md), and [VERIFICATION.md](VERIFICATION.md).
