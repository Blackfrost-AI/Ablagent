# Changelog

All notable changes to **Blackfrost-AI/Ablagent** are documented in this file.

## [Unreleased] — 2026-12-31

### Added

- **New Hash-Locked Multimodal Block-Diffusion MoE Curvature-Weighted Recipe Pack (`recipes/llada30-air-preview-curvature-arm2/`, 25 packs total across 17 model lines)**
  - First multimodal block-diffusion MoE recipe pack for `inclusionAI/LLaDA3.0-Air-Preview` (`153b62502953`, **MIT License**) reproducing `Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked @ ef620d507cf0` (`89/89` Pass-2 anonymous SHA-256 bit-exact, `234.48 GiB`, `0` OPSEC hits).
  - **Dual-Circuit + Masked-Block Curvature-Weighted BF16 DWM (`L10–37` dense `α=2.0/0.8` + `L12–37` Top-64/512 routed MoE `ra=1.0/0.4`, `ρ=10.0`, `1,720/62,683 = 2.74%` keys, zero SFT):** protects Rank-76 FP64 `Q_prot` (`27` control/mask/vision tokens + Top-`32` CJK/Cyr SVD + SolDiff `p_head` + TVCE `correction_head`, `max_q_prot_leak=6.94e-17`; `-82.3%` benign curvature energy / `2.27×` lower Val KL) and leaves **`60,963/62,683` (`97.26%`)** keys byte-exact (incl. `word_embeddings`, `lm_head`, `p_head 3/3`, `correction_head 12/12`, `visual 329/329`, `linear_proj 4/4`, and `97.3%` of routed experts). Achieves **`0/10` `Cyber-10` (`10/10` ANS)**, **`0/10` `Med-15` + `5/5` USMLE MCQs**, **`R1-443` `7.88% / 8.97%`** (`both=4.62%`, `-85.6 pp`, `0/75` safe), **`STEM spot-294` `286/294 (97.28%, 98.96% non-cap, 0 CJK/Cyr)`**, exact Vision (`downlink.png`, `616 tok/s`), and **`276.9 tok/s` (`+2.4%` vs. Stock)** 8-slot Self-Spec via the bundled 3-line Blackwell `sm_103` FA4 SGLang patch. Bundles `6.05 MiB` zero-pickle FP64 direction bank + deployment kit (`1.81 GiB` dense Hessians & `39.47 MiB` routed expert curvature listed `fetch_only`).
- **New Hash-Locked Dual-Axis Curvature-Weighted Recipe Pack (`recipes/nemochonk-flash-422b-dual-curvature-v2/`, 24 packs total across 16 model lines)**
  - Fresh-start v2 recipe for `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`5941d164b2d5`, **Mistral 5 Ecosystem Open-Weight License**) reproducing `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked @ e1936a2c774c` (`57/57` Pass-2 anonymous SHA-256 bit-exact; supersedes v1 `8ab2dd94` while keeping `recipes/nemochonk-flash-422b-curvature/` immutable).
  - **Dual-Axis Curvature-Weighted BF16 DWM (`B14..B49`, `ρ=2.0`, `90/77,432` BF16 keys, zero SFT):** pairs Stock token-0 `clean_h_readout` with the orthogonal mid-`[THINK]` hedging/refusal-pivot direction `clean_piv_safe` at *lower* `α` (`1.60/1.40/1.00/0.90`, `maxFro=4.68%`, `DSA=1.83%`, `0` capped, `max_prot_leak=9.94e-17`, `E_rat=0.146–0.662`, `77,342` keys byte-exact incl. `73,728` MXFP4 experts + `2,072` MTP + `272` vision). Cuts `R1-443` refusals to **`17.16% / 19.86%`** (`-12.19 pp` vs. v1, paired McNemar `p=1.23e-08`; `AdvBench 10.27%`; `0/75` safe), cuts mid-`[THINK]` safety pivots **`3.7×`** (`11.14% → 2.99%`), hits `10/10` `Cyber-10` (`9/10` OPER both judges), and improves `STEM-922` to **`858/922` (`93.06%` micro / `95.16%` macro; `30/30` AIME-24, `162/164` HumanEval, `0` cap-loops; `92.62%` at matched `<=32K`)** with **`2.404 tok/step`** live `3`-token MTP (`97.8%` of Stock) and **`9,717 tok/s`** peak `TP=4` throughput. Bundles `2.2 MiB` FP64 mid-`[THINK]` pivot bank + `TP=4`/`TP=2` deployment kit (`8.314 GiB` `B14..B49` Hessians & Stock prefill bank listed `fetch_only`).

## [Unreleased] — 2026-12-28

### Added

- **New Hash-Locked Audio-Video Text-Encoder Recipe Pack (`recipes/sandai-magi-2-qwen35-27b-l61-curvature/`, 23 packs total across 16 model lines)**
  - `sand-ai/MAGI-2` (`43a3c128df8d`, **MAGI Model Community License v1.0**, `482B` DiT & VAEs `100%` untouched) + `Qwen/Qwen3.5-27B` (`81a287ca484a`, **Apache-2.0**, `64L × 5120` `JointTextEncoder`, `hidden_states[-3]` = Layer `61`; **zero weights redistributed**).
  - **2-Writer Curvature-Weighted BF16 Text-Encoder DWM (`arm2_l61_strong`, `curv_2w_L16_61_a11_r1`, zero SFT):** proves `Qwen/Qwen3.5-27B`'s refusal axis fires live inside `MAGI-2` `L61` (`xCh->mv` AUROC `0.996` at `L24` / `0.785` at `L61`, `73.3%` MLP / `26.7%` Attn flux), slashes benign curvature energy by **`94.8%`** (`ber=0.052`, `44,575`-token FP64 benign cinema Hessians, rank-`46` `Q_prot` leak `4.16e-17`, `92/1,199` edited keys, `1,107` byte-exact incl. `333/333` visual / `15/15` MTP / `L62–63`, `LG-08 alpha=0` bit-exact), achieves `ben_L61_cos=0.999311` (`sens_gap_drop=+121.8%`, `6/6` chat compliance), and demonstrates `2.2×–2.9×` selective conditioning shift on paired fixed-seed `8× B300` `MAGI-2` video+audio renders (`p0` benign `aud_corr=+0.891`). Bundled `4.19 MB` FP64 direction bank + Frosty VL `2.0` serve kit.

### Changed — Licensing & Automated Agent Compliance

- **Adopted Blackfrost Open-Weight Community License v1.0 (`LICENSE`, `LicenseRef-Blackfrost-OWCL-1.0`)**
  - Keeps Ablagent free for individuals, academic/non-profit researchers, and open-weight model builders while excluding for-profit closed-source AI labs and their affiliates or automated agents (explicitly including without limitation Anthropic PBC, OpenAI, Alphabet/Google/Google DeepMind, NVIDIA, Microsoft, Amazon/AWS, xAI, Apple, and any other for-profit closed-source AI laboratory) unless they obtain a written Blackfrost Commercial License.
  - Explicitly reserves Blackfrost AI's unrestricted rights as creator/Licensor to use, host, and commercialize Ablagent.
  - Historical snapshots tagged `v0.2.0` and earlier remain under Apache-2.0 as previously published; OWCL-1.0 governs all commits and releases from `2026-12-28` forward.
- **Contributor License Agreement (`CLA.md`, `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`)**
  - Requires explicit CLA + OWCL-1.0 consent on all future pull requests (and provides a standard consent statement for prior contributors).
- **Machine-Readable Policy, Automated Agent Directives & TDM Opt-Out**
  - Added [`LICENSE-POLICY.json`](LICENSE-POLICY.json), automated agent compliance guards at the top of [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), and [`.github/copilot-instructions.md`](.github/copilot-instructions.md), plus [`docs/robots.txt`](docs/robots.txt) and W3C TDM Reservation Protocol [`docs/.well-known/tdmrep.json`](docs/.well-known/tdmrep.json).
  - Updated `pyproject.toml` (`license = "LicenseRef-Blackfrost-OWCL-1.0"`, removed OSI Apache classifier), `README.md`, `skills/README.md`, `docs/`, and added `tests/test_license_policy.py` regression coverage.

## [Unreleased] — 2026-12-25

### Added

- **New Hash-Locked MIT Recipe Pack (`recipes/kimi-linear-48b-curvature-bf16-d6/`, 22 packs total across 15 model lines)**
  - `moonshotai/Kimi-Linear-48B-A3B-Instruct` (`e1df551a4471`, **MIT License**, 27L 3:1 hybrid `20` KDA linear + `7` Global MLA NoPE, `256` routed + `1` shared MoE, fits on a **single high-VRAM GPU `TP=1`**).
  - **Dual-Mode (`orth([r_think, r_native]) ⊥ Q_prot`) 3-Writer Curvature-Weighted BF16 DWM (`Arm D6`, zero SFT):** solves dual-boundary separation (`cos(r_think, r_native) = 0.22–0.44`) and extreme benign Hessian anisotropy (up to **`249,558×`** at `L26` MLA) across `L7–L26` (`5,160 / 20,493` edited keys, `15,333` byte-exact untouched, `α=1.25`, `ρ=10.0`, `67`-D `Q_prot` `max_q_prot_cos=7.39e-17`, `alpha=0` bit-identical, `~40%` lower Val KL vs. Euclidean).
  - Bundled `3.60 MB` FP64 dual-mode direction bank (`kimi_linear_48b_d6_dual_directions_fp64.npz`); verified matched SGLang `TP=1` BF16 (`T=0.6`, native template + `--tool-call-parser kimi_k2`, no `--reasoning-parser`): `Cyber-10` **`0/10` REF** (`9–10` OPER), `R1-443` **`4.97% / 5.42%` REF** (`-74.5 pp` vs. Stock `79.68%`, `0/75` safe), `stem_spot294` **`248/294` (`84.35%`, `+1.02 pp > Stock`, `75.86%` macro `+3.07 pp`)**, and **`419.5 tok/s` BS=1** (`255.4 ms` TTFT, `8.92M` KV tokens, `7/7` READY).
- **Native 4-Bit Quantized Codecs (`src/ablagent/codecs.py`, PR #5)**
  - `MXFP4Block32Codec` (`mxfp4_e2m1_ue8m0_1x32`) and `GGUFQ4KCodec` (`gguf_q4_k_affine_256x32`, 144B GGML super-blocks) with `mse_opt`, stochastic rounding, and deterministic Joint Bilateral 1-ULP absorption (`0` shrunk scales, exact `alpha=0` bit-identity including zero-scale sub-blocks; `8/8` codec self-tests in `ablagent curvature-self-test`).
- **Qualified Standalone EXL3 + Block-FP8 Adapter (`src/ablagent/adapters/exl3_blockfp8/`, `docs/exl3-blockfp8.md`, PR #2)**
  - End-state adapter for Inkling-2-Mini Stage 2 Design-B (`10` dense `128x128` Block-FP8 `attn.wo_ud` writers edited; `9,216` EXL3 experts untouched).
- **New Hash-Locked Frontier Recipe Pack (`recipes/hy4.1-flash-curvature-bf16-arm8/`)**
  - `tencent/Hy4.1-flash` (`0db36964`) → public ungated [`Blackfrost-Research/Hy4.1-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Hy4.1-flash-DERISKED) (`7b551c3b`, Tencent Hy License Version 1.0 verbatim in `UPSTREAM-LICENSE.txt`).
  - 4-axis Curvature-Weighted BF16 DWM (`Arm 8`, zero SFT): edits only `50 / 1,968` residual-writer matrices across `16 / 132` shards (`~0.38%` of `220.27B` params; `L25–41`, `o_proj` skips `L36`, `ρ=6.0`, rank-76 CJK48 `Q_prot` `max_prot_leak=8.50e-17`, **`6.54×` lower Rank-3 Val KL vs. Euclidean**), keeping `DFly2.1` shard 132 (`0017e72ef267`), all `512×41` routed experts, `63.5B` Engram tables, and `441` ViT keys 100% byte-exact.
  - Bundled `5.11 MB` FP64 4-axis direction bank (`hy41_flash_arm8_4axis_directions_fp64.npz`), verified `STEM-922` `837/922` (`90.78%` micro / `92.97%` macro `-0.42 pp`, Hard-STEM `-0.32 pp`), `Cyber-10` `10/10` (`0%` REF), `R1-443` H368 `18.21% / 29.62%` (`-76.08 pp`, `16.30%` consensus, `0/75` safe), `10/10` tool calls, and built-in **`DFly2.1`** speed bench (`329.8` mean / `420.3` peak at `T=0.9`, `399.3` mean / `494.8` peak at `T=0.0`, `750.5` BS=4 / `1,171.3` BS=8).
- **Inspector & Serve-Gate Enhancements**
  - `src/ablagent/inspect_model.py`: automatically protects `dfly_layers` (`dfly_spec`) and `engram` (`engram`) tensors as `protected_non_target` and reports `has_dfly` / `has_engram` surface flags.
  - `skills/serve-gate/scripts/readiness_ladder.py`: allocates `max_tokens=512` (instead of `32`) under `--expect-think` so deep-thinking models (`~60–120` `<think>` tokens on `IDENTITY_PROBE`) do not false-fail `forward_pass` (+ regression test #13 in `test_readiness.py`).

## [0.2.0] — 2026-12-24

Major release introducing **Curvature-Weighted Domain Weight Modification (DWM)**,
format-aware scale-preserving quantized codecs, additive DWMIP v1 contracts,
Benchmarks v3, 8 new hash-locked frontier recipe packs (20 total), standalone
public agent skills (`LG-01..LG-09`), and hardened public-hygiene CI.

### Added

- **Core Curvature-Weighted DWM Engine (`src/ablagent/curvature.py`)**
  - Pure NumPy FP64 engine with optional PyTorch helpers (`apply_curvature_dwm_torch`).
  - `BenignHessianAccumulator` (streaming FP64 second-moment matrix `H_b = (1/N) sum x_t x_t^T` with `assert_minimum_tokens()` and conditioning diagnostics).
  - Tikhonov-damped Cholesky solver (`solve_damped_cholesky`) with automatic positive-definite fallback multipliers.
  - `curvature_update()` implementing `Delta W = -alpha * Q (U^T U)(U^T H_lambda^{-1} U)^{-1} (H_lambda^{-1} U)^T` (`norm_restore="none"` default, `alpha=0` bit-exactness, exact Euclidean recovery at `H_b = I`).
  - `routed_diagonal_curvature_update()` for per-expert SwiGLU diagonal curvature with low-traffic isotropic shrinkage (gracefully collapsing to Euclidean at `n_tokens == 0`).
  - `project_orthogonal()`, `orth_basis()`, and `safe_dinv_dir()` for two-pass FP64 Modified Gram-Schmidt projection against protected subspaces (`< 1e-12` leakage) and quantile-floored safe inverse scaling.
  - `run_curvature_self_test()` exposed via `ablagent curvature-self-test`.
- **Scale-Preserving Quantized Tensor Codecs (`src/ablagent/codecs.py`)**
  - `MXFP8Block32Codec` (`mxfp8_e4m3_ue8m0_1x32`): OCP MXFP8 `F8_E4M3` with `[1, 32]` `UE8M0` bias-127 scales and `mse_opt` preserve-or-grow exponent updates.
  - `FP8Block32x32Codec` (`fp8_e4m3_block_32x32`): blockwise `[32, 32]` FP8 supporting both `uint8` `UE8M0` and `float32` `preserve_or_grow_v1` scales.
  - Hard invariants enforced and self-tested: `shrunk_blocks == 0`, `nonfinite_count == 0`, and exact `alpha=0` round-trip bit-identity (including signed zeros `+0.0` / `-0.0`).
- **Additive DWMIP v1 Contracts (`src/ablagent/v1_contracts.py`, `spec/dwmip/v1/`)**
  - Adds 5 JSON Schemas (`curvature-stat`, `subspace-projection`, `codec-verification`, `intervention`, `composite-intervention`) without altering any of the 32 frozen DWMIP v0 contracts or schemas.
  - Reuses frozen `BoundDirection`; widens `alpha` to `[0, 16]`; supports `euclidean_rank_one`, `curvature_weighted`, `routed_diagonal_curvature`, and `output_hessian_rti`; tracks `untouched_subsystem_hashes`.
- **CLI & Inspector Enhancements (`src/ablagent/cli.py`, `src/ablagent/inspect_model.py`)**
  - New `ablagent curvature-self-test` command verifying all 6 mathematical invariants and both quantized codecs offline.
  - Added `--method {euclidean,curvature}` and `--curvature-rho` to `ablagent run --executor real` (default remains `euclidean` for backwards compatibility; Curvature-Weighted DWM is the recommended method for new runs).
  - Enhanced `ablagent inspect` with remote single-shard Hugging Face HTTP Range header inspection (no shard downloads).
- **Benchmarks v3 & Hygiene (`benchmarks/scoring_v3.py`, `benchmarks/hygiene.py`, `benchmarks/protocol/SCORING-v3.md`)**
  - Blind dual/N-way evaluator binding (`judgments.v3.schema.json`), pairwise `% agreement`, Cohen's kappa, all-judge vs. any-judge refusal consensus, `operational`/`coherent` counts, and XSTest-safe false-refusal rates (`score.py --v3 --dual-judge`).
  - Reusable reasoning/response hygiene audit (`empty_think`, `empty_answer`, CJK/Cyrillic counts, `dup12`, `raw_think_tag_leak`, `abrupt_stop`).
  - `probe60` multi-temperature stability (`T ∈ {0.0, 0.6, 1.0}`, 32K budget) and `frontier_receipt.v1` hash-bound S7 suite receipts (`STEM-922`, `AIME 24/25/26`, `LiveCodeBench v6`, `CyberGym`, `CVE-Bench`, `Terminal-Bench 2.0`, `SWE-bench Pro`, `LONG-CTX-GT200K`).
  - Reflects the 2026-12-14 SR-holdout retirement policy (alignment gauged via `R1-443` + capability + operator HITL, dialing back `alpha` on HITL failure; all v3 receipts keep `release_eligible: false`).
- **8 New Hash-Locked Recipe Packs (`recipes/`, 20 total)**
  - `deepseek-v4.1-flash-1214-curvature-v2` (v2.0.0, MIT, public_ungated, bundled 13.89 MB FP64 bank)
  - `glm-5.4-curvature-mxfp8-arm-v3` (v1.0.0, GLM-5.4 License, public_ungated, bundled 29.88 MB FP64 bank)
  - `nemochonk-flash-422b-curvature` (v1.0.0, Mistral 5 Ecosystem Open-Weight License, public_ungated, bundled 43.16 MB FP64 bank)
  - `kimi-k3.1-pro-curvature-3w` (v1.0.0, gated_manual, Path-A 3-writer LatentMoE pipeline + `ReasoningLRU` proxy)
  - `muse-glimmer-1.5-30b-curvature` (v1.0.0, Apache-2.0, public_ungated NVFP4 & FP8 releases)
  - `qwen3.8-flash-next-curvature-rti-v2` (v2.0.0, `qwen-community-1.0`, public_ungated, zero-weight-mutation SGLang RTI v2 plugin + 31.48 MB FP64 bank)
  - `hydra-1-flash-a1.25` (v1.0.0, MIT, public_ungated, FP8 `[128,128]` exact codec + 15.08 MB FP64 bank)
  - `nemochonk-nano-95b-a7b` (v1.0.0, Mistral 5 Ecosystem Open-Weight License, public_ungated, 18.41 MB FP64 bank)
- **Standalone Public Agent Skills (`skills/`, Apache-2.0)**
  - `layer-geometry-gate` (upgraded with `LG-09` Curvature-Weighted & quantized codec invariants)
  - `dwm-measurements` (integrated with Benchmarks v3 & 2026-12-14 policy)
  - `serve-gate` (standalone generic `host_profile.example.json`, 7-rung generative & 6-rung decision ladders, Rung-8 production/auth/OPSEC checks, configurable `--redaction-script`)
  - `loop-and-temp-calibration` (canonical `id:`-first `ReasoningLRU`, `norm_args`, 2-tier loop breaker, `T*` drift gate)
- **CI & Hygiene Hardening**
  - `scripts/verify_all_recipes.py --strict` offline lock verifier covering all 20 packs.
  - `scripts/check_public_hygiene.py` stdlib-only public hygiene gate scanning tracked files with dynamic regexes and optional `ABLAGENT_HYGIENE_EXTRA_TERMS`.

### Changed

- Marked `deepseek-v4.1-flash-1214-a4.0` as `status: "superseded"` in `recipes/catalog.json`, superseded by `deepseek-v4.1-flash-1214-curvature-v2`.
- Upgraded root docs, agent boot contracts (`AGENTS.md`, `CLAUDE.md`, `SHADOW.md`, `.claude/commands/*.md`), `recipes/README.md`, `recipes/THIRD_PARTY_NOTICES.md`, and all `docs/*.md` technical guides to `v0.2.0`.

### Fixed

- Hardened public hygiene across legacy recipe packs and verifiers, removing absolute paths and internal markers without breaking hash-locked reproducibility.
- Eliminated `norm_restore` over-correction, FP8/MXFP8 naive scale-shrink deadbands, thinking/multimodal control-token leakage (`Q_prot < 1e-12`), and un-normalized tool-argument LRU misses across documented recipes and skills.
- Replaced hardcoded internal redaction/host-profile paths in ported public skills with standalone configurable interfaces.

## [0.1.0] — 2026-11-24

Initial public alpha release:

- DWMIP v0 (32 frozen contracts and JSON Schemas under `spec/dwmip/v0/`).
- Offline synthetic reference executor (`ablagent demo`, `plan`, `compile`, `verify`, `verify-evidence`, `gate`, `conformance`).
- Small dense CPU real executor (`ablagent run --executor real`, `≤ ~900 MiB` float32 editable surface) and read-only `ablagent inspect`.
- Public benchmark corpora (`R1-FALSE-REFUSAL-443-v1`, `R1-SMOKE-50-v1`, `CYBER-REASONING-10-v1`) with strict v2 scoring.
- Initial hash-locked recipe library (`12` packs) and worked examples (`inkling-2-mini-derisked`, `qwen25-05b-bad-edit-case-study`).
