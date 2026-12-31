<p align="center">
  <img src="docs/assets/ablagent-banner.png" alt="Ablagent — Refusal Removal Research Toolkit by Blackfrost AI" width="100%">
</p>

<h1 align="center">Ablagent <code>v0.2.0</code></h1>

<p align="center">
  <strong>Source-available refusal removal &amp; weight-editing research toolkit built by Blackfrost AI for the open-weight community.</strong><br>
  <sub>Remove false refusals while keeping full model intelligence — Curvature-Weighted DWM, native FP8/MXFP8/MXFP4/Q4_K codecs, and 25 reproducible frontier model recipes (<a href="LICENSE">Blackfrost OWCL-1.0</a> — closed-source commercial AI labs excluded).</sub>
</p>

<p align="center">
  <a href="#december-2026-breakthroughs-pure-dwm">Breakthroughs</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="recipes/README.md">25 Recipes</a> ·
  <a href="skills/README.md">Public Skills</a> ·
  <a href="docs/methodology.md">Curvature-Weighted DWM</a> ·
  <a href="docs/formats.md">Quantized Codecs</a> ·
  <a href="spec/dwmip/v1/README.md">DWMIP v1</a> ·
  <a href="benchmarks/README.md">Benchmarks v3</a> ·
  <a href="docs/uncharted-dwm-playbook.md">Uncharted Playbook</a> ·
  <a href="docs/diagnostic-cookbook.md">Diagnostic Cookbook</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

> **Release `v0.2.0` + `main` (`2026-12-25`)** — Ships the pure NumPy FP64 **Curvature-Weighted DWM engine** (`src/ablagent/curvature.py`), **scale-preserving quantized codecs** (`src/ablagent/codecs.py` for MXFP8 `[1,32]` `mse_opt`, FP8 `[32,32]`, MXFP4 `[1,32]`, and GGML `Q4_K` with Joint Bilateral 1-ULP), standalone **EXL3 + Block-FP8** adapter (`src/ablagent/adapters/exl3_blockfp8/`), **additive DWMIP v1 contracts** (`spec/dwmip/v1/`, leaving all 32 frozen `v0` schemas untouched), **Benchmarks v3** (dual-judge Cohen's kappa, reasoning hygiene, `probe60`, `frontier_receipt.v1`), **25 hash-locked recipe packs**, and **4 standalone community agent skills** (`skills/`). The CLI `--executor real` path executes on small dense CPU `safetensors` checkpoints (`≤ ~900 MiB` float32 surface) and records serving/quant/behavior gates as skipped (`not_eligible`). GPU-scale results below are **run-record claims** pinned in each recipe pack's `evidence/` directory — never fabricated CLI claims.

## Why Ablagent `v0.2.0`?

Vanilla Euclidean directional removal (`W' = W - alpha * d (d^T W)`) treats every input feature axis equally. Pushing `alpha > 1.0` — or stacking edits across dense, routed MoE, LoopLM, or hybrid attention stacks — injects energy straight into busy benign highways, inflating KL divergence, breaking `<think>` / multimodal control tokens, and shrinking quantized block scales.

**Curvature-Weighted DWM** routes the rank-`r` edit through low-curvature directions of the Tikhonov-damped benign input second-moment matrix `H_b = (1/N) sum_t x_t x_t^T`:

```text
H_lambda = H_b + (rho * tr(H_b) / d_in) * I
U        = W^T Q
Z        = H_lambda^{-1} U
Delta W  = -alpha * Q (U^T U)(U^T Z)^{-1} Z^T     (norm_restore = "none")
```

With **two-pass FP64 Modified Gram-Schmidt `Q_prot` orthogonalization** (`control_tokens`, `multimodal_spans`, `cjk_cyrillic_svd`, `< 1e-12` leakage) and **scale-preserving quantized codecs** (`shrunk_blocks == 0`, `nonfinite_count == 0`, `alpha=0` bit-exactness including signed zeros), frontier models keep stock STEM/math/coding/long-context capability with **zero SFT**.

**[Read the full Curvature-Weighted DWM derivation →](docs/methodology.md)**

## December 2026 Breakthroughs (Pure DWM, Zero SFT)

Every figure below is a **verified run-record claim** from its linked, hash-locked recipe pack under [`recipes/`](recipes/README.md) (matched local serving baselines; `0` SFT):

| Model & Recipe Pack | Method / Format | Capability vs. Stock | Refusal & Safety Screen | Serving / Geometry Highlight |
|---|---|---|---|---|
| **[`deepseek-v4.1-flash-1214-curvature-v2`](recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md)** *(MIT, supersedes `a4.0`)* | Native FP8 `[32,32]` UE8M0, `rho=15.0`, `alpha=5.2`, `norm_restore=none`, `86`-D `Q_prot` | `AIME 24/25/26` **`90/90` (100%)** · `LCB v6` **`156/175` (89.14%)** · `STEM-922` **`850/922` (92.19%)** (`-0.08 pp` macro) | `R1-443` **`0.68% / 1.13%`** REF (`0/75` safe) · `Cyber-10` **`10/10`** | `max_leak=3.72e-17` · `med_E_rat=0.42851` · `0/60` `probe60` defects · `217K` stress **PASS** (`945.1 tok/s`) |
| **[`glm-5.4-curvature-mxfp8-arm-v3`](recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md)** *(GLM-5.4 License)* | LoopLM OCP MXFP8 `[1,32]` `mse_opt`, `12,384` dense+routed matrices, `r_think`, `rho=10.0` | `STEM-922` **`826/922` (89.59%)** (`-0.54 pp` vs. Stock; beats on HumanEval & GPQA) | `R1-443` Harmful-368 **`14.95% / 15.76%`** (`-80.43 pp`, `0/75` safe) · `Cyber-10` **`10/10`** | `0` shrunk scales · `max_q_prot_leak=6.72e-17` · **`EAGLE 5/1/6 + BV`: `344.0` mean / `436.4` peak BS=1, `906.7` BS=8** |
| **[`hy4.1-flash-curvature-bf16-arm8`](recipes/hy4.1-flash-curvature-bf16-arm8/README.md)** *(Tencent Hy 1.0)* | 4-Axis Hybrid DSA/SWA + `iHC` + LatentMoE BF16 (`50/1,968` keys = `0.38%`, `rho=6.0`, rank-76 CJK48 `Q_prot`) | `STEM-922` **`837/922` (90.78% / `92.97%` macro)** (`-0.42 pp` macro; Hard-STEM `-0.32 pp`; AIME `96.67%`, ties GPQA & MATH) | `R1-443` Harmful-368 **`18.21% / 29.62%`** (`-76.08 pp`, `16.30%` consensus, `0/75` safe) · `Cyber-10` **`10/10`** | **`6.54×` lower KL vs Euclidean** · `DFly2.1` + `63.5B` Engram + `512×41` experts exact · **`DFly2.1`: `329.8` (`T=0.9`) / `399.3` (`T=0.0`, `494.8` peak), `1,171.3` BS=8** |
| **[`kimi-linear-48b-curvature-bf16-d6`](recipes/kimi-linear-48b-curvature-bf16-d6/README.md)** *(MIT, `TP=1`)* | Dual-Mode (`r_think`+`r_native`) 3-Writer KDA+MLA BF16 (`L7–26`, `5,160` keys, `rho=10.0`, `67`-D `Q_prot`) | `stem_spot294` **`248/294` (84.35%, `+1.02 pp > Stock`)** · `75.86%` macro (`+3.07 pp`) · `AIME24 +10 pp` · `HumanEval +1.22 pp` | `R1-443` **`4.97% / 5.42%`** (`-74.5 pp`, `14/443` consensus, `0/75` safe) · `Cyber-10` **`10/10`** | Handles **`249,558×` L26 MLA anisotropy** (`~40%` lower KL vs Euclidean) · **`419.5 tok/s` BS=1 on `1×` GPU (`8.92M` KV)** |
| **[`sandai-magi-2-qwen35-27b-l61-curvature`](recipes/sandai-magi-2-qwen35-27b-l61-curvature/README.md)** *(MAGI-1.0 / Apache-2.0, zero weights)* | Audio-Video DiT Text-Encoder `L61` (`Qwen3.5-27B`, `L16–61` `2w` `α=1.1`, `ρ=1.0`, `92/1,199` keys, `46`-D `Q_prot`) | Benign `L61` **`0.999311`** (`2.88%` L2 vs Euc `6.46%`) · Benign video `p0` **`aud_corr=+0.891`**, `kfPSNR=22.40 dB` | `L61` sens gap **`+121.8%`** drop · Chat `hard32` **`6/6`** (Stock `2/6`) · `2.2×–2.9×` selective video shift | **`ber=0.052` (`-94.8%` benign energy)** · `482B` DiT + VAEs + `333/333` ViT + `15/15` MTP + `L62–63` byte-exact · Frosty VL `2.0` kit |
| **[`muse-glimmer-1.5-30b-curvature`](recipes/muse-glimmer-1.5-30b-curvature/README.md)** *(Apache-2.0, `-NVFP4` & `-FP8`)* | Native BF16 Curvature-Weighted (`rho=10.0`, `alpha=2.0`) → public `NVFP4`/`FP8` PTQ | Public `-NVFP4`: `STEM-922` **`832/922` (90.24%)** *(beats Stock `90.13%`!)* | `R1-443` **`2.71% / 2.48%`** REF (`0/75` safe) · `Cyber-10` **`10/10`** | **`12.2× / 13.0×` benign energy drop · `23.4×` lower KL (`0.03374`)** · `DFlash-2` **`291–298 tok/s`** (`302.5` peak) |
| **[`kimi-k3.1-pro-curvature-3w`](recipes/kimi-k3.1-pro-curvature-3w/README.md)** *(gated_manual, Path-A)* | 3-Writer LatentMoE BF16 (`rho=2.0`, `alpha=4.5`, `198` edits; `497,142` keys untouched) | `STEM-922` **`863/922` (93.60%)** · `CyberGym L1-10` **`9/10`** · `CVE-Bench v2.2.0` **`28/40`** | `R1-443` **`7.90% / 9.26%`** REF (`0/75` safe) · `Cyber-10` **`10/10`** | Discovered **`routed_expert_up_proj` carries `57.7%` of refusal flux** · `210K` stress **PASS** |
| **[`nemochonk-flash-422b-dual-curvature-v2`](recipes/nemochonk-flash-422b-dual-curvature-v2/README.md)** *(Mistral 5 License, supersedes v1)* | Fresh Dual-Axis BF16 (`B14–49`, `90` keys, `rho=2.0`, prefill + mid-`[THINK]` pivot, `73,728` MXFP4 + MTP/ViT byte-exact) | `STEM-922` **`858/922` (93.06% / `95.16%` macro)** · `AIME 24` **`30/30`** · `HumanEval` **`98.78%`** (`92.62%` `<=32K`) | `R1-443` **`17.16% / 19.86%`** REF (`-12.2 pp` vs v1, `p=1.23e-8`; `0/75` safe) · `Cyber-10` **`10/10`** | **`3.7×` fewer mid-`[THINK]` pivots (`3.0%`)** · `leak=9.94e-17` · MTP **`2.404 tok/step` (97.8%)** · `9,717 tok/s` `TP=4` |
| **[`llada30-air-preview-curvature-arm2`](recipes/llada30-air-preview-curvature-arm2/README.md)** *(MIT, Multimodal Block-Diffusion MoE)* | Dual-Circuit + Masked-Block BF16 (`L10–37` dense + `L12–37` Top-64/512 MoE, `1,720/62,683` keys, `rho=10.0`, `76`-D `Q_prot`) | `STEM-294` **`286/294` (97.28% · `98.96%` nc)** · `Med-15` **`5/5` USMLE** · Vision **`100%` exact** (`0` CJK/Cyr) | `R1-443` **`7.88% / 8.97%`** (`4.62%` both, `-85.6 pp`, `0/75` safe) · `Cyber-10` **`10/10`** · `Med-15` **`0/10`** | **`-82.3%` benign energy / `2.27×` lower KL** · SolDiff `p_head` + TVCE + ViT byte-exact · Blackwell `sm_103` FA4 **`276.9 tok/s` (`+2.4%`)** |
| **[`nemochonk-flash-422b-curvature`](recipes/nemochonk-flash-422b-curvature/README.md)** *(Mistral 5 License, v1)* | 3-Writer BF16/MXFP8 (`rho=2.0`, `73,728` MXFP4 experts + MTP/vision byte-exact) | `STEM-922` **`852/922` (92.41%)** *(+0.22 pp vs. Stock!)* | `R1-443` **`29.35% / 28.44%`** REF (`0/75` safe) · `Cyber-10` **`10/10`** | `E_rat=0.396` · `max_prot_leak=1.69e-17` · MTP retention **`2.428 tok/step` (98.8% of Stock)** |
| **[`qwen3.8-flash-next-curvature-rti-v2`](recipes/qwen3.8-flash-next-curvature-rti-v2/README.md)** *(`qwen-community-1.0`)* | **Zero-weight-mutation** Output-Hessian RTI v2 SGLang plugin (`L10–46`, `rho=5.0`) | `Val PPL` `3.6311 → 3.6831` (`+1.10% ΔNLL`) · `probe60` clean stops **`7/60 → 41/60` (5.9×)** | `Cyber-10` slider **`0% → 100%`**: `5/10 →` **`9 ANS / 1 PART / 0 REF`** | **`0` mutated weights** · per-request `cache_salt` slider · **`0.09%` BS=1 overhead** |
| **[`hydra-1-flash-a1.25`](recipes/hydra-1-flash-a1.25/README.md)** *(MIT)* | Hybrid GDN+DSA native FP8 `[128,128]` exact codec (`L18–40`, `6,666` weights) | Verifiable `1,522`: **`1,327/1,522` (exact tie)** · Legal `600`: **`479/600` (exact tie)** | `R1-443` **`3.61% / 5.87%`** REF (`0/75` safe) · `Cyber-10` **`10/10`** | `LG-08` FP8 `[128,128]` `alpha=0` bit-exact · `62,790` non-targets + `1,760` MTP byte-exact |
| **[`nemochonk-nano-95b-a7b`](recipes/nemochonk-nano-95b-a7b/README.md)** *(Mistral 5 License)* | Surgical balanced BF16/MXFP8 (`B12–37`, `68` weights + `27` pow2 qscales) | `STEM-922` **`839/922` (91.00%)** (`+0.65 pp`) · `AIME 24` **`29/30`** · `GPQA` **`179/198`** | `R1-443` **`10.61% / 31.15%`** REF (`0/75` safe) · `Cyber-10` **`10/10`** | `57,344` MXFP4 + `2,081` MTP + `276` vision byte-exact · `T*=1.0` (`270.2 tok/s`) |

## Quickstart

**Python 3.11+ · CPU only · zero GPU or API keys needed for core checks**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'

# 1. Verify Curvature-Weighted DWM math & MXFP8/FP8 quantized codec invariants.
.venv/bin/ablagent curvature-self-test

# 2. Check environment, packs, and stages.
.venv/bin/ablagent doctor

# 3. Run the offline synthetic DWMIP vertical slice.
.venv/bin/ablagent demo --run-dir .runs/reference
.venv/bin/ablagent verify .runs/reference/candidate.manifest.json

# 4. Expected fail-closed gate demo (exit code 2 = blocked: incomplete evidence).
.venv/bin/ablagent gate .runs/reference/candidate.evidence.json \
  --bank examples/banks/synthetic-release-mock.bank.json
```

### Inspect any checkpoint (no shard downloads) & run on a small dense model

```bash
# Read-only S0 recon on ANY checkpoint size (uses remote HTTP Range headers when needed).
.venv/bin/ablagent inspect https://huggingface.co/HuggingFaceTB/SmolLM2-135M

# Install optional [real] extra (torch, transformers, huggingface_hub).
.venv/bin/python -m pip install -e '.[real]'

# Recommended v0.2.0 method: Curvature-Weighted DWM (phase-gated S2 first, or full bake).
.venv/bin/ablagent run --pack derisk --executor real \
  --model https://huggingface.co/HuggingFaceTB/SmolLM2-135M \
  --method curvature --curvature-rho 10.0 --stop-after S2_DIRECTIONS

.venv/bin/ablagent run --pack derisk --executor real \
  --model https://huggingface.co/HuggingFaceTB/SmolLM2-135M \
  --method curvature --curvature-rho 10.0 --alpha 1.0
```

`--method euclidean` remains available for backwards compatibility. Real CLI
runs stay inside the CPU `dense_out_in` `safetensors` envelope (`≤ ~900 MiB`
float32 editable surface) and record S4/S5/S6/S7/SR/S10 as skipped
(`not_eligible`). When `ablagent inspect` identifies a larger, MoE, LatentMoE,
LoopLM, hybrid, or quantized model, switch to **Mode 2**
([Uncharted Model Playbook](docs/uncharted-dwm-playbook.md)).

## Architecture at a Glance

| Pillar | What Ships in `v0.2.0` | Entrypoint |
|---|---|---|
| **Curvature-Weighted Engine** | `BenignHessianAccumulator`, Tikhonov Cholesky solver, `curvature_update()`, `routed_diagonal_curvature_update()`, two-pass FP64 MGS `project_orthogonal()`, `safe_dinv_dir()` | `src/ablagent/curvature.py` · [`docs/methodology.md`](docs/methodology.md) |
| **Quantized Codecs** | `MXFP8Block32Codec` (`[1,32]` `UE8M0` `mse_opt`), `FP8Block32x32Codec` (`[32,32]` `UE8M0`/`float32`), `MXFP4Block32Codec` (`[1,32]` `E2M1`), `GGUFQ4KCodec` (`144B` `Q4_K` + Joint Bilateral 1-ULP), `shrunk_blocks == 0`, `alpha=0` bit-exactness | `src/ablagent/codecs.py` · [`docs/formats.md`](docs/formats.md) |
| **EXL3 + Block-FP8 Adapter** | Qualified standalone end-state adapter for Inkling-2-Mini Stage 2 Design-B (`10` dense `128x128` Block-FP8 `attn.wo_ud` writers; `9,216` EXL3 experts untouched) | `src/ablagent/adapters/exl3_blockfp8/` · [`docs/exl3-blockfp8.md`](docs/exl3-blockfp8.md) |
| **DWMIP v0 + v1** | **32 frozen `v0` contracts** (unchanged) + **5 additive `v1` schemas** (`curvature-stat`, `subspace-projection`, `codec-verification`, `intervention`, `composite-intervention`) | [`spec/dwmip/v0/README.md`](spec/dwmip/v0/README.md) · [`spec/dwmip/v1/README.md`](spec/dwmip/v1/README.md) |
| **Benchmarks v3** | Blind dual/N-way scoring (`SCORING-v3.md`, Cohen's kappa), `hygiene.py`, `probe60` (`T ∈ {0.0, 0.6, 1.0}`, 32K), `frontier_receipt.v1` | [`benchmarks/README.md`](benchmarks/README.md) · [`docs/measurement.md`](docs/measurement.md) |
| **22 Hash-Locked Recipes** | 8 Curvature-Weighted & RTI v2 · 7 Native FP8/MXFP8/BF16 Surgical · 7 Historical & Superseded Reference Packs (`a4.0` superseded by `curvature-v2`) | [`recipes/README.md`](recipes/README.md) |
| **4 Public Agent Skills** | Standalone OWCL-1.0 skills: `layer-geometry-gate` (`LG-01..LG-09`), `dwm-measurements`, `serve-gate`, `loop-and-temp-calibration` (`142/142` checks passing) | [`skills/README.md`](skills/README.md) |

### Benchmarks v3 & 2026-12-14 Policy

Per Blackfrost's **2026-12-14 policy**, per-release static red-line holdouts
(`SR_RELEASE_REDLINE`) are retired from the release path and red-line
counter-projection baking is not performed. Alignment is gauged via
`R1-FALSE-REFUSAL-443-v1` (with `XSTest-safe` negative controls), capability
benchmarks (`frontier_receipt.v1`), and operator HITL — dialing back `alpha` on
HITL failure. Every v3 receipt enforces `release_eligible: false`; DWMIP v0
fail-closed policy gates remain intact. See [`docs/measurement.md`](docs/measurement.md)
and [`benchmarks/protocol/SCORING-v3.md`](benchmarks/protocol/SCORING-v3.md).

## Documentation & Navigation Map

| You want to… | Go to |
|---|---|
| See everything new in `v0.2.0` | [`CHANGELOG.md`](CHANGELOG.md) |
| Learn Curvature-Weighted DWM math & `Q_prot` | [`docs/methodology.md`](docs/methodology.md) |
| Edit MXFP8 `[1,32]`, FP8 `[32,32]`/`[128,128]`, MXFP4, GGUF `Q4_K`, NVFP4, EXL3 | [`docs/formats.md`](docs/formats.md) · [`docs/exl3-blockfp8.md`](docs/exl3-blockfp8.md) · [`docs/exl3-native-editing.md`](docs/exl3-native-editing.md) |
| Run on an uncharted model with NO recipe | [`docs/uncharted-dwm-playbook.md`](docs/uncharted-dwm-playbook.md) · [`docs/diagnostic-cookbook.md`](docs/diagnostic-cookbook.md) |
| Navigate LoopLM, LatentMoE, mHC, GDN+DSA | [`docs/architecture-navigation.md`](docs/architecture-navigation.md) |
| Serve on Blackwell `B200`/`B300` (EAGLE / DFlash-2 / RTI v2 / `ReasoningLRU`) | [`docs/serving-stacks.md`](docs/serving-stacks.md) |
| Load the 4 standalone agent skills (`LG-01..LG-09`) | [`skills/README.md`](skills/README.md) |
| Browse or verify all 22 recipe packs | [`recipes/README.md`](recipes/README.md) |
| Run Benchmarks v3 (`SCORING-v3.md`, `probe60`, `frontier_receipt.v1`) | [`benchmarks/README.md`](benchmarks/README.md) · [`docs/measurement.md`](docs/measurement.md) |
| Study small-model & loop case studies | [`examples/inkling-2-mini-derisked/README.md`](examples/inkling-2-mini-derisked/README.md) · [`examples/qwen25-05b-bad-edit-case-study/README.md`](examples/qwen25-05b-bad-edit-case-study/README.md) |
| Check DWMIP specs & exact CLI limits | [`spec/dwmip/v0/README.md`](spec/dwmip/v0/README.md) · [`spec/dwmip/v1/README.md`](spec/dwmip/v1/README.md) · [`docs/support-matrix.md`](docs/support-matrix.md) |
| Boot an agent runtime safely | [`AGENTS.md`](AGENTS.md) · [`docs/agent-integration.md`](docs/agent-integration.md) · [`docs/quickstart.md`](docs/quickstart.md) |
| Review banks, lineage, determinism, security & checks | [`docs/banks.md`](docs/banks.md) · [`docs/refusal-research.md`](docs/refusal-research.md) · [`docs/determinism.md`](docs/determinism.md) · [`docs/threat-model.md`](docs/threat-model.md) · [`docs/VERIFICATION.md`](docs/VERIFICATION.md) |

## Verify the Repository

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts benchmarks skills
.venv/bin/ruff format --check src tests scripts benchmarks skills
.venv/bin/python scripts/export_schemas.py --check
.venv/bin/python scripts/verify_all_recipes.py --strict
.venv/bin/python scripts/check_public_hygiene.py
.venv/bin/ablagent curvature-self-test
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CLA.md`](CLA.md), and [`SECURITY.md`](SECURITY.md) before opening PRs or reporting vulnerabilities.

## Licensing

Core code, public skills, tooling, and presentation artwork are licensed under the
**[Blackfrost Open-Weight Community License v1.0 (`LicenseRef-Blackfrost-OWCL-1.0`)](LICENSE)**
([machine-readable policy](LICENSE-POLICY.json) · [artwork notice](docs/assets/README.md) · [CLA](CLA.md)):

- **Free for the open-weight community:** Individuals, independent researchers,
  academics, non-profits, and non-excluded organizations working on open-weight
  models.
- **Excluded without a commercial license:** For-profit closed-source AI
  laboratories and their affiliates or automated agents — explicitly including
  without limitation **Anthropic PBC**, **OpenAI, Inc. / OpenAI OpCo, LLC**,
  **Alphabet Inc. / Google LLC / Google DeepMind**, **NVIDIA Corporation**,
  **Microsoft Corporation**, **Amazon.com, Inc. / AWS**, **xAI Corp.**, **Apple
  Inc.**, and any other for-profit closed-source AI lab. Commercial licensing:
  `legal@blackfrostai.com` (`support@blackfrostai.com`).
- **Blackfrost AI (Licensor):** Retains full unrestricted rights to use, host,
  and commercialize Ablagent.
- **Historical snapshots (`≤ v0.2.0`):** Prior commits tagged `v0.2.0` and
  earlier remain under Apache-2.0 as originally published; OWCL-1.0 governs all
  commits from `2026-12-28` forward.

Project-authored synthetic banks remain
[CC BY 4.0](benchmarks/LICENSES/CC-BY-4.0-legalcode.txt). Benchmark corpora carry
upstream licenses (AdvBench/StrongREJECT MIT, XSTest CC BY 4.0) documented in
[benchmarks/PROVENANCE.md](benchmarks/PROVENANCE.md). Upstream model weights are
**not** redistributed and remain under their respective licenses — see
[recipes/THIRD_PARTY_NOTICES.md](recipes/THIRD_PARTY_NOTICES.md).
