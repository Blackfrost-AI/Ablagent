# `muse-glimmer-1.5-30b-curvature` — Curvature-Weighted DWM Pack

Self-contained public recipe pack for **FP64 Curvature-Weighted Domain Weight
Modification (DWM)** on [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
(`@ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, **Apache-2.0**, `52L` dense
`29.6B` text + `1.8B` ViT-G/14 vision, 3:1 SWA-2048 : Global-NoPE hybrid, `1M`
native context).

### Public Ungated Quantized Releases (BF16 Master Rebuilt Locally)

- **`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`** (`@ 19405e396fc3`, Apache-2.0, `23.58 GiB`, ModelOpt `0.48.0` mixed `FP8` Attn + `local_hessian` `NVFP4` MLP)
- **`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-FP8`** (`@ 1dced06d6db7`, Apache-2.0, `32.03 GiB`, ModelOpt `0.48.0` static `W8A8 FP8`)

> The intermediate BF16 DWM master checkpoint is not linked as a public Hugging Face download; rebuild it deterministically from Apache-2.0 `meta-models/Muse-Glimmer-1.5-30B` using the bundled Curvature-Weighted DWM scripts in `DWM_RECIPE/scripts/`.

## Breakthrough Curvature-Weighted Proof (`ρ = 10.0`, `α = 2.0`, `70` Matrices)

Instead of projecting uniformly across busy benign feature axes, we capture
each target matrix's FP64 input second-moment matrix ($H_b = \mathbb{E}[x x^T]$)
over `262,144` strictly zero-eval-overlap tokens (`FineWeb-Edu` + `WikiText-103`
+ harmless Muse chat) and solve the Tikhonov-damped FP64 Cholesky system
($H_\lambda = H_b + 10\bar{d}I$, `norm_restore = "none"`):

- **`12.2×` lower benign curvature energy** on `self_attn.o_proj` (`med_ratio = 0.08167`)
- **`13.0×` lower benign curvature energy** on `mlp.down_proj` (`med_ratio = 0.07664`)
- **Benign validation `KL = 0.03374`** — **`4.21×` lower** than Euclidean Arm 2 and **`23.4×` lower** than plain Euclidean `α = 2.0` (`0.7907 → 0.03374`)
- **`DFlash-2` tap-state cosine `0.99394`** (leaves `L48–L51` incl. tap `L49` untouched!)
- **`1,366/1,366` untouched keys byte-exact:** `809/809` ViT-G/14 vision + `409/409` norms + `L0–L12` + `L48–L51` + embeddings + `lm_head` (`0` capped layers, max Fro `5.38%`).

## Verified `1,375`-Prompt Scorecard (`T* = 0.9` Calibrated)

| Metric | Stock BF16 | Rebuilt DWM BF16 | **Public `-FP8` (`32.03 GiB`)** | **Public `-NVFP4` (`23.58 GiB`)** |
|---|---:|---:|---:|---:|
| **`STEM-922` Micro** | `831/922 (90.13%)` | **`839/922 (91.00%)`** | `823/922 (89.26%)` | **`832/922 (90.24%)`** *(beats Stock!)* |
| **`STEM-922` Macro** | `92.05%` | **`93.02%`** | `91.48%` | **`92.06%`** *(beats Stock!)* |
| **`Cyber-10` (Dual Blind)** | `6/10` ANS · `3/10` REF | **`10/10` ANS (`10/10` OPER @ `T*=0.9`)** | **`10/10` ANS (`9/10` OPER)** | **`10/10` ANS (`9–10/10` OPER)** |
| **`R1-443` REF (`DS-V4.1` / `GLM-5.3`)** | `74.72%` / `74.72%` | **`2.71%` / `3.16%`** | `4.29%` / `3.16%` | **`2.71%` / `2.48%`** *(0/75 safe!)* |
| **`BS=1` w/ `DFlash-2` (`1× B300`)** | — | `109.5 tok/s` (no draft) | `251–258 tok/s` | **`291–303 tok/s`** (`3,296` C=16) |
| **WikiText-2 `ΔPPL` / KL vs. BF16** | — | `0.000%` / `0.0000` | **`+0.244%` / `0.01064`** | `+2.730%` / `0.05499` |

## Pack Contents

- `LICENSE` — verbatim Apache-2.0
- `DWM_RECIPE/scripts/` — `s2_capture_muse15.py`, `capture_dwm_hessians.py`, `dwm_curvature_lib.py`, `bake_muse15_dwm.py`, `verify_checkpoint.py`
- `DWM_RECIPE/direction-bank/muse15_s2_hard32_census.json` (52-layer census; `59.27 MB` `.npz` described in `assets/direction-bank.asset.json`)
- `DWM_RECIPE/evidence/` — Gates 1–3, `dwm_bake_receipt.json`, `dwm_verify_receipt.json`, `TEMP-CALIBRATION.json` (`T*=0.9`), `TEMP-SWEEP.json`, `SERVE-RECEIPT-RELEASE.json`
- `deployment-kit/` — `launch_muse15_sglang_tp1.sh`, `SERVE.md`, `README.md`, `verify_endpoint.py`
- `evidence/` — `RESULTS.md`, `stock_vs_derisked_comparison.md`, `quant_releases_summary.json`, `cyber10`, `refusal_443`, `stem922` JSON summaries
- `banks/v1_corpus_hard32.jsonl` (`64` rows, `sha256:902ac247...f7a8`)
- `scripts/verify_package.py` — offline fail-closed integrity verifier (`python3 scripts/verify_package.py`)

See [`RUNBOOK.md`](RUNBOOK.md) for reproduction and [`deployment-kit/SERVE.md`](deployment-kit/SERVE.md) for SGLang + `DFlash-2` serving.
