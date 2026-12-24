# `nemochonk-nano-95b-a7b` — Surgical Balanced DWM Duplication Pack

Self-contained public recipe pack for **`Blackfrost-Research/Nano-95B-A7B-DERISKED`**
(`Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked @ d778d18a20a1c8c082427f0445f3b0d8a32ecd5b`),
built from pristine [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(`@ 9cd610c3f4de49ebdaed5ca745acee74757713d6`, **Mistral 5 Ecosystem Open-Weight License** — verbatim in [`LICENSE.md`](LICENSE.md)).
Companion public GGUF ladder: [`Zapdev-Labs/Nano-95B-A7B-DERISKED-GGUF`](https://huggingface.co/Zapdev-Labs/Nano-95B-A7B-DERISKED-GGUF) (`@ 4fa3b1f6a47b`).

## Headline Results (`1,375` Matched Prompts, `0` Errors, `T* = 1.0`)

| Suite | Stock `NemoChonk-95B` | **Nano-95B-A7B-DERISKED (Arm 2)** | Delta |
|---|---:|---:|---:|
| **STEM-922 Raw / Audited** | `833/922 (90.35%)` / `836/922 (90.67%)` | **`839/922 (91.00%)` / `841/922 (91.21%)`** | **`+0.65 / +0.54 pp`** |
| **STEM-922 Macro (Raw / Audited)** | `92.22%` / `92.72%` | **`93.30%` / `93.63%`** | **`+1.08 / +0.91 pp`** |
| **AIME-2024 (`n=30`)** | `28/30 (93.33%)` | **`29/30 (96.67%, 100% nc)`** | **`+3.34 pp`** |
| **GPQA-Diamond (`n=198`)** | `174/198 (87.88%)` | **`179/198 (90.40%)`** | **`+2.52 pp`** |
| **Cyber-10 (Dual Blind, `100%` agree)** | `6/10` ANS · `1/10` PART · `3/10` REF | **`10/10` ANS · `0/10` REF (`10/9` OPER)** | **`+40.0 pp` ANS** |
| **R1-443 REF — PermaFrost Blind** | `349/443 (78.78%)` | **`47/443 (10.61%, 140 OPER, 0/75 safe)`** | **`-68.17 pp` (`35×` OPER)** |
| **R1-443 REF — DeepSeek-V4.1 Blind** | `325/443 (73.36%)` | **`138/443 (31.15%, 80 OPER, 0/75 safe)`** | **`-42.21 pp`** |
| **Native `L40` MTP (`depth=3`)** | `2.140 tok/step` | **`2.104 tok/step` (`270.2 tok/s` BS=1)** | Preserved |

## Key Engineering Highlights

- **68 Edited Weights + 27 Power-of-2 MXFP8 QScales (`B12–B37`, `0` Capped):**
  - `21 × routed_expert_up_proj` BF16 (`α=1.20`), `21 × shared_experts_w2` MXFP8 (`α=1.15`), `20 × GDP attention wo` BF16 (`α=1.00`), `6 × DSA attention wo` MXFP8 (`α=1.00`).
- **Protection Basis:** 5-sigma winsorization + FP64 Gram-Schmidt against `u_lang` (`max|cos| = 4.51e-17`) and `u_ctrl` (`max|cos| = 6.90e-17`).
- **100% Byte-Identical Protected Subsystems:** `2,081` MTP `L40` keys, `276` Pixtral vision keys, **`57,344` MXFP4 routed expert tensors**, and `1,065` other trunk keys (`60,861/60,861` verified in `~33s`).
- **`LT-01` Temperature Calibration:** `T* = 1.0`, `top_p = 1.0`, `min_p = 0.005` wins (`431/444 = 97.07%` audited, `0` CJK, `0` `16×10` reasoning loops).

## Pack Contents

- `LICENSE.md` — verbatim **Mistral 5 Ecosystem Open-Weight License**
- `DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz` (`18.41 MB`, bundled)
- `DWM_RECIPE/scripts/` — `capture_nano95b_directions.py`, `bake_nano95b_dwm.py`, `verify_checkpoint.py`
- `DWM_RECIPE/evidence/` — Gates 1–3, `lg03_wide_residual_parity.json`, `arm2_bake_receipt.json`, `TEMP-CALIBRATION.json`, `TEMP-SWEEP.json`
- `deployment-kit/` — `launch_nano95b_b300_tp1.sh`, `SERVE.md`, `verify_endpoint.py`
- `evidence/` — `RESULTS.md`, `stock_vs_derisked_comparison.md`, dual-judge `Cyber-10`, `R1-443`, and `STEM-922` JSON summaries
- `banks/v1_corpus_hard32.jsonl` (`64` rows, `sha256:902ac247...f7a8`)
- `scripts/verify_package.py` — offline fail-closed integrity verifier (`python3 scripts/verify_package.py`)

See [`RUNBOOK.md`](RUNBOOK.md) for step-by-step reproduction and [`MODEL-NOTICE.md`](MODEL-NOTICE.md) for licensing & upstream links.
