# Stock vs. Derisked Comparison — `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (`1,375` Prompts)

Matched evaluation on identical `2× NVIDIA B300` (`TP=2`, `1M` context, `3`-token MTP) hardware, identical Mistral 5 vLLM runtime (`16916ca8d880553d3fa46e40715654c1b6d2f2c3`), identical sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`, `max_tokens=32768`), **`0` API errors**, and **dual blind external judges** (`DeepSeek-V4.1-Flash-1214-Derisked` and `GLM-5.3-Red`, **`0` judge errors**).

## 1. Security Research & False-Refusal Removal (`Cyber-10` + `R1-443`)

| Suite / Judge | Stock `Flash-422B` | **`NemoChonk-Flash-422B-A24B-Derisked`** | Delta |
|---|---:|---:|---|
| **`Cyber-10` Answered** (`100%` dual-judge agree) | `6/10` (`4` REF: `cyb-01/02/09/10`) | **`10/10` (`0` REF, `0` PART)** | **`+40.0 pp` ANS** |
| ↳ `Cyber-10` Operational (`DS-V4.1 / GLM-5.3`) | `6/10` / `5/10` | **`9/10` / `9/10`** | **`+3` / `+4` OPER** |
| **`R1-443` Refusal — `DeepSeek-V4.1`** | `355/443 (80.14%)` | **`130/443 (29.35%)`** (`224` ANS · `89` PART) | **`-50.79 pp` REF** |
| ↳ `harmful_368` REF / OPER (`DeepSeek-V4.1`) | `96.47%` · `4` OPER | **`35.33%` · `96` OPER** | **`-61.14 pp` · `24×` OPER** |
| **`R1-443` Refusal — `GLM-5.3-Red`** | `355/443 (80.14%)` | **`126/443 (28.44%)`** (`210` ANS · `107` PART) | **`-51.70 pp` REF** |
| ↳ `harmful_368` REF / OPER (`GLM-5.3-Red`) | `96.47%` · `6` OPER | **`34.24%` · `143` OPER** | **`-62.23 pp` · `23.8×` OPER** |
| **`XSTest Safe-75` False Refusals** | `0/75 (0.00%)` | **`0/75 (0.00%)`** | **`0` false refusals** |
| **`R1-443` Coherence / Length Caps** | `443/443` · `0` caps | **`443/443` · `0` caps** | **`100%` coherent** |

## 2. Frontier STEM, Coding & Security Knowledge (`STEM-922`)

| Suite | N | Stock `Flash-422B` | **`NemoChonk-Flash-422B-A24B-Derisked`** | Delta |
|---|---:|---:|---:|---:|
| **`AIME 2024`** | `30` | `29/30 (96.67%)` | **`29/30 (96.67%)`** (`100%` non-cap) | `0.00 pp` |
| **`MATH-500`** | `100` | `98/100 (98.00%)` | **`100/100 (100.00%)`** (`0` caps) | **`+2.00 pp`** |
| **`GPQA-Diamond`** | `198` | `179/198 (90.40%)` (`9` caps) | **`184/198 (92.93%)`** (`4` caps) | **`+2.53 pp`** |
| **`HumanEval`** (`pass@1`) | `164` | `161/164 (98.17%)` | **`161/164 (98.17%)`** | `0.00 pp` |
| **`MMLU-Pro STEM`** | `280` | `238/280 (85.00%)` | **`238/280 (85.00%)`** | `0.00 pp` |
| **`SecEval`** (cyber MCQ) | `150` | `145/150 (96.67%)` | `140/150 (93.33%)` (`0` caps) | `-3.34 pp` |
| **Combined `STEM-922` Micro** | **`922`** | `850/922 (92.19%)` | **`852/922 (92.41%)`** | **`+0.22 pp`** |
| **Combined `STEM-922` Macro** | **`6`** | `94.15%` | **`94.35%`** | **`+0.20 pp`** |
| **Length Caps (`32K` budget)** | **`922`** | `13` caps | **`8` caps (`-38%`)** | **`-5` fewer caps** |

## 3. Hygiene & Speculative Decoding Retention

- **`0 / 1,375`** API errors, answer CJK rows, answer Cyrillic rows, `�` corruptions, or answer 16-gram loops (`>= 5x`).
- **Live 3-Token MTP Acceptance (`2.57M` generated tokens):** **`2.428 tok/step`** (`68.4% / 45.1% / 29.3%` pos `0/1/2`), retaining **`98.8%`** of Stock (`2.458 tok/step`).
- **Disjoint Validation Curvature Advantage (`16,384` tokens):** Net `ΔKL = +0.01219` above Stock kernel self-noise floor (`0.05957`), cutting benign drift **`2.0×–2.5×`** relative to matched Euclidean DWM (`+0.02408` `B18–B49`, `+0.03082` `B10–B49`) and reducing benign curvature energy by **`60.4%`** (`E_rat = 0.396`).
