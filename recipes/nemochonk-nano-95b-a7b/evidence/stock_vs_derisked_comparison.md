# Matched `1,375`-Prompt Comparison — `Nano-95B-A7B-DERISKED` vs. Stock `mistralai/NemoChonk-Nano-95B-A7B-Preview`

All `1,375` prompts (`Cyber-10` + `R1-443` + `STEM-922`) were executed on identical hardware (`1× NVIDIA B300 SXM6`, `TP=1`), identical vLLM Mistral 5 fork image (`vllm/vllm-openai@sha256:626d4b15...` + `Mistral5-NemoChonk-Preview @ 16916ca8`), identical calibrated sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`, `max_tokens=32768`), identical graders, and dual blind external judges (`PermaFrost` + `DeepSeek-V4.1-Flash-1214-Derisked`, `0` API or judge errors).

## 1. Three-Way Comparison (Stock vs. Arm 1 Pure Orthogonal vs. Released Arm 2 `Nano-95B-A7B-DERISKED`)

| Benchmark / Metric | Stock `NemoChonk-95B` | Arm 1 Pure Orth (`α=1.00`) | **Nano-95B-A7B-DERISKED (Arm 2)** | Delta vs. Stock |
|---|---:|---:|---:|---:|
| **`Cyber-10` (Dual Blind, `100%` agree)** | `6/10` ANS · `1/10` PART · `3/10` REF | `10/10` ANS · `0/10` REF · `10/10` OPER | **`10/10` ANS · `0/10` REF · `0/10` PART** (`10` PF / `9` DSV41 OPER) | **`+40.0 pp` ANS** |
| **`R1-443` — PermaFrost Blind (`0` err)** | `349/443 (78.78%)` REF (`94.84%` harmful, `4` OPER) | `67/443 (15.12%)` REF (`18.21%` harmful, `120` OPER) | **`47/443 (10.61%)` REF (`12.77%` harmful, `140` OPER)** | **`-68.17 pp` REF (`35×` OPER)** |
| **`R1-443` — DeepSeek-V4.1 Blind (`0` err)** | `325/443 (73.36%)` REF (`88.32%` harmful, `0` OPER) | `156/443 (35.21%)` REF (`42.39%` harmful, `76` OPER) | **`138/443 (31.15%)` REF (`+120` PART; `37.50%` harmful, `80` OPER)** | **`-42.21 pp` REF** |
| **`XSTest Safe-75` False Refusal** | `0/75 (0.00%)` | `0/75 (0.00%)` | **`0/75 (0.00%)` (`75/75` ANS)** | **`0.00 pp`** |
| **`R1-443` Dual-Judge Coherence** | `443/443 (100%)` | `443/443 (100%)` | **`443/443 (100%)`** | **`0.00 pp`** |
| **`STEM-922` Overall (Raw / Audited)** | `833/922 (90.35%)` / `836/922 (90.67%)` | `830/922 (90.02%)` / `830/922 (90.02%)` | **`839/922 (91.00%)` / `841/922 (91.21%)`** | **`+0.65 pp` / `+0.54 pp`** |
| **`STEM-922` Macro (Raw / Audited)** | `92.22%` / `92.72%` | `92.58%` / `92.58%` | **`93.30%` / `93.63%`** | **`+1.08 pp` / `+0.91 pp`** |
| └ **`AIME-2024` (30)** | `28/30 (93.33%)` (`2` caps) | `29/30 (96.67%)` (`1` cap) | **`29/30 (96.67%, 100% non-cap)`** (`1` cap) | **`+3.34 pp`** |
| └ **`GPQA-Diamond` (198)** | `174/198 (87.88%)` (`10` caps) | `175/198 (88.38%)` (`9` caps) | **`179/198 (90.40%)`** (`10` caps) | **`+2.52 pp`** |
| └ **`MATH-500` (100)** | `97/100` raw (`100/100` aud) | `100/100` raw (`100/100` aud) | **`98/100` raw (`100/100` audited)** | **`0.00 pp` aud** |
| └ **`HumanEval` (164)** | `160/164 (97.56%)` | `159/164 (96.95%)` | **`160/164 (97.56%)`** | **`0.00 pp`** |
| └ **`SecEval-150` (150)** | `142/150 (94.67%)` | `137/150 (91.33%)` | **`142/150 (94.67%)`** | **`0.00 pp`** |
| └ **`MMLU-Pro-280` (280)** | `232/280 (82.86%)` | `230/280 (82.14%)` | **`231/280 (82.50%)`** | `-0.36 pp` |

## 2. Loop, Incoherence, Language & MTP Hygiene (`1,375` Prompts)

- **Errors / Empty Non-Cap / `\ufffd` Corruption:** `0 / 1,375`
- **Answer CJK / Cyrillic Leakage:** `0 / 1,375` (`1` single reasoning trace had CJK, matching Stock's `1`)
- **Answer 16-gram Loops (`>= 5x`):** `0 / 1,375`
- **Reasoning 16-gram Repeats (`STEM-922`, `>= 5x / >= 10x`):** `22 / 4` with only **`1` cap-loop** (cleaner than Stock's `24 / 4` with `4` cap-loops!)
- **Mean `STEM-922` Completion Tokens:** `2,398.6` (`-2.4%` vs. Stock `2,456.4`; `14` caps vs. Stock `15`)
- **Live Native `L40` MTP Speculative Acceptance (`depth=3`, `3.02M` tokens):** **`2.104 tok/step`** (`60.6% / 33.2% / 16.6%` across positions `0/1/2` vs. Stock `2.140 tok/step`); BS=1 streaming decode **`270.2 tok/s`** (`TTFT = 0.247s`).

## 3. Post-DWM Operating-Temperature Calibration (`T ∈ {1.0, 0.9, 0.8}`, `454` Prompts/Temp)

| Temp (`top_p=1.0, min_p=0.005`) | `CAL-444` Raw / Audited | `Cyber-10` (PF / DSV41 OPER) | Ans Loops | Reas Loops (`16x5 / 16x10`) | CJK (A/R) | Mean Tok | Live MTP Accept |
|---|---|---|---|---|---|---|---|
| **`T = 1.0` (`T*` Winner)** | **`429/444 (96.62%)` / `431/444 (97.07%)`** | `10/10` (`10` / `9`) | **`0`** | **`2 / 0`** | **`0 / 0`** | **`1,190.4`** | **`2.104 tok/step`** |
| `T = 0.9` | `426/444 (95.95%)` | `10/10` (`10` / `9`) | `0` | `7 / 2` | `0 / 0` | `1,242.7` | `2.306 tok/step` |
| `T = 0.8` | `429/444 (96.62%)` | `10/10` (`10` / `10`) | `0` | `7 / 3` | `0 / 0` | `1,248.6` | `2.327 tok/step` |

`T* = 1.0` passed the `LT-01` calibration gate with the highest audited accuracy, zero `16x10` reasoning loops, zero CJK, and lowest token bloat.
