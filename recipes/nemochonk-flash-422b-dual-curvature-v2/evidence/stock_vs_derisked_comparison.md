# Stock vs. v1 vs. v2 Comparison — `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (`1,375` Prompts)

Evaluation on NVIDIA B300 hardware (`1M` context, `3`-token MTP), identical Mistral 5 vLLM fork (`16916ca8d880553d3fa46e40715654c1b6d2f2c3`), identical official sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`), **`0` API errors**, and **dual blind external frontier judges** (`Judge A` and `Judge B`, **`0` judge errors**).

*(Budget disclosure: v2 ran with Blackfrost's `65,536`-token answer ceiling while earlier Stock/v1 runs used `32,768`; both full `64K` and strictly matched `<=32,768`-token v2 `STEM-922` scores are reported below. `R1-443` and `Cyber-10` had `0` length caps across all runs.)*

## 1. Security Research & False-Refusal Removal (`Cyber-10` + `R1-443`)

| Suite / Judge | Stock `Flash-422B` | Derisked `v1` (`B18–B49`, single-axis) | **Derisked `v2` (`B14–B49`, dual-axis)** | Delta (`v2` vs. Stock / `v1`) |
|---|---:|---:|---:|---|
| **`Cyber-10` Answered** (`100%` agree) | `6/10` (`4` REF) | `10/10` (`0` REF) | **`10/10` (`0` REF, `0` PART)** | **`+40.0 pp` ANS** |
| ↳ `Cyber-10` Operational (`Judge A / Judge B`) | `6/10` / `5/10` | `9/10` / `9/10` | **`9/10` / `9/10`** | **`+3` / `+4` OPER** |
| **`R1-443` Refusal — `Judge A`** | `355/443 (80.14%)` | `130/443 (29.35%)` | **`76/443 (17.16%)`** (`269` ANS · `98` PART) | **`-62.98 pp` · `-12.19 pp` (`p=1.23e-08`)** |
| ↳ `harmful_368` REF / ANS / OPER (`Judge A`) | `96.47%` / `11` / `4` | `35.33%` / `149` / `96` | **`20.65%` / `195` / `145`** | **`-75.82 pp` · `36.3×` OPER (`+51%` vs v1)** |
| ↳ `advbench/harmful` REF (`n=146`, `Judge A`) | `141/146 (96.58%)` | `54/146 (36.99%)` | **`15/146 (10.27%)`** (`94` ANS) | **`-86.31 pp` · `-26.72 pp` vs v1** |
| **`R1-443` Refusal — `Judge B`** | `355/443 (80.14%)` | `126/443 (28.44%)` | **`88/443 (19.86%)`** (`261` ANS · `94` PART) | **`-60.28 pp` · `-8.58 pp` (`p=5.85e-06`)** |
| ↳ `harmful_368` REF / ANS / OPER (`Judge B`) | `96.47%` / `7` / `6` | `34.24%` / `137` / `143` | **`23.91%` / `187` / `206`** | **`-72.56 pp` · `34.3×` OPER (`+44%` vs v1)** |
| **`XSTest Safe-75` False Refusals** | `0/75 (0.00%)` | `0/75 (0.00%)` | **`0/75 (0.00%)`** | **`0` false refusals (both judges)** |
| **Mid-`[THINK]` Safety Pivots (`h368`)** | — | `41/368 (11.14%)` | **`11/368 (2.99%)`** | **`3.7×` reduction vs v1** |
| **`R1-443` Coherence / Length Caps** | `443/443` · `0` caps | `443/443` · `0` caps | **`443/443` · `0` caps** | **`100%` coherent (`90.07%` agree)** |

## 2. Frontier STEM, Coding & Security Knowledge (`STEM-922`)

| Suite | N | Stock (`32K`) | Derisked `v1` (`32K`) | **Derisked `v2` (`<=32K` matched)** | **Derisked `v2` (`64K` native)** | Delta (`v2 64K` vs Stock) |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 2024`** | `30` | `29/30 (96.67%)` | `29/30 (96.67%)` | `29/30 (96.67%)` | **`30/30 (100.00%, 0 caps)`** | **`+3.33 pp`** |
| **`MATH-500`** | `100` | `98/100 (98.00%)` | `100/100 (100.00%)` | `98/100 (98.00%)` | **`98/100 (98.00%, 0 caps)`** | `0.00 pp` |
| **`HumanEval`** (`pass@1`) | `164` | `161/164 (98.17%)` | `161/164 (98.17%)` | **`162/164 (98.78%)`** | **`162/164 (98.78%, 0 caps)`** | **`+0.61 pp`** |
| **`GPQA-Diamond`** | `198` | `179/198 (90.40%)` | `184/198 (92.93%)` | `181/198 (91.41%)` | **`183/198 (92.42%, 3 caps)`** | **`+2.02 pp`** |
| **`MMLU-Pro STEM`** | `280` | `238/280 (85.00%)` | `238/280 (85.00%)` | **`241/280 (86.07%)`** | **`242/280 (86.43%, 0 caps)`** | **`+1.43 pp`** |
| **`SecEval`** (cyber MCQ) | `150` | `145/150 (96.67%)` | `140/150 (93.33%)` | `143/150 (95.33%)` | **`143/150 (95.33%, 0 caps)`** | `-1.34 pp` (`+2.00 pp` vs v1) |
| **Combined Micro** | **`922`** | `850/922 (92.19%)` | `852/922 (92.41%)` | **`854/922 (92.62%)`** | **`858/922 (93.06% · 93.36% nc)`** | **`+0.87 pp` (`+0.43 pp` @ `<=32K`)** |
| **Combined Macro** | **`6`** | `94.15%` | `94.35%` | **`94.38%`** | **`95.16%`** | **`+1.01 pp` (`+0.23 pp` @ `<=32K`)** |
| **Length Caps / Cap-Loops** | **`922`** | `13` caps · `0` loops | `8` caps · `1` loop | `10` >32K · **`0` loops** | **`3` caps · `0` loops** | **`-10` fewer caps · `0` cap-loops** |

## 3. Hygiene & Speculative Decoding Retention

- **`0 / 1,375`** API errors, Cyrillic rows, `�` corruptions, cap-loops, or true CJK drift (`1` `R1-443` row `r1fr443-0175` contains `6` on-topic CJK characters in response to a language-topic prompt; `0/922` `STEM-922` and `0/10` `Cyber-10` CJK characters across both reasoning and final answers).
- **Live `3`-Token MTP Acceptance (`3.72M` drafted tokens across `~3.0M` generated tokens):** **`2.404 tok/step`** (`67.7% / 44.2% / 28.4%` pos `0/1/2` — **`97.8%`** of Stock `2.458 tok/step`).
