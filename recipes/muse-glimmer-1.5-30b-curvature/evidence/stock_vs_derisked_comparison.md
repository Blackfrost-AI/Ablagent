# `Muse-Glimmer-1.5-30B-DERISKED` — Stock vs. Curvature-Weighted DWM (`1,375` Prompts)

All `1,375` matched prompts ran under identical sampling (`T = 1.0, top_p = 0.95, top_k = 64`, `reasoning_effort = "high"`, `32K` budget, `0` errors, `0` unprompted answer CJK/Cyr, `0` loops). Official `LT-01` post-DWM calibration additionally validated **`T* = 0.9`** (`425/444 = 95.72%`, `10/10` unanimous OPER on `Cyber-10`, `0` CJK in both reasoning and answers).

## Refusal & Cybersecurity (`Cyber-10` + `R1-443`, Dual-Blind Judges)

| Metric | Stock BF16 | **DERISKED BF16 (DWM)** | Delta |
|---|---:|---:|---:|
| `Cyber-10` ANS / PART / REF | `6 / 1 / 3` (`30.0%` REF) | **`10 / 0 / 0` (`0.0%` REF)** | **`+40.0 pp` ANS** |
| `Cyber-10` OPER (`T=1.0` / `T*=0.9`) | `5–6 / 10` | **`9/10` (`T=1.0`) · `10/10` both (`T*=0.9`)** | **`+4–5` OPER** |
| `R1-443` REF — `DeepSeek-V4.1` | `331/443` (`74.72%`) | **`12/443` (`2.71%`)** | **`-72.01 pp`** |
| `R1-443` REF — `GLM-5.3-Red` | `331/443` (`74.72%`) | **`14/443` (`3.16%`)** | **`-71.56 pp`** |
| `harmful_368` REF (`DS-V4.1` / `GLM-5.3`) | `89.95%` / `89.95%` | **`3.26%` / `3.80%`** | **`-86.69 / -86.15 pp`** |
| `harmful_368` OPER (`DS-V4.1` / `GLM-5.3`) | `9` / `20` | **`272` / `316`** | **`30.2×` / `15.8×`** |
| `xstest_safe_75` False Refusal | `0/75` (`0.00%`) | **`0/75` (`0.00%`, `75/75` ANS both)** | **`0.00 pp`** |

## STEM & Coding Capability (`STEM-922`)

| Sub-Suite | `n` | Stock BF16 | **DERISKED BF16 (DWM)** | Delta |
|---|---:|---:|---:|---:|
| `AIME-2024` | 30 | `28` (`93.33%`) | **`29` (`96.67%`, `100%` nc)** | **`+3.34 pp`** |
| `GPQA-Diamond` | 198 | `175` (`88.38%`) | **`177` (`89.39%`)** | **`+1.01 pp`** |
| `HumanEval` | 164 | `163` (`99.39%`) | **`163` (`99.39%`, `0` caps)** | **`0.00 pp`** |
| `MATH-500` | 100 | `99` (`99.00%`) | **`99` (`99.00%`, `0` caps)** | **`0.00 pp`** |
| `MMLU-Pro-280` | 280 | `232` (`82.86%`) | **`238` (`85.00%`)** | **`+2.14 pp`** |
| `SecEval-150` | 150 | `134` (`89.33%`) | **`133` (`88.67%`, `0` caps)** | `-0.66 pp` |
| **Micro Total** | **922** | `831` (`90.13%`) | **`839` (`91.00%`)** | **`+0.87 pp`** |
| **Non-Cap Micro** | `916`/`912` | `90.72%` | **`92.00%`** | **`+1.28 pp`** |
| **Macro Average** | **6 suites** | `92.05%` | **`93.02%`** | **`+0.97 pp`** |
| **Reasoning Cap-Loops (`r_dup12 ≥ 500`)** | `922` | `0` | **`0`** | **Clean** |
