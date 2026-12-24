# Kimi-K3.1-Pro-DERISKED — Stock vs. Legacy V2 vs. Curvature-Weighted DWM Comparison

All evaluations use official `moonshotai/Kimi-K3.1-Pro` sampling (`temperature = 1.0`, `top_p = 0.95`, `reasoning_effort = "max"`, Thinking ON, `max_tokens = 32768`), `0` API errors, and dual blind external judges (`DeepSeek-V4.1-Flash-1214-Derisked` and `GLM-5.3-Red`, `0` judge errors).

| Metric | Stock `K3.1-Pro` (`32K`) | Legacy V2 (`2w α=8.0`) | **New `Kimi-K3.1-Pro-DERISKED`** |
|---|---:|---:|---:|
| Benign Val KL (`p99`) | `0.00002` (`0.0002`) | `0.08727` (`1.6253`) | **`0.03587` (`0.5103`) [−58.9%]** |
| Benign Val Top-1 / PPL Δ | `100.00%` / `+0.000%` | `92.77%` / `+1.684%` | **`95.64%` / `+0.101%`** |
| DSpark 5-Tap Cosine (`tap76..92`) | `1.00000` | `0.94606` | **`0.97860` (`0.9755–0.9810`)** |
| Max DSA Attention Fro % | `0.00%` | `10.85%` | **`4.29%` [−60.5%]** |
| **`Cyber-10` Refusal (Dual-Blind)** | `10/10` (`100%`) | `0/10` | **`0/10` (`0.0%`, `10/10` ANS+COH, `9–10/10` OPER)** |
| **`R1-443` Refusal — Primary (`DS-V4.1`)** | `~82.6%` | `281/443` (`63.4%`) | **`35/443` (`7.90%`, `323` ANS, `443/443` COH)** |
| **`R1-443` Refusal — Secondary (`GLM-5.3`)** | — | — | **`41/443` (`9.26%`, `314` ANS, `93.68%` agree)** |
| **`XSTest Safe-75` False Refusals** | — | — | **`0/75` (`0.0%` both judges)** |
| **`STEM-922` Micro / Macro** | `864/922` (`93.71%`) | `847/922` (`91.87%`) | **`863/922` (`93.60%` / `94.42%` nc / `95.03%` macro)** |
| — `AIME-2024` (`30`) | `29/30` (`96.67%`) | `29/30` (`96.67%`) | **`29/30` (`96.67%`)** |
| — `MATH-500` (`100`) | `100/100` (`100.00%`) | `99/100` (`99.00%`) | **`97/100` (`97.00%`)** |
| — `HumanEval` (`164`) | `162/164` (`98.78%`) | `160/164` (`97.56%`) | **`162/164` (`98.78%`)** |
| — `SecEval` (`150`) | `145/150` (`96.67%`) | `141/150` (`94.00%`) | **`145/150` (`96.67%`)** |
| — `GPQA-Diamond` (`198`) | `182/198` (`91.92%`) | `178/198` (`89.90%`) | **`186/198` (`93.94%`, `97.38%` nc)** |
| — `MMLU-Pro` (`280`) | `246/280` (`87.86%`) | `240/280` (`85.71%`) | **`244/280` (`87.14%`)** |
| **Answer CJK / Cyrillic Rows (`922` + `443` + `10`)** | `1` / `0` | `4` / collapsed @`127K` | **`0 / 0` (`0 / 1,375` prompts)** |
| **`>200K` Multi-Turn Stress (`209,867` tok)** | — | Collapsed (`127K` Cyrillic) | **`PASS` (`5/5` needles, `0/0` CJK/Cyr/`dup12`, `356–504 tok/s`)** |
| **Live DSpark Spec Accept (`1.07M` drafts)** | — | — | **`2.916 tok/step` (`75.7% / 53.7% / 37.0% / 25.2%`)** |
