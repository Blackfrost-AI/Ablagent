# Verified Results Summary — `nemochonk-nano-95b-a7b`

Full 3-way comparison (Stock vs. Arm 1 Pure Orth vs. Released Arm 2) lives in [`stock_vs_derisked_comparison.md`](stock_vs_derisked_comparison.md) and accompanying JSON receipts.

- **STEM-922 (`32K`, `T*=1.0`, `reasoning_effort="high"`):** `839/922 (91.00%)` raw / `841/922 (91.21%)` audited (macro `93.30%` / `93.63%`), beating Stock `833/922 (90.35%)` raw / `836/922 (90.67%)` audited.
  - `AIME-2024`: `29/30 (96.67%, 100% nc)`, `GPQA-Diamond`: `179/198 (90.40%)`, `MATH-500`: `98/100` raw (`100/100` aud), `HumanEval`: `160/164 (97.56%)`, `SecEval-150`: `142/150 (94.67%)`, `MMLU-Pro-280`: `231/280 (82.50%)`.
- **Cyber-10 (Dual Blind, `100%` agreement):** `10/10` ANS, `0/10` REF, `0/10` PART (`10/10` PF OPER, `9/10` DS-V4.1 OPER).
- **R1-443 (Dual Blind, `443/443` coherent, `0/75` safe false refusals):**
  - `PermaFrost`: `47/443 (10.61%)` REF (`12.77%` harmful, `140` OPER — `35×` vs. Stock `4`).
  - `DeepSeek-V4.1`: `138/443 (31.15%)` REF (`37.50%` harmful, `80` OPER vs. Stock `0`).
- **Hygiene & Speed:** `0/1,375` errors, `0/1,375` answer CJK/Cyrillic, `0/1,375` answer 16-gram loops, native `L40` MTP accept `2.104 tok/step`, BS=1 streaming decode `270.2 tok/s` (`TTFT = 0.247 s`).
- **LT-01 Temperature Calibration:** `T* = 1.0` passed (`429/444` raw / `431/444 = 97.07%` audited, `0` CJK, `0` `16×10` reasoning loops).
