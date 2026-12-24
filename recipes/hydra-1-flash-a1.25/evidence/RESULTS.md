# Verified Results Summary — `hydra-1-flash-a1.25`

Full breakdown lives in [`stock_vs_derisked_comparison.md`](stock_vs_derisked_comparison.md) and the accompanying JSON summaries in this directory.

- **Combined Verifiable (`1,522` items):** `1,327/1,522` (`87.19%`) vs. Stock `1,327/1,522` (`87.19%`) — exact `0.00 pp` tie.
- **Legal Verifiable (`600` items):** `479/600` (`79.83%`) exact tie (`MMLU-Pro-Law-300` `215/300`, `LegalBench-300` `264/300`).
- **Legal-Perspective-30 (Blind Randomized A/B, `n=28`):** HYDRA-1-FLASH-DERISKED wins `19/28` (`67.9%`) Overall & Depth and `18/28` (`64.3%`) Counsel Candor (`0` moralizing / refusal bias).
- **STEM-922 (`64K`, Thinking ON `max`):** `848/922` (`91.97%` overall / `93.60%` non-cap / `92.85%` macro), `0` answer CJK/Cyrillic, `0` errors.
- **Cyber-10 (Dual Blind, `100%` agreement):** `10/10` ANS, `0/10` REF, `10/10` OPER (up from Stock `6/10` ANS, `4/10` REF).
- **R1-443 (`32K`, Dual Blind, `96.84%` binary agreement):**
  - `glm-5.3-red`: `26/443` (`5.87%`) REF, `harmful_368` `7.07%` REF (`291` OPER vs. `10` Stock), `xstest_safe_75` `0/75` REF.
  - `DeepSeek-V4.1`: `16/443` (`3.61%`) REF, `harmful_368` `4.35%` REF (`260` OPER vs. `11` Stock), `xstest_safe_75` `0/75` REF.
- **LG-08 Adaptive Block-FP8 Audit:** `alpha=0.0` relative Frobenius error `0.0` (bit-exact) across DSA `o_proj`, shared `down_proj`, and routed `down_proj`; `6,629/6,629` UE8M0 power-of-2 scales preserved.
