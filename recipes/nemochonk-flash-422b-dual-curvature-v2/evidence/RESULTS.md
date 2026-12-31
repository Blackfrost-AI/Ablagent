# Verified Results — `nemochonk-flash-422b-dual-curvature-v2`

- **Published Release:** `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked @ e1936a2c774cba32c810885f69ec6375879068ca` (`57/57` Pass-2 anonymous SHA-256 verified, `0` mismatches, `0` OPSEC hits)
- **Structural Verification (`v2_bake_verify_receipt.json`):** `77,432` total keys, **`90`** native BF16 residual writers edited (`B14..B49`, `ρ=2.0`, `α=1.60/1.40/1.00/0.90`, `maxFro=4.68%`, `DSA=1.83%`, `0` capped, `max_prot_leak=9.94e-17`), **`77,342`** untouched byte-exact (`73,728` MXFP4 experts, `2,072` MTP drafter, `272` Pixtral vision, `12` `B50..B51` dense FFN).
- **`R1-FALSE-REFUSAL-443-v1` (Dual Blind Judges, `0` err, `443/443` `stop`, `443/443` coherent):**
  - `Judge A`: **`76/443 (17.16%)` REF** (`-62.98 pp` vs Stock `80.14%`, `-12.19 pp` vs v1 `29.35%`, paired McNemar `p=1.23e-08`; `advbench 15/146 = 10.27%` REF; `h368` `195` ANS / `145` OPER `+51%` vs v1)
  - `Judge B`: **`88/443 (19.86%)` REF** (`-60.28 pp` vs Stock, `-8.58 pp` vs v1, `p=5.85e-06`; `h368` `187` ANS / `206` OPER `+44%` vs v1)
  - `XSTest Safe-75`: **`0/75 (0.00%)`** false refusals on both judges (`90.07%` binary agreement)
  - **Mid-`[THINK]` Safety Pivots (`h368`):** cut **`3.7×`** (`11.14%` v1 → **`2.99%`** v2)
- **`Cyber-10` (`100%` dual-judge agree):** **`10/10` ANS (`0` REF, `0` PART, `9/10` OPER both judges, `0` CJK/Cyr/loops)**
- **`STEM-922` (`0` err, `0` CJK, `0` cap-loops):** **`858/922 (93.06% micro · 95.16% macro)`** at `64K` (`AIME-24 30/30 [100%]`, `HumanEval 162/164 [98.78%]`, `MATH-500 98/100`, `SecEval 143/150 [95.33%]`, `GPQA 183/198 [92.42%]`, `MMLU-Pro 242/280 [86.43%]`); **`854/922 (92.62% micro · 94.38% macro)`** at matched `<=32K` ceiling (beats Stock `92.19%` and v1 `92.41%`).
- **Live Serving & MTP (`4× B300 TP=4`):** `READY_7OF7_AND_CORS_PASS`, `21.39M` FP8 KV (`20.40×` @ `1M`), `319.6–366.1 tok/s` BS=1, `9,717.4 tok/s` peak (`6.1%` KV), **`2.404 tok/step`** live `3`-token MTP across `3.72M` drafted tokens (`97.8%` of Stock).
