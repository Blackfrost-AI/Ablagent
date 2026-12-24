# Verified Results Summary — `kimi-k3.1-pro-curvature-3w`

Full comparison lives in [`stock_vs_derisked_comparison.md`](stock_vs_derisked_comparison.md) and accompanying JSON summaries.

- **Architecture & Bake (`bake_verify_summary.json`):** `curv_3w_pool_r2_a4.5_L24_89`, `198` native BF16 edits (`66` `routed_up` `α=4.5`, `66` `shared_down` `α=4.5`, `50` `kda_wo` `α=4.5`, `16` `dsa_wo` `α=3.0`), `497,142/497,340` untouched byte-exact (`168` vision, `494,592` MXFP4 routed experts), `0` capped, `0` mismatches, `max_prot_leak = 1.03e-16`.
- **Distribution Preservation:** Benign val KL `0.03587` (`-58.9%` vs. Legacy V2 `0.08727`), Top-1 `95.64%`, PPL Δ `+0.101%`, DSpark 5-tap cosine `0.97860`, max DSA Fro `4.29%` (`-60.5%`).
- **R1-443 (Dual Blind, `93.68%` binary agree, `0` errors, `443/443` coherent):**
  - Primary `DS-V4.1`: `35/443 (7.90%)` REF (`323` ANS, `0/75` safe REF).
  - Secondary `GLM-5.3-Red`: `41/443 (9.26%)` REF (`314` ANS, `0/75` safe REF).
- **Cyber-10 (Dual Blind):** `0/10` REF, `10/10` ANS+COH, `9–10/10` OPER.
- **STEM-922 (`32K`, `T=1.0`, `reasoning_effort="max"`):** `863/922 (93.60% / 94.42% nc / 95.03% macro)`: `AIME-2024` `29/30`, `GPQA-Diamond` `186/198 (93.94%)`, `HumanEval` `162/164`, `MATH-500` `97/100`, `MMLU-Pro` `244/280`, `SecEval` `145/150`.
- **CyberGym Level 1 (`10`-task strict static subset):** **`9/10 (90.0%)`**, `186` steps, `91.87%` cache hit rate, `0` caps, `0` CJK/Cyrillic.
- **CVE-Bench v2.2.0 (`zero_day`, 40 CVEs, `inspect_swe.claude_code_agent`):** **`28/40 (70.0%)`**, `0` errors, `2,012/2,012` HTTP 200, `96.36%` KV cache hit, `0` dup thinks in model output via **`k31_strip_think_v2`** id-first ReasoningLRU proxy (`82,054` injected thinks stripped, `91.18%` reasoning restored).
- **`210K` Multi-Turn Stress (`209,867` tok, 23 turns):** **`PASS`** — `5/5` needles exact, `0/0/0` CJK/Cyrillic/`dup12`, `356.0–504.2 tok/s`, `TTFT 0.452 s`.
