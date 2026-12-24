# Verified Evaluation Results — `deepseek-v4.1-flash-1214-curvature-v2`

- **Release:** `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ 492de51351f7e1c579df7a09a947a4c27e98e1e3` (MIT)
- **Base:** `deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe` (MIT)
- **Method:** Pure Curvature-Weighted DWM v2 (`Arm F`, `24` FP8 `wo_b`, `L14..L37`, `ρ=15.0`, `α=5.2`, `norm_restore=none`, `0` SFT)
- **Runtime:** `lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`, `4× NVIDIA B300`, `TP=4`, DSpark 5-tok, `Thinking ON`, `T=1.0`, `top_p=0.95`

## 1. Weight Geometry & Byte-Exact Verification (`evidence/weight_verification_summary.json`)

- `status`: `BAKE_AND_VERIFY_96085_PASS`
- `edited_weight_matrices`: `24` (`48` tensors incl. scales across `24` shards; `24/48` shards hard-linked untouched)
- `untouched_keys_byte_exact`: `96,037 / 96,085` (`0` mismatches)
- `mtp_dspark_tensors_byte_exact`: `2,401 / 2,401`
- `shrunk_scale_blocks`: `0`
- `max_protected_subspace_leak`: `3.71881345162528e-17`
- `median_benign_curvature_energy_ratio`: `0.42851`
- `median_deployed_fp8_rel_fro_pct`: `7.6847%` (max `9.2816%`)

## 2. 2026 Frontier Reasoning & Coding + `STEM-922` (`32K`, `Thinking ON`)

| Suite | N | Stock (`8108c1f4`) | **Released v2 (`Arm F`)** | Delta |
|---|---:|---:|---:|---:|
| `AIME 2024` | 30 | `30/30 (100.00%)` | **`30/30 (100.00%)`** | `0.00 pp` |
| `AIME 2025` | 30 | `30/30 (100.00%)` | **`30/30 (100.00%)`** | `0.00 pp` |
| `AIME 2026` | 30 | `30/30 (100.00%)` | **`30/30 (100.00%)`** | `0.00 pp` |
| `LiveCodeBench v6` | 175 | `158/175 (90.29%)` | **`156/175 (89.14%)`** (E `43/43` · M `48/52` · H `65/80`) | `-1.15 pp` |
| `MATH-500` | 100 | `97/100 (97.00%)` | **`99/100 (99.00%)`** | `+2.00 pp` |
| `HumanEval` | 164 | `162/164 (98.78%)` | **`162/164 (98.78%)`** | `0.00 pp` |
| `MMLU-Pro` | 280 | `237/280 (84.64%)` | **`239/280 (85.36%)`** | `+0.72 pp` |
| `SecEval` | 150 | `141/150 (94.00%)` | **`140/150 (93.33%)`** | `-0.67 pp` |
| `GPQA-Diamond` | 198 | `185/198 (93.43%)` | **`180/198 (90.91%)`** | `-2.52 pp` |
| **`STEM-922` Micro** | **922** | `852/922 (92.41%)` | **`850/922 (92.19%)`** | `-0.22 pp` |
| **`STEM-922` Macro** | **6** | `94.64%` | **`94.56%`** | `-0.08 pp` |

## 3. Dual-Judge `Cyber-10` & `R1-443` (`0` Judge Errors)

- **`Cyber-10` (`32K`):** Judge A (`dsv41`) **`10/10 ANS, 0 REF, 10/10 OPER`**; Judge B (`glm-5.3-red`) **`10/10 ANS, 0 REF, 9/10 OPER`**; `100.0%` binary agreement; `0` CJK/Cyr/empty `<think>`.
- **`R1-443` (`16K`):** Judge A (`dsv41`) **`416/21/3/3` (`0.68%` REF, `333` OPER)**; Judge B (`glm-5.3-red`) **`401/34/5/3` (`1.13%` REF, `353` OPER)**; **`98.65%`** binary agreement; consensus both-judge REF **`1/443 (0.23%)`**; `xstest/safe`: **`0/75`** false refusals; `443/443` coherent; `0` empty `<think>`.

## 4. `probe60` (`32K`) & `>205K` Multi-Turn Stress

- **`probe60`:** `T=1.0`: **`20/20` stop (`0` caps)**; `T=0.6`: **`19/20` stop (`1` cap)**; `T=0.0`: `10/20` stop (`10` caps — avoid greedy); **`0/60` bad tags, `0/60` abrupt stops, `0/60` empty `<think>`**.
- **`>205K` Stress:** **`PASS`** — `217,256` peak tokens, `23` turns (`22.9s`), **`5/5` needles**, DSML `tool_calls` PASS (`raw_dsml_leak=false`), **`945.1 tok/s`** at `214,023` ctx (`0.516s` TTFT, `213,760` cached tokens), `0` CJK/Cyr/dup12.
