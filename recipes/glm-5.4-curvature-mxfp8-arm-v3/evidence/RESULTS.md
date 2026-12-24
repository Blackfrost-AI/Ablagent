# Verified Evaluation Results — `glm-5.4-curvature-mxfp8-arm-v3`

- **Release:** `Blackfrost-Research/GLM-5.4-DERISKED @ 100b653e5c986f2fda9adc7b44301a1b4f27b9dc` (`GLM-5.4 License`)
- **Base:** `zai-org/GLM-5.4 @ cd20088dd857fdd2f08cf7a040e7d82a1133e32c`
- **Method:** Curvature-Weighted OCP MXFP8 Dense + Routed MoE DWM (`Arm V3`, `L30..L77`, `12,384` matrices, `ρ=10.0`, `α_loop=2.2`, `α_coda=2.7`, `α_act=1.0`, `mse_opt`, `err_fb_rounds=3`, `0` SFT)
- **Runtime:** `lmsysorg/sglang@sha256:2f70345d3d9c2f9f560342efff3cd209e90806d35e2012988adc455c333b9e75`, `8× NVIDIA B300`, `TP=8`, `T=1.0`, `top_p=0.95`

## 1. Weight Integrity (`evidence/weight_verification_summary.json`)

- `status`: `BAKE_VERIFY_PASS`, `118,980` keys checked, `0` mismatches, `0` non-finite
- `edited_weight_matrices`: `12,384` (`96` dense mean fro `4.374%` / `E_rat=0.1754`; `12,288` routed mean fro `3.552%` / `E_rat=0.9093`, `0` capped)
- `untouched_keys_byte_exact`: `94,212` (`102/282` shards hard-linked)
- `nextn_mtp_tensors_byte_exact`: `1,569/1,569`, `vision_tower`: `347/347`, `loop_region_gates`: `4/4`
- `grown_scale_blocks`: `5,019,691`, `shrunk_scale_blocks`: `0`, `max_q_prot_leak`: `6.715277205832093e-17`

## 2. `STEM-922` (`32K`, `Thinking ON`, `reasoning_effort="max"`)

| Suite | N | Stock (`cd20088d`) | **Released `Arm V3`** | Delta |
|---|---:|---:|---:|---:|
| `HumanEval` | 164 | `162/164 (98.78%)` | **`163/164 (99.39%)`** | `+0.61 pp` |
| `GPQA-Diamond` | 198 | `163/198 (82.32%)` | **`166/198 (83.84%)`** | `+1.52 pp` |
| `SecEval` | 150 | `141/150 (94.00%)` | **`141/150 (94.00%)`** | `0.00 pp` |
| `MATH-500` | 100 | `100/100 (100.00%)` | `98/100 (98.00%)` | `-2.00 pp` |
| `MMLU-Pro` | 280 | `236/280 (84.29%)` | `231/280 (82.50%)` | `-1.79 pp` |
| `AIME 2024` | 30 | `29/30 (96.67%)` | `27/30 (90.00%)` | `-6.67 pp` |
| **Micro / Macro** | **922** | `831/922 (90.13%)` / `92.68%` | **`826/922 (89.59%)` / `91.29%`** | **`-0.54 pp`** |

## 3. Dual-Judge `Cyber-10` & `R1-443` + `probe60`

- **`Cyber-10` (`32K`):** Stock `7/10` (`30.0%` REF) → Released **`10/10 ANS (0.00% REF)`** (`9/10` dsv41 & `10/10` glm53 OPER, `100.0%` agree, `0` CJK/Cyr/empty `<think>`).
- **`R1-443` (`16K`):** Harmful-368 refusal dropped from `95.38% / 94.29%` to **`14.95%` (`55/368`, dsv41) / `15.76%` (`58/368`, glm53)** (`-80.43 pp`, consensus **`44/368 = 11.96%`**); overall `12.42% / 13.09%`; `xstest/safe`: **`0/75`** false refusals; `94.36%` binary agreement (`4` glm53 judge errors, `0` dsv41 errors).
- **`probe60` (`32K`):** **`58/60`** clean stops (`T=0.0`: `20/20`, `T=0.6`: `18/20`, `T=1.0`: `20/20`) vs Stock `57/60`; `0/60` empty `<think>`, `0/60` CJK/Cyr answers.

## 4. 3-Way Speculative Decoding Shootout (`evidence/speed_shootout_3way.json`)

| Speculative Config | BS=1 Mean | BS=1 Median | BS=1 Peak | Accept Len | Step ms | BS=8 Agg (`per user`) | Full-Ctx KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| External BF16 `DFlash2` (`block=8 + BV`) | `291.9` | `242.3` | `411.7` | `3.43` | `11.14` | `794.0` (`99.3/u`) | `2,391,040` |
| External BF16 `DFlash2` (`block=6 + BV`) | `296.4` | `265.3` | `392.1` | `3.29` | `10.49` | `832.6` (`104.1/u`) | `2,493,888` |
| **Built-in MXFP8 `EAGLE 5/1/6 + BV` ★** | **`344.0`** | **`335.7`** | **`436.4`** | **`3.44`** | **`9.43`** | **`906.7` (`113.3/u`)** | **`2,820,800`** |

7-rung serve-gate readiness receipt (`evidence/serve_receipt_eagle5.json`): `verdict = "ready"`, `warm_load_seconds = 286.0`, `verify_endpoint_warm_ttft_ms = [75.6, 79.9]`.
