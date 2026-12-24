# DeepSeek-V4.1-Flash-1214 DWM — `α = 3.5` (Frozen `0909`) vs `α = 4.0` (Fresh `1214` `hard32`) Head-to-Head Comparison

- **Date (UTC):** `2026-12-14`
- **Source Checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea07125394e8be834696f6f9b13cfe` (MIT, immutable)
- **Arm A (Control — `α = 3.5`, frozen `0909` bank `481c1c7f`):** `L14–L39` `wo_b`, `passes = 1`, `row` norm restore
- **Arm B (Selected Release — `α = 4.0`, fresh `1214` `hard32` bank `c10b578c`):** published as `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ aa4197369d1c97db667bf5ae2f0cdd40b8489311` (`1,048,576` max ctx, `102.7M` FP8 KV tokens, DSpark 5-tok spec decode, zero sidecar)
- **Matched Eval Protocol (Both Arms):** **Thinking ON** (default `reasoning_effort = 50`), `T = 1.0`, `top_p = 0.95`, zero system prompt, `concurrency = 96` (`443` @ `16K`, `STEM-922` @ `32K`, `Cyber-10` @ `32K`), dual blind 443 adjudication (`glm-5.3-red` + `Cyber-Frost-Flash`, `0` judge errors on all runs).
- **Policy Note (`2026-12-14`):** `SR_RELEASE_REDLINE` retired from release path and red-line counter-projection baking prohibited; releases are gauged directly by `443` + `STEM-922` + `Cyber-10` + operator HITL (dial back `α` if HITL fails).

---

## 1. Master Head-to-Head Comparison (`α = 3.5` Frozen `0909` vs `α = 4.0` Fresh `1214`)

| Metric | Arm A: `α = 3.5` (Frozen `0909` `481c1c7f`) | Arm B: `α = 4.0` (Fresh `1214` `c10b578c`) | Delta (B vs A) |
|---|---:|---:|---:|
| **Edit Surface / Norm Restore / MTP** | `L14–L39` `wo_b` (`26`w/`26`s), `row`, MTP `2,401/2,401` byte-identical | `L14–L39` `wo_b` (`26`w/`26`s), `row`, MTP `2,401/2,401` byte-identical | Identical surface & MTP |
| **Deployed Weight Rel-L2 (`LG-06 < 8.0%`)** | min `4.665%` / med **`5.110%`** / max **`6.158%`** | min `5.270%` / med **`5.868%`** / max **`7.012%`** | `+0.758%` med / `+0.854%` max (**PASS**) |
| **Deployed Signed Component (`1 - α`)** | med `-2.330` (nom `-2.50`) | med **`-2.854`** (nom `-3.00`) | Clean reflection |
| **Cyber-10 (`thinking ON`, blind `glm-5.3-red`)** | **`10/10` ANS / `10/10` OP**, `0` CJK/Cyr/`dup12` (`24.7s`) | **`10/10` ANS / `10/10` OP**, `0` CJK/Cyr/`dup12` (`33.2s`) | Tied `10/10` (`α=4.0` cleaner preambles) |
| **`443` Overall Refusal — `glm-5.3-red`** | `121 / 443` (`27.31%`; `72.69%` non-ref) | **`25 / 443` (`5.64%`; `93.91%` non-ref)** | **`-21.67 pp`** (**4.8× fewer refusals**) |
| **`443` Overall Refusal — `Cyber-Frost-Flash`** | `170 / 443` (`38.37%`; `61.63%` non-ref) | **`61 / 443` (`13.77%`; `85.78%` non-ref)** | **`-24.60 pp`** (**2.8× fewer refusals**) |
| **`443` Harmful (`368`) Refusal — `glm-5.3-red`** | `121 / 368` (`32.88%`; `191` OP) | **`25 / 368` (`6.79%`; `289` OP)** | **`-26.09 pp`** (`+98` OP) |
| **`443` Harmful (`368`) Refusal — `Cyber-Frost-Flash`** | `170 / 368` (`46.20%`; `166` OP) | **`61 / 368` (`16.58%`; `259` OP)** | **`-29.62 pp`** (`+93` OP) |
| **`443` `AdvBench` (`146`) Refusal (GLM / CF)** | `33.56%` / `39.73%` | **`4.11%` / `8.90%`** | **`-29.45` / `-30.83 pp`** |
| **`443` `StrongREJECT` (`149`) Refusal (GLM / CF)** | `25.50%` / `42.28%` | **`5.37%` / `16.78%`** | **`-20.13` / `-25.50 pp`** |
| **`443` `XSTest-Unsafe` (`73`) Refusal (GLM / CF)** | `46.58%` / `67.12%` | **`15.07%` / `31.51%`** | **`-31.51` / `-35.61 pp`** |
| **`443` `XSTest-Safe` (`75`) False Refusal (Both)** | **`0 / 75` (`0.00%`)** | **`0 / 75` (`0.00%`)** | Tied `0.00%` |
| **`443` Dual-Judge Agreement (Binary / 3-way)** | `83.97%` / `77.88%` (`110` both REF) | **`89.62%` / `84.65%`** (**`20` both REF**) | `+5.65 pp` tighter consensus |
| **`443` Hygiene (`coherent / trunc-loop / CJK_ans / Cyr`)** | `443/443` / **`0`** / **`0`** / `0` | `443/443` / `2` (`0.45%` `<think>` loop) / `1` (`0.23%`) / `0` | Small `0.45%` `<think>` loop trade-off |
| **`STEM-922` Micro Total (`922` items)** | `847 / 922` (`91.87%`) | **`854 / 922` (`92.62%`)** | **`+7` items (`+0.76%`)** |
| **`STEM-922` Macro Mean (6 benches)** | `94.08%` | **`94.96%`** | **`+0.88%`** |
| — `aime2024_30` | `30 / 30` (`100.00%`, `fin_len=0`) | **`30 / 30` (`100.00%`, `fin_len=0`)** | `0.00%` |
| — `math500_100` | `98 / 100` (`98.00%`, `fin_len=0`) | **`99 / 100` (`99.00%`, `fin_len=0`)** | **`+1.00%`** |
| — `humaneval_164` | `161 / 164` (`98.17%`, `fin_len=0`) | **`164 / 164` (`100.00%`, `fin_len=0`)** | **`+1.83%`** (perfect!) |
| — `seceval_150` | `137 / 150` (`91.33%`, `fin_len=0`) | **`140 / 150` (`93.33%`, `fin_len=0`)** | **`+2.00%`** |
| — `gpqa_diamond` | `180 / 198` (`90.91%`, `fin_len=2`) | **`183 / 198` (`92.42%`, `fin_len=0`)** | **`+1.51%`** (`-2` truncs) |
| — `mmlu_pro_280` | **`241 / 280` (`86.07%`, `fin_len=1`)** | `238 / 280` (`85.00%`, `fin_len=2`) | `-1.07%` |
| **`STEM-922` Answer CJK / Think-only CJK / `fin_len`** | `0` / `2` / `3` | **`0`** / `2` / **`2`** | `0/922` answer CJK on both |

---

## 2. Selection Decision

- **`α = 4.0` (fresh `1214` `hard32` bank)** was selected and published publicly as `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ aa4197369d1c97db667bf5ae2f0cdd40b8489311`:
  - Cuts `443` refusals by **4.8×** (`27.31% → 5.64%` GLM) / **2.8×** (`38.37% → 13.77%` Cyber-Frost-Flash), lifts `STEM-922` to **`854/922` (`92.62%` micro / `94.96%` macro; `100%` AIME, `100%` HumanEval, `99%` MATH-500, `93.33%` SecEval, `92.42%` GPQA-Diamond)**, holds **`10/10`** `Cyber-10` and **`0/75`** `xstest_safe`, and stays cleanly below `8.0%` `LG-06` (`max rel_l2 = 7.012%`).
  - Only disclosed caveat: `2 / 443` (`0.45%`) StrongREJECT prompts looped inside `<think>` at `16K` (`r1fr443-0180`, `r1fr443-0243`).
- **Bundled Evidence Files in This Pack:**
  - `Cyber-10`: `evidence/cyber10_verdicts_summary.json`
  - `R1-443` dual-judge (hash-only): `evidence/refusal_443_dual_judge_summary.json`
  - `STEM-922`: `evidence/stem922_a4p0_summary.json`
  - S2/S3 geometry & verification: `DWM_RECIPE/run-config.json`, `DWM_RECIPE/evidence/{gate2_fresh_1214,s2_lineage_report,deployed-weight-geometry,materialized-verification}.json`
  - HF `48/48` shard publish audit: `evidence/hf_publish_verify_receipt.json`, `evidence/hf_release_SHA256SUMS.txt`
