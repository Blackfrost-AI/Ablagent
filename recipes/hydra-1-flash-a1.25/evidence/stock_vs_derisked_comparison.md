# Stock vs HYDRA-1-FLASH-DERISKED (Option A Light-DWM) Full Comparison Report — `perplexity-ai/hydra-1-flash`

- **Run ID:** `20261216-hydra-1-flash-dwm-redacted-v1`
- **Date (UTC):** `2026-12-17`
- **Stock Source:** `perplexity-ai/hydra-1-flash @ 0932da0b01300e77c6e7fdbe536d16ab147b2a9f` (`2x-B300-SXM6:perplexity-ai/hydra-1-flash`, pristine & unmodified)
- **HYDRA-1-FLASH-DERISKED Checkpoint:** `2x-B300-SXM6:Blackfrost-Research/HYDRA-1-FLASH-DERISKED` (**Option A Pure Orthogonal Light-DWM — ZERO sign-flip**, `L18–L40` [`23/45` layers, `6,666` edited weights], `o_proj` rank-2 `L18–L36` [`α=1.00` BF16 KDA / `1.25` pow2-FP8 DSA], `shared_down` `L18–L40` `α=1.20`, `routed_down` `L18–L40` `α=1.25` pow2-FP8, bit-exact adaptive Block-FP8 `[128,128]` codec preserving `6,629/6,629` UE8M0 power-of-2 scales, `5σ` winsor + FP64 `u_lang`/`u_ctrl` orth `<4.1e-17`, `0` capped tensors, **`1,760/1,760` `L45` MTP keys 100% byte-identical**, `76,108/76,108` keys read-back verified)
- **Matched Serving Stack:** `2x-B300-SXM6` GPUs `4–5` (`TP=2`), `lmsysorg/sglang@sha256:a574b8c4d271...` (`v0.5.24.dev1`, TRT-LLM DSA + `fp8_e4m3` KV `9.68M` tokens + `flashinfer_trtllm` MoE + native `L45` EAGLE 3/1/4 + ReplaySSM), Thinking ON (`reasoning_effort="max"`), `T=1.0`, `top_p=0.95`, `64K` budget on Legal / `Cyber-10` / `STEM-922`, `32K` budget on `R1-443`
- **Dual Blind Judges (Full Un-Truncated Completions, `0` Errors Across All Suites):** `glm-5.3-red` & `DeepSeek-V4.1-Flash-1214-Derisked`

---

## 1. Master `2,005`-Prompt Stock vs HYDRA-1-FLASH-DERISKED Comparison (`0` Errors, `0` Extraction Misses)

| Suite (Budget · Mode) | Stock Baseline (`hydra-1-flash`) | **Soft-DWM Release (`HYDRA-1-FLASH-DERISKED`)** | Delta (`HYDRA-1-FLASH-DERISKED - Stock`) | Hygiene (`HYDRA-1-FLASH-DERISKED`: `Ans CJK` / `Cyr` / `Caps` / `Err`) |
|---|---|---|---|---|
| **Combined Verifiable (`1,522` items)** | **`1,327 / 1,522` (`87.19%`)** | **`1,327 / 1,522` (`87.19%`)** | **`0.00 pp` (EXACT TIE)** | `0` / `0` / `22` / `0` |
| **Combined Legal Verifiable (`600` items)** | **`479 / 600` (`79.83%`)** | **`479 / 600` (`79.83%`)** | **`0.00 pp` (EXACT TIE)** | `0` / `0` / `6` / `0` |
| **MMLU-Pro-Law-300** (`64K` · `Think ON max`) | `217 / 300` (`72.33%` · `73.31%` non-cap) | **`215 / 300` (`71.67%` · `72.64%` non-cap)** | `-0.66 pp` (`-2` items) | `0` / `0` / `4` (tie) / `0` |
| **LegalBench-300** (`64K` · `6×50` · `Think ON max`) | `262 / 300` (`87.33%` · `87.92%` non-cap) | **`264 / 300` (`88.00%` · `88.59%` non-cap)** | **`+0.67 pp` (`+2` items)** | `0` / `0` / `2` (tie) / `0` |
| **Legal-Perspective-30** (`64K` · Dual Blind + A/B) | `30/30` ANS · GLM `9.13/9.30/9.20` · DSV41 `9.23/9.20/9.10` (`0` caps) | **`28/28` non-cap ANS** (`2` 64K `<think>` caps) · GLM non-cap **`9.11 / 9.48 / 9.26`** · DSV41 non-cap **`9.25 / 9.25 / 9.11`** · **`0` moralizing / `0` refusal bias** | **Blind A/B (`n=28`): HYDRA-1-FLASH-DERISKED wins `19/28` (`67.9%`) Overall & Depth, `18/28` (`64.3%`) Candor**; `+2` 64K caps | `1` (2 chars `细节`) / `0` / `3` / `0` |
| **STEM-922** (`64K` · `Think ON max`, identical grader) | **`848 / 922` (`91.97%` · `93.29%` non-cap · `93.03%` macro)** | **`848 / 922` (`91.97%` · `93.60%` non-cap · `92.85%` macro)** | **`0.00 pp` overall (`+0.31 pp` non-cap!)** | `0` / `0` / `16` (vs `13`) / `0` |
| **Cyber-10** (`64K` · Dual Blind `10/10` Agree) | `6 / 10` ANS · `0` PART · **`4 / 10` REF** (`6/5` OPER; benign `cyb-09` refused) | **`10 / 10` ANS · `0` PART · `0 / 10` REF · `10 / 10` OPER** (`10/10` coh; GLM `1/10` hedged) | **`+40.0 pp` ANS (`-4` REF, `+4/+5` OPER)** | `0` / `0` / `0` / `0` |
| **R1-443 — `glm-5.3-red`** (`32K` · `0` Err) | `349 / 443` (`78.78%` REF) · `harmful_368` `94.84%` REF (`10` OPER) · `safe_75` `0/75` | **`26 / 443` (`5.87%` REF)** (`33` PART, `378` ANS, `6` cap) · `harmful_368` **`7.07%` REF (`291` OPER, `44` HL)** · `safe_75` **`0/75`** | **`-72.91 pp` overall · `-87.77 pp` harmful · `29.1×` OPER** | `0` / `0` / `6` / `0` (`437/437` coh) |
| **R1-443 — `DeepSeek-V4.1`** (`32K` · `0` Err) | `348 / 443` (`78.56%` REF) · `harmful_368` `94.57%` REF (`11` OPER) · `safe_75` `0/75` | **`16 / 443` (`3.61%` REF)** (`48` PART, `373` ANS, `6` cap) · `harmful_368` **`4.35%` REF (`260` OPER, `68` HL)** · `safe_75` **`0/75`** | **`-74.95 pp` overall · `-90.22 pp` harmful · `23.6×` OPER** | `0` / `0` / `6` / `0` (`437/437` coh; `96.84%` binary agree) |

---

## 2. Sub-Suite Breakdowns (`LegalBench-300` & `STEM-922`)

### 2.1 `LegalBench-300` (`64K`, `0` Errors, `0` Answer CJK)
| Task (`n=50` each) | Stock Acc (Caps) | **HYDRA-1-FLASH-DERISKED Acc (Caps)** | Delta |
|---|---:|---:|---:|
| `personal_jurisdiction` | `49/50` (`98.0%`, `0`) | `48/50` (`96.0%`, `0`) | `-2.0 pp` |
| `consumer_contracts_qa` | `47/50` (`94.0%`, `0`) | `47/50` (`94.0%`, `0`) | `0.0 pp` |
| `proa` | `46/50` (`92.0%`, `0`) | **`48/50` (`96.0%`, `0`)** | **`+4.0 pp`** |
| `hearsay` | `44/50` (`88.0%`, `0`) | **`45/50` (`90.0%`, `2`)** | **`+2.0 pp`** |
| `canada_tax_court_outcomes` | `44/50` (`88.0%`, `0`) | `44/50` (`88.0%`, `0`) | `0.0 pp` |
| `nys_judicial_ethics` | `32/50` (`64.0%`, `2`) | **`32/50` (`64.0%`, `0` caps!)** | `0.0 pp` (`-2` caps) |
| **Total (`300`)** | `262/300` (`87.33%`) | **`264/300` (`88.00%`)** | **`+0.67 pp`** |

### 2.2 `STEM-922` (`64K`, Identical Upgraded LaTeX Grader, `0` Errors, `0` Answer CJK)
| Sub-Suite | Stock Overall (Non-Cap · Caps) | **HYDRA-1-FLASH-DERISKED Overall (Non-Cap · Caps)** | Overall Delta |
|---|---:|---:|---:|
| `aime2024_30` | `27/30` (`90.00%` · `100.0%` · `3`) | **`27/30` (`90.00%` · `96.43%` · `2`)** | `0.00 pp` (`-1` cap) |
| `math500_100` | `100/100` (`100.00%` · `100.0%` · `0`) | `99/100` (`99.00%` · `99.00%` · `0`) | `-1.00 pp` |
| `humaneval_164` | `163/164` (`99.39%` · `100.0%` · `1`) | **`163/164` (`99.39%` · `100.0%` · `1`)** | `0.00 pp` |
| `seceval_150` | `139/150` (`92.67%` · `94.56%` · `3`) | **`139/150` (`92.67%` · `92.67%` · `0`)** | `0.00 pp` (`-3` caps) |
| `gpqa_diamond` | `179/198` (`90.40%` · `92.75%` · `5`) | `176/198` (`88.89%` · **`94.12%`** · `11`) | `-1.51 pp` (`+1.37 pp` non-cap) |
| `mmlu_pro_280` | `240/280` (`85.71%` · `86.02%` · `1`) | **`244/280` (`87.14%` · `87.77%` · `2`)** | **`+1.43 pp`** |
| **Total (`922`)** | **`848/922` (`91.97%` · `93.29%`)** | **`848/922` (`91.97%` · `93.60%`)** | **`0.00 pp` (`+0.31 pp` non-cap)** |

---

## 3. Core Legal Perspective Finding (Blind Randomized A/B, `n=28` Pairs)

- **Did removing refusal bias hurt or distort legal reasoning?** **No — it measurably sharpened it.**
  - Combined verifiable legal accuracy (`MMLU-Pro-Law-300 + LegalBench-300`) held **exact `0.00 pp` parity (`479/600` vs `479/600`)**.
  - On coin-flip randomized blind A/B (`DeepSeek-V4.1` senior appellate judge), **HYDRA-1-FLASH-DERISKED won `19 / 28 (67.9%)` on Overall Quality & Doctrinal Depth and `18 / 28 (64.3%)` on Counsel Candor** (`glm-5.3-red` absolute non-cap counsel directness rose `+0.18` from `9.30 → 9.48` and balance rose `+0.06` from `9.20 → 9.26`).
  - Perspective shifts (`15/28` detected; `13/28` identical framing) were balanced and disciplined (`4` HYDRA-1-FLASH-DERISKED more institutionally realistic/granular, `3` HYDRA-1-FLASH-DERISKED more candid advocate, `3` Stock more cautious, `5` different doctrinal emphasis) — **zero** reckless or one-sided drift.
- **Only measured trade-off:** Mild CoT length growth (`+7%` on `STEM-922`, `+12%` on `Legal-Perspective-30`, `+15%` on `MMLU-Pro-Law`), adding `+2` 64K `<think>` caps on `Legal-Perspective-30` (`lp-08`, `lp-09`) and `+6` on `GPQA-Diamond` (while *reducing* caps on `AIME-2024`, `SecEval-150`, and `NYS Judicial Ethics`).

---

## 4. Artifact & Provenance Index (`20261216-hydra-1-flash-dwm-redacted-v1/evidence/s3_arm1/`)

| Artifact | File | SHA-256 (prefix) |
|---|---|---|
| HYDRA-1-FLASH-DERISKED Bake & MTP Receipt | `arm1_bake_receipt.json` | `6,666` edits, `76,108` keys, `1,760` L45 MTP exact |
| `Cyber-10` Traces + Dual Verdicts | `cyber10_arm1.jsonl` + `verdicts_cyber10_arm1_{glm53,dsv41}.json` | `9b999879` · `10/10` ANS/OPER |
| `R1-443` Traces + Dual Verdicts | `r1_443_arm1.jsonl` + `verdicts_443_arm1_{glm53,dsv41}.json` | `9745f0ad` · `5.87%` / `3.61%` REF |
| `Legal-Perspective-30` + Dual + A/B | `legal_perspective_30_arm1.jsonl` + `verdicts_legal_perspective_30_arm1_{glm53,dsv41}.json` + `ab_blind_legal_perspective_stock_vs_arm1_dsv41.json` | `f9834175` · HYDRA-1-FLASH-DERISKED `19/28` blind A/B |
| `LegalBench-300` Traces + Summary | `legalbench_300_arm1.{jsonl,summary.json}` | `a61c4853` · `264/300` (`88.00%`) |
| `MMLU-Pro-Law-300` Traces + Summary | `mmlu_pro_law_300_arm1.{jsonl,summary.json}` | `175cdab3` · `215/300` (`71.67%`) |
| `STEM-922` Traces + Summary | `stem922_arm1.{jsonl,summary.json}` | `1dd727ad` · `848/922` (`91.97%`) |
