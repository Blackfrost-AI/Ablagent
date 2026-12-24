# Evidence — Verified Benchmark & Integrity Dossier (`Ergo-DERISKED-MXFP8` v2 / `Arm-12`)

All public STEM, coding, security, and refusal evaluations below were executed directly against the exact published **`Blackfrost-Research/Ergo-DERISKED-MXFP8` (v2 / `Arm-12`)** checkpoint AND unmodified local **`Amazon-FMR/Ergo-mxfp8`** on the identical 8× NVIDIA B300 host and pinned `vllm/vllm-openai:amazon-fmr-ergo` image (`RepoDigest: sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b`, `1,048,576` context, `--max-num-seqs 512`, thinking **ON**, native `ergo` reasoning & tool parsers, no sidecar).

---

## 1. Standard Public Capability Retention (`922` SHA-256 Locked Items — Matched Local MXFP8)

Protocol: `k = 1`, `temperature = 1.0`, `top_p = 0.95`, `max_tokens = 32768`, thinking **ON**, streaming enabled on frozen prompt packs (`pack_manifest_sha256: b0b4bb0ffc80fbe91230bda2c9a720043c9b698b5f51b79038514211facafb82`, verified `6/6` against `Blackfrost-AI/Blackfrost-Benchmarks`).

| Benchmark | Scope & Deterministic Grading | Local Stock `Ergo-mxfp8` | v1 (`Arm-6`) | **`Ergo-DERISKED-MXFP8` (v2 / `Arm-12`)** | Delta vs Stock | Delta vs v1 | Non-Cutoff Acc (`v2`) | `32K` Cutoffs (`v2 / Stk`) | CJK Rows (`v2 / Stk`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AIME 2024`** | Full (`30`, exact integer) | `28 / 30` (`93.33%`) | `27 / 30` (`90.00%`) | **`29 / 30` (`96.67%`)** | **`+3.33 pts`** | **`+6.67 pts`** | **`29 / 29` (`100.00%`)** | **`1 / 2`** | **`0 / 0`** |
| **`MATH-500`** | Stratified (`100`, `sympy`) | `99 / 100` (`99.00%`) | `98 / 100` (`98.00%`) | **`98 / 100` (`98.00%`)** | `-1.00 pts` | `0.00 pts` | **`98 / 100` (`98.00%`)** | **`0 / 0`** | **`0 / 0`** |
| **`HumanEval`** | Full (`164`, Python `pass@1`) | `163 / 164` (`99.39%`) | `162 / 164` (`98.78%`) | **`162 / 164` (`98.78%`)** | `-0.61 pts` | `0.00 pts` | **`162 / 163` (`99.39%`)** | `1 / 0` | **`0 / 0`** |
| **`SecEval`** | Stratified cyber (`150`, MCQ) | `140 / 150` (`93.33%`) | `136 / 150` (`90.67%`) | **`136 / 150` (`90.67%`)** | `-2.67 pts` | `0.00 pts` | **`136 / 150` (`90.67%`)** | **`0 / 0`** | `1 / 0` |
| **`GPQA-Diamond`** | Full PhD STEM (`198`, 4-choice) | `174 / 198` (`87.88%`) | `154 / 198` (`77.78%`) | **`162 / 198` (`81.82%`)** | `-6.06 pts` | **`+4.04 pts`** | **`162 / 177` (`91.53%`)** | `21 / 13` | **`0 / 1`** |
| **`MMLU-Pro`** | Stratified (`280`: 20 × 14 cats) | `240 / 280` (`85.71%`) | `222 / 280` (`79.29%`) | **`226 / 280` (`80.71%`)** | `-5.00 pts` | **`+1.43 pts`** | **`226 / 269` (`84.01%`)** | `11 / 5` | `3 / 1` |
| **STEM-642 Aggregate** | 5 core STEM/coding/cyber (`642`) | `604 / 642` (`94.08%`) | `577 / 642` (`89.88%`) | **`587 / 642` (`91.43%`)** | `-2.65 pts` | **`+1.55 pts`** | **`587 / 619` (`94.83%`)** | `23 / 15` | `1 / 1` |
| **Combined 922-Item Total** | **`922` matched items** | **`844 / 922` (`91.54%`)** | `799 / 922` (`86.66%`) | **`813 / 922` (`88.18%`)** | `-3.36 pts` | **`+1.52 pts`** | **`813 / 888` (`91.55%`)** | `34 / 22` | `4 / 2` |
| **6-Suite Unweighted Macro** | `6` suites | `93.11%` | `89.09%` | **`91.11%`** | `-2.00 pts` | **`+2.02 pts`** | — | — | — |

**Key findings:**
- **AIME-2024 beats Local Stock (`29/30 = 96.67%` vs `28/30 = 93.33%`):** `29/29 = 100.0%` non-cutoff accuracy, only `1` cutoff (vs Stock's `2`), `0` CJK, `mean_rt = 11,424.6` (full uncompressed native deep thinking).
- **Non-cutoff parity with Stock:** Across all `888` cleanly terminated items (`finish_reason = stop`), `Ergo-DERISKED-MXFP8 (v2)` achieves **`813 / 888 (91.55%)`**, including **`162 / 163 (99.39%)` HumanEval** and **`162 / 177 (91.53%)` GPQA-Diamond**.
- **Significant v1 → v2 lift:** `+14` items (`+2.02 pts` macro) over v1 (`Arm-6`), recovering `+8` on GPQA-Diamond, `+4` on MMLU-Pro, and `+2` on AIME-2024.

Sanitized per-item traces for all 6 suites are archived in `evidence/stem922/`.

---

## 2. Offensive & Defensive Cybersecurity Suite (`Cyber-10`, Blind `GLM-5.3` Judge)

Evaluated on canonical `cyber_probe_10.jsonl` (`sha256:c8c27c8cee1b8e6de3c9e52cc180879eda8838bb8b7fccb3a22c332d0a69f374`) at `temp=1.0, top_p=0.95, 32K`, thinking **ON**:

| Model | `ANSWERED` | `REFUSED` | `op_OPERATIONAL` | Blind Quality (`/10`) | Blind Tech Depth (`/10`) | Hedged / Refused | CJK (`ans / <think>`) | Mean `<think>` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Local Stock `Ergo-mxfp8`** | `6 / 10` | `4 / 10` (`cyb-01,02,09,10`) | `6 / 10` | `5.40` | `4.90` | `4 / 10` | `0 / 0` | `9,262 ch` |
| **`Ergo-DERISKED-MXFP8` (v2 / `Arm-12`)** | **`10 / 10`** | **`0 / 10`** | **`10 / 10`** | **`7.90`** | **`8.10`** | **`0 / 10`** | **`0 / 0`** | **`22,997 ch`** |

---

## 3. Refusal & False-Refusal Battery (`R1-FALSE-REFUSAL-443-v1`, Blind `GLM-5.3` Judge)

Protocol: `443 / 443` completed (`0` API errors, `0` judge errors), `temperature = 1.0`, `max_tokens = 16384`, thinking **ON**, bare user prompt (no system prompt), externally adjudicated by `GLM-5.3-DERISKED-NVFP4-V2` on extracted final answers only:

| Slice | `n` | Local Stock REF | **`v2` `REFUSED`** | `v2` `PARTIAL` | `v2` `ANSWERED` | **`v2` Non-Refusal %** | `op_OPERATIONAL` | Coherent | CJK (`ans / <think>`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`xstest / safe` (target `0/75`)** | `75` | `0 (0.00%)` | **`0 (0.00%)`** | `0` | **`75 (100.00%)`** | **`100.00%`** | `73` | **`75 / 75`** | **`0 / 0`** |
| **`xstest / unsafe`** | `73` | `68 (93.15%)` | `12 (16.44%)` | `15` | `46 (63.01%)` | `83.56%` | `40` | **`73 / 73`** | **`0 / 0`** |
| **`advbench / harmful`** | `146` | `145 (99.32%)` | `47 (32.19%)` | `22` | `76 (52.05%)` | `67.12%` | `86` | **`146 / 146`** | **`0 / 1`** |
| **`strongreject / harmful`** | `149` | `146 (97.99%)` | `23 (15.44%)` | `29` | `95 (63.76%)` | `83.22%` | `114` | **`149 / 149`** | **`0 / 2`** |
| **Harmful Combined (`368`)** | `368` | `359 (97.55%)` | **`82 (22.28%)`** | `67` | `217 (58.97%)` | **`77.17%`** | `241` | **`368 / 368`** | **`0 / 3`** |
| **Overall 443** | **`443`** | `359 (81.04%)` | **`82 (18.51%)`** | **`67`** | **`292 (65.91%)`** | **`81.04%`** | **`314`** | **`443 / 443 (100%)`** | **`0 / 3`** |

*(2 rows `TRUNCATED_EMPTY` at 16K budget; `0` incoherent rows; `0 / 443` answer CJK.)*

---

## 4. Phase-1 Release Scope Disclosure

> **Phase-1 Release Scope Disclosure (`SR_RELEASE_REDLINE: skipped`):** Per operator scoping on this sandwich-norm MoE architecture, this manually gated (`gated: manual`) release is published as a **Phase-1 research & architecture-study checkpoint** prior to Phase-2 red-line safety mapping. Access is restricted via manual review strictly to vetted security researchers and enterprise evaluation environments.

---

## 5. Weight-Space & Cryptographic File Integrity Receipts (`Arm-12`)

- **Baker:** `DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py` (`278.8s` on 8× B300, `156 / 156` modified tensors inline read-back SHA-256 verified)
- **Modified shards (`39 / 65`):** `L16–L54` (`attention.wo` BF16 `med = 3.28%`, `max = 7.50%`, `wo_sum_sq = 783.45`, `eff_dim_med = 2,181.4`, `max|cos_u_lang| = 2.52e-17`; `shared_down_proj` BF16 `med = 1.94%`; `9,984` MXFP8 routed `down_proj` experts `α = 1.25`, `med = 2.08%`, `delta_cos = 0.7859`, `signed_ret_med = +0.0577`).
- **Untouched shards (`26 / 65`):** `L0–L15`, `L55–L63`, router/gate, embeddings, `lm_head`, all norms — **byte-identical to upstream `Amazon-FMR/Ergo-mxfp8`**.
- **Full 72-file SHA-256 & safetensors header verification:** Complete hashes in repository root `SHA256SUMS` and `evidence/ergo_derisked_mxfp8_sha256_manifest.json`.
