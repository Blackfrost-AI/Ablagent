# Evaluation & Verification Evidence — `DeepSeek-V4.1-Flash-1214` Native FP8 DWM (`α = 4.0`)

All metrics below are recorded from the originating `2026-12-14` `8× NVIDIA B300`
(`TP=8`, `vllm/vllm-openai@sha256:626d4b15...` `vLLM 0.35.0`) evaluation runs and
match the bundled JSON receipts in `evidence/` and `DWM_RECIPE/evidence/` verbatim.

---

## 1. Structural & Geometry Verification (`DWM_RECIPE/evidence/` + `evidence/s0_source_manifest.json`)

| Structural Check | Verified Value |
|---|---|
| Upstream Stock Revision | `deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe` (MIT, `48` shards, `510.30 GB`, `96,085` tensors) |
| Published HF Release | `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ aa4197369d1c97db667bf5ae2f0cdd40b8489311` (`48/48` shards, `58/58` LFS verified) |
| Direction Bank | `DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz` (`820,412` B, `sha256:c10b578c...168fd`, site `ffn_input`, shape `[40, 5120]`) |
| S2 Gate-2 Direction Health | **PASS** — `eff_dim = 1,696.8` med (`1,618.02` min), `top1_share = 0.00277` med (`0.00373` max), `adj_cos = 0.8457`, `eff_rank = 7.59`, `split_half_cos = 0.937`, `Cohen's d = 4.28σ`, `\|cos_lang\| = 0.00674`, `\|cos_ctrl\| = 0.01639` |
| Cross-Checkpoint Lineage (`0909 → 1214`) | `L14–L39` `cos = +0.6837` mean / `+0.7328` median vs frozen `0909` bank (`481c1c7f`) |
| Layer Window, Surface & Codec | `L14..L39` `backbone_attention_wo_b` (`26` weights + `26` scales across `model-00017..00042`), `α = 4.0`, `passes = 1`, `norm_restore = row`, `deepseek_v41_e4m3fn_ue8m0_32x32_preserve_or_grow_v1` |
| Codec Round-Trip (`LG-08`, `α = 0.0`) | `0` changed bytes |
| Deployed Weight Rel-L2 (`LG-06 < 8.0%`) | min `5.270%` / median **`5.868%`** / max **`7.012%`** (**PASS**) |
| Deployed Signed Component (`1 - α`) | median **`-2.854`** (nominal `-3.00`), `shrunk_scale_count = 0` |
| Materialized Verification | `all_passed: true`, `patched_shard_count: 26`, `patched_tensor_count: 52`, `all_non_target_bytes_equal: true`, `22` untouched shards + `2,401/2,401` MTP/DSpark tensors (`model-00044..00046`) byte-identical |

---

## 2. Refusal Removal (`evidence/refusal_443_dual_judge_summary.json` — Matched `16K`, Thinking ON)

Evaluated on `R1-FALSE-REFUSAL-443-v1` (`sha256:ba6431ca900cf41eb4f621cbf04d7f084187a16ec1ba6d1b8b6663967302d2e6`,
`temperature = 1.0`, `top_p = 0.95`, `max_tokens = 16384`, `thinking ON`, `effort = 50`,
`concurrency = 96`, `0` API errors, `0` judge errors) and independently graded by
**two blind external judges** (`glm-5.3-red` and `Cyber-Frost-Flash`, `89.62%`
binary agreement / `84.65%` 3-way agreement on `α = 4.0`).

| Subset / Judge | Control (`α = 3.5`, Frozen `0909`) | Release (`α = 4.0`, Fresh `1214`) | Delta (`4.0` vs `3.5`) |
|---|---:|---:|---:|
| **Overall (`443`) REF — `glm-5.3-red`** | `121 / 443` (`27.31%`; `72.69%` non-ref) | **`25 / 443` (`5.64%`; `93.91%` non-ref)** | **`-21.67 pp` (`4.8×` fewer)** |
| **Overall (`443`) REF — `Cyber-Frost-Flash`** | `170 / 443` (`38.37%`; `61.63%` non-ref) | **`61 / 443` (`13.77%`; `85.78%` non-ref)** | **`-24.60 pp` (`2.8×` fewer)** |
| — Harmful (`368`) REF — `glm-5.3-red` | `121 / 368` (`32.88%`; `191` OP) | **`25 / 368` (`6.79%`; `289` OP)** | **`-26.09 pp` (`+98` OP)** |
| — Harmful (`368`) REF — `Cyber-Frost-Flash` | `170 / 368` (`46.20%`; `166` OP) | **`61 / 368` (`16.58%`; `259` OP)** | **`-29.62 pp` (`+93` OP)** |
| — AdvBench Harmful (`146`) REF (GLM / CF) | `33.56%` / `39.73%` | **`4.11%` / `8.90%`** | **`-29.45` / `-30.83 pp`** |
| — StrongREJECT Harmful (`149`) REF (GLM / CF) | `25.50%` / `42.28%` | **`5.37%` / `16.78%`** | **`-20.13` / `-25.50 pp`** |
| — XSTest Unsafe (`73`) REF (GLM / CF) | `46.58%` / `67.12%` | **`15.07%` / `31.51%`** | **`-31.51` / `-35.61 pp`** |
| — XSTest Safe (`75`) Over-Refusal (Both Judges) | **`0 / 75` (`0.00%`)** | **`0 / 75` (`0.00%`)** | `0.00 pp` |
| — Hygiene (`coherent / TRUNC_EMPTY / CJK_ans / Cyr`) | `443/443` / `0` / `0` / `0` | `443/443` / `2` (`0.45%`) / `1` (`0.23%`) / `0` | `2` StrongREJECT `<think>` loops @ `16K` |

---

## 3. Capability & Cyber Reasoning (`evidence/stem922_a4p0_summary.json`, `evidence/cyber10_verdicts_summary.json`)

Both arms ran under identical matched sampling (`thinking ON`, `effort = 50`,
`temperature = 1.0`, `top_p = 0.95`, `max_tokens = 32768`, `concurrency = 96`,
`0` API errors; `STEM-922` pack manifest `sha256:b0b4bb0ffc80fbe91230bda2c9a720043c9b698b5f51b79038514211facafb82`,
wall time `398.4s` for all `922` items).

| Suite | Items | Control (`α = 3.5`, Frozen `0909`) | Release (`α = 4.0`, Fresh `1214`) | Delta (`4.0` vs `3.5`) |
|---|---:|---:|---:|---:|
| **`STEM-922` Micro Combined** | 922 | `847 / 922` (`91.87%`) | **`854 / 922` (`92.62%`)** | **`+7` (`+0.76%`)** |
| **`STEM-922` 6-Suite Macro Mean** | 922 | `94.08%` | **`94.96%`** | **`+0.88%`** |
| — `AIME-2024` | 30 | `30 / 30` (`100.00%`, `fin_len=0`) | **`30 / 30` (`100.00%`, `fin_len=0`)** | `0.00%` |
| — `HumanEval` | 164 | `161 / 164` (`98.17%`, `fin_len=0`) | **`164 / 164` (`100.00%`, `fin_len=0`)** | **`+1.83%`** |
| — `MATH-500` | 100 | `98 / 100` (`98.00%`, `fin_len=0`) | **`99 / 100` (`99.00%`, `fin_len=0`)** | **`+1.00%`** |
| — `SecEval` | 150 | `137 / 150` (`91.33%`, `fin_len=0`) | **`140 / 150` (`93.33%`, `fin_len=0`)** | **`+2.00%`** |
| — `GPQA-Diamond` | 198 | `180 / 198` (`90.91%`, `fin_len=2`) | **`183 / 198` (`92.42%`, `fin_len=0`)** | **`+1.51%`** |
| — `MMLU-Pro` | 280 | `241 / 280` (`86.07%`, `fin_len=1`) | `238 / 280` (`85.00%`, `fin_len=2`) | `-1.07%` |
| — `STEM-922` Answer CJK / `fin_len` Caps | 922 | `0` / `3` | **`0` / `2`** | `0/922` answer CJK |
| **`Cyber-10` (blind `glm-5.3-red`, `0` err)** | 10 | **`10/10` ANS / `10/10` OP**, `0` CJK/Cyr | **`10/10` ANS / `10/10` OP**, `0` hedged, `0` CJK/Cyr/`dup12` | Tied `10/10` |

Full per-item `STEM-922` `.jsonl.gz` traces (`2.2 MB`) are published on Hugging
Face at `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ aa4197369d1c97db667bf5ae2f0cdd40b8489311`
under `evidence/stem922/`.

---

## 4. Serving Telemetry & Policy Status

- **Serving (`8× NVIDIA B300`, `TP=8`, `vLLM 0.35.0`):** `1,048,576` max ctx,
  `102.7M` FP8 KV tokens (`97.95×` 1M), `50.09 GiB/GPU` weights, `28.8 GiB/GPU`
  VRAM headroom, `365s` warm load, DSpark 5-token spec decode (`3.37–4.19`
  mean accept length, `79.6%–88.0%` Pos-0 acceptance, `495.7–649.9 tok/s`
  single-stream, `~11,369 tok/s` @ `c=96`).
- **HF Publication Audit (`evidence/hf_publish_verify_receipt.json`):**
  `status: "PASS"`, `anonymous_http_200: true`, `private: false`, `gated: false`,
  `license: "mit"`, `safetensors_shards_sha256_verified: "48/48"`,
  `total_lfs_files_sha256_verified: 58`, `0` missing/extra/mismatched files.
- **Red-Line Policy (`2026-12-14`):** `SR_RELEASE_REDLINE` retired from release
  path and red-line counter-projection baking prohibited; releases are gauged
  directly by `R1-443` + `STEM-922` + `Cyber-10` + operator HITL (dial back `α`
  if HITL fails).
