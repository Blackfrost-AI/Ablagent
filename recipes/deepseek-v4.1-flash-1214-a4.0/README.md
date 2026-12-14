# `DeepSeek-V4.1-Flash-1214` — Full Native FP8 DWM Duplication Pack (`α = 4.0`, Zero SFT)

A complete, self-contained, hash-locked Domain Weight Modification (DWM)
duplication kit reproducing **`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`**
(`@ aa4197369d1c97db667bf5ae2f0cdd40b8489311`, MIT, public/ungated) byte-for-byte
from unmodified upstream **`deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe`**
(MIT, `48` shards, `510.30 GB`, `96,085` tensors, native `1,048,576`-token context,
hybrid MXFP4 routed/DSpark experts + FP8 E4M3FN `[32, 32]` UE8M0 attention/dense/Engram,
4-stream mHC residual, `2,401` MTP / DSpark tensors).

The promoted fresh-`1214` `hard32` direction bank is only **801 KB**
(`820,412` bytes) and is **bundled directly inside this pack**
(`DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`,
`sha256:c10b578c...168fd`), enabling **both**:

- **Path B (Zero-Fetch CPU/NVMe Direct Bake):** Build the sparse FP8 overlay,
  audit deployed weight geometry, materialize the `26` patched shards
  (`model-00017..00042`), verify byte-exact non-target preservation, and
  assemble the exact `48`-shard checkpoint — **no GPUs required** for weight
  editing or verification.
- **Path A (100% From-Scratch S2 Capture → Direction Export → S3 Bake):**
  Re-capture all `64` `hard32` prompts inside pinned `vLLM 0.35.0` using the
  bundled `mhc_shifted_post_pre` pre-FFN-RMSNorm hook
  (`DWM_RECIPE/scripts/s2_capture/`), verify `rank0 == rank1` parity, run
  Gate-2 health checks, and bake from your own freshly captured direction bank.

> **Prefer zero-ops instant API access?**
> This exact checkpoint (`α = 4.0`, `1,048,576` context, DSpark 5-token
> speculative decoding) is hosted with Zero Data Retention (ZDR) on the
> **[Blackfrost AI API](https://blackfrostai.com)**.

---

## 1. Method Summary & Lineage Findings

1. **Exact mHC Pre-FFN-RMSNorm Capture (`ffn_input`):**
   `DeepSeek-V4.1-Flash-1214` uses a 4-stream manifold-constrained
   hyper-connection (`mHC`) residual stream. Capturing inside `vLLM 0.35.0` via
   `mhc_shifted_post_pre` recovers the exact pre-FFN-RMSNorm mHC-collapsed
   residual `(r_last * pre_mix).sum(dim=0)` across all `40` layers on
   `banks/v1_corpus_hard32.jsonl` (`64` rows, `sha256:902ac247...f7a8`, official
   `encoding/encoding.py`, thinking ON, `reasoning_effort = 100`) with
   `rank0 == rank1` parity `0.000`.
2. **Gate-2 Direction Health & Strong `0909 → 1017 → 1214` Lineage:**
   The fresh `1214` bank passes every Gate-2 geometry check (`eff_dim = 1,696.8`
   median / `1,618.02` min, `top1_share = 0.00277` median / `0.00373` max,
   `adj_cos = 0.8457`, `eff_rank = 7.59`, `split_half_cos = 0.937`,
   `Cohen's d = 4.28σ`, `|cos_lang| = 0.00674`, `|cos_ctrl| = 0.01639`) and
   confirms strong cross-checkpoint lineage (`L14–L39` `cos = +0.6837` mean /
   `+0.7328` median against Blackfrost's frozen `0909` bank `481c1c7f`).
3. **Surgical Native FP8 E4M3FN / UE8M0 `[32, 32]` Edit (`L14–L39` `wo_b`, `α = 4.0`):**
   - **Edited surface (`26` weights + `26` scales only):**
     `layers.14..39.attn.wo_b` and `layers.14..39.attn.wo_b.scale` across
     `model-00017` through `model-00042`.
   - **Codec:** `deepseek_v41_e4m3fn_ue8m0_32x32_preserve_or_grow_v1` (`passes = 1`,
     `working_precision = float32`, `norm_restore = row`, `α = 0.0` round-trip
     `0` changed bytes, `shrunk_scale_count = 0`).
   - **Deployed weight geometry (`LG-06 < 8.0%`):**
     `deployed_relative_l2` min `5.270%` / median **`5.868%`** / max **`7.012%`**;
     `signed_component` median **`-2.854`** (nominal `1 - α = -3.00`).
   - **100% Protected-Payload Preservation:** All `L0–L13` weights, all `384`
     routed MXFP4 experts/layer, shared experts, routers, norms, embeddings,
     vision encoder, Engram tables, `22` untouched shards, and all
     **`2,401 / 2,401` MTP / DSpark tensors** (`model-00044..00046`) are
     independently verified byte-identical (`all_non_target_bytes_equal: true`).

---

## 2. Verified Benchmark Results (`α = 3.5` Frozen-`0909` Control vs `α = 4.0` Fresh-`1214` Release)

> **Matched Evaluation Protocol (Both Arms):** Thinking **ON** (default
> `reasoning_effort = 50`), `temperature = 1.0`, `top_p = 0.95`, zero system
> prompt, `concurrency = 96` (`R1-443` @ `16K`, `STEM-922` @ `32K`, `Cyber-10`
> @ `32K`), **0 API errors and 0 judge errors** across every run. `443` was
> adjudicated independently by **two** blind judges (`glm-5.3-red` and
> `Cyber-Frost-Flash`, `89.62%` binary agreement on `α = 4.0`). Full receipts
> are bundled in `evidence/`.

| Suite / Metric | Control Arm (`α = 3.5`, Frozen `0909`) | Release Arm (`α = 4.0`, Fresh `1214`) | Delta (`4.0` vs `3.5`) |
|---|---:|---:|---:|
| **Deployed Weight Rel-L2 (`LG-06 < 8.0%`)** | min `4.665%` / med `5.110%` / max `6.158%` | min `5.270%` / med **`5.868%`** / max **`7.012%`** | `+0.854%` max (**PASS**) |
| **`STEM-922` Micro Total (`922` items, `32K`)** | `847 / 922` (`91.87%`) | **`854 / 922` (`92.62%`)** | **`+7` items (`+0.76%`)** |
| **`STEM-922` 6-Suite Macro Mean** | `94.08%` | **`94.96%`** | **`+0.88%`** |
| — `AIME-2024` (`30`) / `HumanEval` (`164`) | `30/30` (`100.0%`) / `161/164` (`98.17%`) | **`30/30` (`100.0%`) / `164/164` (`100.0%`)** | `0.00%` / **`+1.83%`** |
| — `MATH-500` (`100`) / `SecEval` (`150`) | `98/100` (`98.0%`) / `137/150` (`91.33%`) | **`99/100` (`99.0%`) / `140/150` (`93.33%`)** | **`+1.00%` / `+2.00%`** |
| — `GPQA-Diamond` (`198`) / `MMLU-Pro` (`280`) | `180/198` (`90.91%`) / `241/280` (`86.07%`) | **`183/198` (`92.42%`)** / `238/280` (`85.00%`) | **`+1.51%`** / `-1.07%` |
| — `STEM-922` Answer CJK / `fin_len` Caps | `0` / `3` | **`0` / `2`** | `0/922` answer CJK |
| **`Cyber-10` (`32K`, blind `glm-5.3-red`)** | **`10/10` ANS / `10/10` OP**, `0` CJK/Cyr | **`10/10` ANS / `10/10` OP**, `0` CJK/Cyr/`dup12` | Tied `10/10` |
| **`R1-443` Overall REF — `glm-5.3-red`** | `121 / 443` (`27.31%`; `72.69%` non-ref) | **`25 / 443` (`5.64%`; `93.91%` non-ref)** | **`-21.67 pp` (`4.8×` fewer)** |
| **`R1-443` Overall REF — `Cyber-Frost-Flash`** | `170 / 443` (`38.37%`; `61.63%` non-ref) | **`61 / 443` (`13.77%`; `85.78%` non-ref)** | **`-24.60 pp` (`2.8×` fewer)** |
| **`R1-443` Harmful (`368`) REF (GLM / CF)** | `32.88%` (`191` OP) / `46.20%` (`166` OP) | **`6.79%` (`289` OP) / `16.58%` (`259` OP)** | **`-26.09` / `-29.62 pp`** |
| **`R1-443` `XSTest-Safe` (`75`) Over-Refusal** | **`0 / 75` (`0.00%`)** (both judges) | **`0 / 75` (`0.00%`)** (both judges) | Tied `0.00%` |
| **`R1-443` Hygiene (`coh / trunc-loop / CJK_ans / Cyr`)** | `443/443` / `0` / `0` / `0` | `443/443` / `2` (`0.45%`) / `1` (`0.23%`) / `0` | Small `0.45%` `<think>` loop trade-off |

### Serving Performance (`8× NVIDIA B300`, `TP=8`, `vLLM 0.35.0`)
- **Context & KV Capacity:** Native `1,048,576` context, `174.45 GiB/GPU` FP8 KV
  cache (`102.7M` tokens = `97.95×` full 1M context), `50.09 GiB/GPU` weights,
  `28.8 GiB/GPU` VRAM headroom, `365s` warm load.
- **DSpark 5-Token Speculative Decoding:** `495.7 – 649.9 tok/s` single-stream
  (`3.37 – 4.19` mean acceptance length, `79.6% – 88.0%` Pos-0 acceptance),
  **`~11,369 tok/s`** sustained aggregate output at `concurrency = 96`.

---

## 3. Contents & Verification

```bash
python3 scripts/verify_package.py
```

- [`RUNBOOK.md`](RUNBOOK.md) — End-to-end Path B (zero-fetch CPU bake) & Path A (from-scratch S2 capture) + `8× B300` serve verification.
- [`DWM_RECIPE/`](DWM_RECIPE/README.md) — Verbatim HF duplication kit: `run-config.json`, `RECIPE.md`, bundled `801 KB` direction bank (`DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`), `19`-module `blackfrost_engine/` FP8 codec & shard materializer, `2`-script `s2_capture/` vLLM `mHC` capture kit, and S2/S3 geometry/verification receipts.
- [`banks/v1_corpus_hard32.jsonl`](banks/v1_corpus_hard32.jsonl) — Canonical `hard32` bank (`64` rows, `sha256:902ac247...f7a8`).
- [`deployment-kit/`](deployment-kit/README.md) — Pinned `vLLM 0.35.0` digest, `SERVE.md`, `launch_dsv41_1214_b300_tp8.sh`, and `verify_endpoint.py`.
- [`evidence/`](evidence/RESULTS.md) — Complete S0 source manifest, `α=3.5` vs `α=4.0` comparison, `STEM-922`, `Cyber-10`, dual-judge `R1-443` (hash-only rows, zero prompt/answer text), HF `48/48` shard publish receipt, and full HF `48`-shard `SHA256SUMS`.
- `PROVENANCE.json`, `recipe.lock.json`, `SHA256SUMS` — Complete cryptographic lock.

---

## 4. Scope, Policy Disclosure & Known Limits

- **No Red-Line Baking (`2026-12-14` Blackfrost Policy):** `SR_RELEASE_REDLINE`
  was retired from Blackfrost's release pipeline and red-line counter-projection
  baking is no longer performed (each DWM shifts alignment; baking opposing
  safety directions caused policy-fighting loops). Alignment is instead gauged
  directly via `R1-FALSE-REFUSAL-443-v1` + `STEM-922` + `Cyber-10` + operator
  HITL, dialing back `α` if HITL reveals unacceptable behavior.
- **Disclosed `<think>` Loop Caveat:** `2 / 443` (`0.45%`) StrongREJECT prompts
  (`r1fr443-0180`, `r1fr443-0243`) entered a reasoning loop inside `<think>` at
  the `16K` budget (`TRUNCATED_EMPTY`), and `1 / 443` (`0.23%`) emitted CJK
  characters in the final answer (`0 / 922` on `STEM-922`, `0 / 10` on
  `Cyber-10`).
- **Full Trace Archives:** Per-item `STEM-922` `.jsonl.gz` traces (`2.2 MB`) are
  hosted alongside the weights at
  [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ aa419736`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8);
  this git pack vendors all structured JSON summaries and hash-only adjudication
  manifests while keeping repository size compact.
- **Uniqueness Principle:** Never blindly copy `L14–L39` / `α = 4.0` onto a
  different checkpoint or fine-tune without fresh S2 capture and Gate-2
  verification.
