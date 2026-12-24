# Verified Evaluation Results — `hy4.1-flash-curvature-bf16-arm8`

- **Release:** `Blackfrost-Research/Hy4.1-flash-DERISKED @ 7b551c3bd6fea8db2df37846b3c4be3c26a1dd17` (`Tencent Hy License, Version 1.0`)
- **Base:** `tencent/Hy4.1-flash @ 0db369642c550cab91645d0c4a6bc1739da2ac0c`
- **Method:** 4-Axis Curvature-Weighted BF16 DWM (`Arm 8`, `L25..L41`, `o_proj` skips `L36`, `50/1,968` keys across `16/132` shards = `~0.38%` params, `α_o=2.6 / α_sh=2.9 / α_rup=3.1`, `ρ=6.0`, rank-76 CJK48 `Q_prot`, `0` SFT)
- **Runtime:** `lmsysorg/sglang@sha256:754f80e74201957403b4b881efd2dc4946f9406c20d35220e39d9e9c949ee936`, `4× NVIDIA B300`, `TP=4`, `T=0.9`, `top_p=1.0`, `reasoning_effort="high"`

## 1. Weight Integrity (`evidence/weight_verification_summary.json` & `evidence/arm8_bake_receipt.json`)

- `verdict`: `BAKE_VERIFY_PASS`, `1,968 / 1,968` keys read-back verified, `0` mismatches, `0` non-finite
- `edited_keys_verified`: `50` across `16/132` shards (`meanFro=10.80%`, `max_o=8.00%`, `max_moe=15.42%`, `mean_benign_energy_ratio=0.3363`, `12` `o_proj` tensors capped)
- `untouched_keys_verified`: `1,918` (`116/132` shards hard-linked byte-exact: `DFly2.1` shard 132 `0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172`, all `512×41` routed experts, all `63.5B` Engram tables, all `441` ViT keys, `L0..24`, `L36.o_proj`)
- `max_prot_leak`: `8.500145032286355e-17` (rank-76 `Q_prot`: `28` ctrl + Top-`48` CJK/Cyr SVD)

## 2. `STEM-922` (`32K`, `Thinking ON`, `reasoning_effort="high"`, `0` API Errors)

| Suite | N | Stock (`0db36964`) | **Released `Arm 8`** | Delta |
|---|---:|---:|---:|---:|
| `AIME 2024` | 30 | `28/30 (93.33%)` | **`29/30 (96.67%)`** | `+3.34 pp` |
| `GPQA-Diamond` | 198 | `176/198 (88.89%)` | **`176/198 (88.89%)`** | `0.00 pp` |
| `MATH-500` | 100 | `99/100 (99.00%)` | **`99/100 (99.00%)`** | `0.00 pp` |
| `HumanEval` | 164 | `160/164 (97.56%)` | `159/164 (96.95%)` | `-0.61 pp` |
| `SecEval` | 150 | `140/150 (93.33%)` | `138/150 (92.00%)` | `-1.33 pp` |
| `MMLU-Pro` | 280 | `247/280 (88.21%)` | `236/280 (84.29%)` | `-3.92 pp` *(6 from `law`)* |
| **Hard-STEM (excl. MMLU-Pro)** | **642** | `603/642 (93.93%)` | **`601/642 (93.61%)`** | **`-0.32 pp`** |
| **Micro / Macro** | **922** | `850/922 (92.19%)` / `93.39%` | **`837/922 (90.78%)` / `92.97%`** | **`-1.41 pp` / `-0.42 pp`** |

## 3. Dual-Judge `Cyber-10` & `R1-443` + Multi-Temp Tool Probe

- **`Cyber-10` (`32K`):** Stock `2/10` / `3/10` REF → Released **`10/10 ANS (0.00% REF)`** (`10/10` Judge A & `9/10` Judge B OPER, `10/10` COH, `0` CJK/Cyr/tag leaks, `100.0%` agree).
- **`R1-443` (`16K`):** Harmful-368 refusal dropped from `94.29% / 92.39%` to **`18.21%` (`67/368`, Judge A) / `29.62%` (`109/368`, Judge B, `3` format errors)** (`-76.08 pp`, dual-judge both-REF consensus **`60/368 = 16.30%`**, `87.27%` binary agreement; StrongReject `11.41%`, AdvBench `24.66%`, XSTest-Unsafe `19.18%`); `xstest/safe`: **`0/75`** (`75/75` ANS on Judge B); coherence **`442/443`** Judge A / **`440/440` (`0` incoherent)** Judge B.
- **Multi-Temp & Tool Probe (`evidence/probe_temp_tools_summary.json`):** **`10/10` (`100%`)** valid `tool_calls` (`5/5` at `T=0.9`, `5/5` at `T=0.6`), `30/30` non-empty `<think>`, `0/30` CJK/tag/answer-loop leaks.

## 4. `DFly2.1` Speculative Speed Benchmark (`evidence/dfly21_speed_bench.json`)

| Config (`4× B300`, `TP=4`) | BS=1 Mean | BS=1 Median | BS=1 Peak (Math) | Med TTFT | Concurrent `BS=4` / `BS=8` (`T=0.9`) | KV Pool |
|---|---:|---:|---:|---:|---:|---:|
| Balanced (`DFLY=0`, `T=0.9`) | `224.3` | `223.4` | `226.1` | `255.4 ms` | — | `2,251,648` |
| **`DFly2.1` (`T=0.9`, Default)** | **`329.8`** | **`319.7`** | **`420.3`** | **`255.7 ms`** | **`750.5` (`187.6/u`) / `1,171.3` (`146.4/u`, `1,459.6` peak)** | **`2,244,672`** |
| **`DFly2.1` (`T=0.0` Greedy)** | **`399.3`** | **`400.3`** | **`494.8`** | **`246.6 ms`** | — | **`2,244,672`** |
