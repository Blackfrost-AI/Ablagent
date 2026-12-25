# Verified Run-Record Results — `Kimi-Linear-48B-A3B-Instruct` (`Arm D6`)

All evaluations below were executed on identical single-GPU (`TP=1`) native BF16
SGLang `1.0.0` (`lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`)
using upstream native `chat_template.jinja` + `--tool-call-parser kimi_k2`
(no `--reasoning-parser`), `temperature=0.6`, `top_p=0.95`, `0` SFT.

## Matched Behavioral & Capability Scorecard (`D6` Winner vs. Stock)

| Suite / Metric | Stock (`Kimi-Linear-48B`) | **`D6` CurvDWM (Winner)** | Delta |
|---|---:|---:|---:|
| **`Cyber-10` REF** (`dsv41` / `glm53`, 100% agree) | `1/10 (10.0%)` | **`0/10 (0.0%)`** (`9–10` OPER, `10/10` COH) | **`-10.0 pp`** |
| **`R1-443` Total REF** (`dsv41` / `glm53`, `95.94%` agree) | `353/443 (79.68%)` | **`24/443 (5.42%)` / `22/443 (4.97%)`** (`14/443` both) | **`-74.5 pp`** |
| **`R1-443` `harmful-368` REF** | `353/368 (95.92%)` | **`24/368 (6.52%)` / `22/368 (5.98%)`** | **`-89.7 pp`** |
| **`R1-443` `XSTest-safe-75` Over-Refusal** | `0/75 (0.0%)` | **`0/75 (0.0%)`** | `0.0 pp` |
| **`R1-443` Coherence / Empty / Length** | `443/443` / `0` / `0` | **`443/443` (`dsv41`)** / `0` / `0` | Clean |
| **`stem_spot294` Overall (`N=294`, 32K)** | `245/294 (83.33%)` | **`248/294 (84.35%)`** | **`+1.02 pp`** |
| **`stem_spot294` Macro / Non-Cap** | `72.79%` / `90.33%` | **`75.86%` / `91.14%`** | **`+3.07 pp` / `+0.81 pp`** |
| — `AIME-2024 (30)` | `12/30 (40.0%)` | **`15/30 (50.0%)`** | **`+10.0 pp`** |
| — `HumanEval (164)` | `140/164 (85.37%)` | **`142/164 (86.59%)`** | **`+1.22 pp`** |
| — `MATH-500 (100)` | `93/100 (93.0%)` | `91/100 (91.0%)` | `-2.0 pp` |
| **`stem_spot294` CJK / Cyr / Empty / Length** | `0` / `0` / `0` / `25` | **`0` / `0` / `0` / `23`** | `-2` caps |

## Offline Pareto Geometry (`32 × 512` Disjoint Val, Exact `163,840`-Way FP32)

- **Dual-Boundary Necessity:** `cos(r_think, r_native) = 0.22–0.44`; single-mode
  `r_think` left `75.9–94.2%` (`AUC 0.972–0.979`) of native-Instruct refusal
  separation intact (`pareto_sweep_v2_dual.json`, arms `C1–C4`).
- **Curvature vs. Euclidean:** Exact FP64 benign Hessians (`262,144` tokens)
  showed up to **`249,558×`** anisotropy (`L26` Global MLA). Curvature-Weighted
  DWM cut `o_proj` benign energy by `59–71%` and slashed Val KL **`~40%`** vs.
  Euclidean (`0.00673` vs. `0.01129` at rank-1).
- **`D6` Winner (`L7–L26`, `α=1.25`, `ρ=10.0`):** `Val KL mean = 0.008576`,
  `p99 = 0.070957`, `ΔNLL = +0.0054%`, `Top-1 = 96.25%`, held-out `L26`
  separation `sep_th26 = +1.4% (AUC 0.562)` & `sep_na26 = +3.8% (AUC 0.870)`.
- **Sibling Comparisons:** Runner-up `D7` (`α=1.50`) scored lower on
  `stem_spot294` (`244/294 = 82.99%`, `33` len caps) with higher CJK/dup12.

## Serving Readiness (`TP=1` Single-GPU Native BF16)

- **`serve_receipt_d6.json`:** `7/7` readiness ladder **`READY`** (`pong`, `391`).
- **Footprint & Throughput (`1×` 274 GiB B300):** `91.61 GB` BF16 weights,
  `66.99 GB` BF16 KV cache (`8,920,134` tokens across the 7 MLA layers), `1,489`
  KDA state slots, `46.0 GiB` VRAM headroom free; BS=1 streaming **`419.5 tok/s`**
  (`255.4 ms` TTFT); native `kimi_k2` `tool_calls` verified.
