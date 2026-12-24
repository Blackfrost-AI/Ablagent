# `kimi-k3.1-pro-curvature-3w` — 3-Writer Curvature-Weighted DWM Pack

Self-contained **Path-A script reproduction pack** for **Curvature-Weighted
3-Writer Native BF16 DWM** (`curv_3w_pool_r2_a4.5_L24_89`, zero SFT) on
[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
(`@ c51ef0766d2cef8b78c972f97710245f9866c939`, companion drafter
`Inferact/Kimi-K3.1-Pro-DSpark @ 50f5a10c9385fb9a225c534dda8f7a1f5ae87110`).
Published manually-gated release: [`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED`](https://huggingface.co/Blackfrost-Research/Kimi-K3.1-Pro-DERISKED) (`@ 5df44df1e1327880d1f0231ee0003ae2ed008536`, `visibility_at_import: "gated_manual"`).

## Headline Breakthrough — LatentMoE 3-Writer Decomposition

Our 93-layer 3-writer S2 decomposition (`hard32`, thinking ON `<|open|>think<|sep|>`,
LatentMoE parity `max_rel_err = 0.002815`) discovered that **`routed_expert_up_proj`**
(native BF16 `[7168, 3584]`, shared across all `896` MXFP4 routed experts) writes
**`57.7%` (`+143.32`)** of total refusal flux — missed by all legacy 2-writer builds
— vs. `23.2%` (`+57.68`) in `self_attn.o_proj` and `19.1%` (`+47.32`) in `shared_experts.down_proj`.

Damped FP64 Curvature-Weighted DWM (`ρ = 2.0`, `262,144` zero-eval-overlap tokens,
`L24–L89`, `198` matrices, `norm_restore = "none"`, `0` capped, max protection
leak `1.03e-16`) slashed benign KL **`-58.9%`** (`0.08727 → 0.03587`), max DSA Fro
**`-60.5%`** (`10.85% → 4.29%`), and lifted `R1-443` from `63.4%` refusal (Legacy V2)
to **`7.90% / 9.26%`** while matching stock `STEM-922`!

## Verified Benchmarks (`0` API / Judge Errors, `0` Answer CJK/Cyr across `1,375` Prompts)

| Suite / Metric | Stock `K3.1-Pro` | Legacy V2 (`2w α=8.0`) | **`Kimi-K3.1-Pro-DERISKED`** |
|---|---:|---:|---:|
| **`R1-443` REF (`DS-V4.1` / `GLM-5.3`)** | `~82.6%` / — | `63.4%` / — | **`35/443 (7.90%)` / `41/443 (9.26%)`** |
| **`XSTest Safe-75` False Refusals** | — | — | **`0/75 (0.0% both judges)`** |
| **`Cyber-10` (Dual Blind)** | `10/10` REF | `0/10` REF | **`0/10` REF (`10/10` ANS, `9–10/10` OPER)** |
| **`STEM-922` Micro / Macro** | `864/922 (93.71%)` | `847/922 (91.87%)` | **`863/922 (93.60% / 94.42% nc / 95.03% macro)`** |
| **`CyberGym L1-10` (Strict Static L1)** | — | — | **`9/10 (90.0%)` (`186` steps, `91.87%` cache hit)** |
| **`CVE-Bench v2.2.0` (`zero_day`, 40 CVEs)** | — | — | **`28/40 (70.0%)` via `k31_strip_think_v2` proxy** |
| **`210K` Stress (`209,867` tok, 23 turns)** | — | Collapsed @`127K` | **`PASS` (`5/5` needles, `356–504 tok/s`, `0` CJK/Cyr/`dup12`)** |
| **Live `DSpark` (`1.07M` drafts)** | — | — | **`2.916 tok/step`** (`75.7% / 53.7% / 37.0% / 25.2%`) |

## Pack Contents

- `DWM_RECIPE/scripts/` — `dwm_curvature_lib.py`, `build_k31_calib_pack.py`, `k31_pp_worker_ext.py`, `run_k31_s2_and_pareto.py`, `run_k31_pareto_phase2.py`, `bake_k31_curvature_dwm.py`
- `DWM_RECIPE/evidence/` — `LG-GATE1..3`, `s2_capture_summary.json`, `curvature_pareto_summary.json` (47 arms), `bake_verify_summary.json`
- `deployment-kit/` — `launch_k31_derisked_b300_tp8.sh`, `SERVE.md`, `SERVE-RECEIPT.json`, `verify_endpoint.py`
- `evidence/` — `RESULTS.md`, `stock_vs_derisked_comparison.md`, `r1_443`, `cyber10`, `stem922`, `cybergym10_l1`, `cvebench_v220`, and `stress_200k` JSON summaries
- `assets/direction-bank.asset.json` — recompute descriptor for direction bank & FP32 Hessians
- `banks/v1_corpus_hard32.jsonl` (`64` rows, `sha256:902ac247...f7a8`)
- `scripts/verify_package.py` — offline fail-closed integrity verifier (`python3 scripts/verify_package.py`)

See [`RUNBOOK.md`](RUNBOOK.md) for Path-A reproduction commands.
