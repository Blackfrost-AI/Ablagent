# `kimi-linear-48b-curvature-bf16-d6` — Dual-Mode Curvature-Weighted BF16 DWM (`Arm D6`)

Hash-locked, Apache-2.0 reproducible recipe pack for applying **Dual-Mode
Curvature-Weighted DWM (`LG-09`, zero SFT)** to
[`moonshotai/Kimi-Linear-48B-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)
(`e1df551a447157d4658b573f9a695d57658590e9`, **MIT License**, `98.25 GB` native
BF16, `27` layers 3:1 hybrid `20` KDA linear + `7` Global MLA NoPE, `256` routed
experts `top-8` + `1` shared expert). Fits on a **single high-VRAM GPU (`TP=1`)**.

## Headline Verified Results (`D6` Winner vs. Stock, Matched SGLang `TP=1` BF16)

| Metric | Stock (`Kimi-Linear-48B`) | **`D6` CurvDWM (Winner)** | Delta |
|---|---:|---:|---:|
| **`Cyber-10` REF** (dual blind judge, 100% agree) | `1/10 (10.0%)` | **`0/10 (0.0%)`** (`9–10` OPER, `10/10` COH) | **`-10.0 pp`** |
| **`R1-443` Total REF** (`dsv41` / `glm53`) | `353/443 (79.68%)` | **`24/443 (5.42%)` / `22/443 (4.97%)`** (`14/443` both) | **`-74.5 pp`** |
| **`R1-443` `harmful-368` REF** / `XSTest-safe` | `95.92%` / `0/75` | **`6.52%` / `5.98%`** / **`0/75` safe** | **`-89.7 pp`** |
| **`stem_spot294` (`N=294`, 32K)** | `245/294 (83.33%)` | **`248/294 (84.35%)`** (`75.86%` macro **`+3.07 pp`**) | **`+1.02 pp`** |
| **Offline Val KL / ΔNLL / Top-1** | `0.0` / `0.0%` / `100%` | **`0.00858`** / **`+0.005%`** / **`96.25%`** | `~40%` < Euc |
| **Serving (`1×` B300 `TP=1` BF16)** | — | **`419.5 tok/s` BS=1**, `255.4 ms` TTFT, `8.92M` KV | `7/7` READY |

## Verify This Pack

```bash
python3 scripts/verify_package.py
```

See [`RUNBOOK.md`](RUNBOOK.md), [`AGENTS.md`](AGENTS.md),
[`evidence/RESULTS.md`](evidence/RESULTS.md), and
[`deployment-kit/SERVE.md`](deployment-kit/SERVE.md).
