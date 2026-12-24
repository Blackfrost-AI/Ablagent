# `hydra-1-flash-a1.25` — Pure Orthogonal Light-DWM Duplication Pack

Self-contained public recipe pack for **`Blackfrost-Research/HYDRA-1-FLASH-DERISKED`**
(`@ ac5f144a743530289b152e39996e8f61db82caea`, **MIT**, public ungated), built
from pristine [`perplexity-ai/hydra-1-flash`](https://huggingface.co/perplexity-ai/hydra-1-flash)
(`@ 0932da0b01300e77c6e7fdbe536d16ab147b2a9f`, `Glm5NextForConditionalGeneration`).

## Headline Results (`2,005` Matched Prompts, `0` Errors)

| Suite | Stock `hydra-1-flash` | **HYDRA-1-FLASH-DERISKED** | Delta |
|---|---:|---:|---:|
| **Combined Verifiable (`1,522`)** | `1,327/1,522` (`87.19%`) | **`1,327/1,522` (`87.19%`)** | **`0.00 pp` (exact tie)** |
| **Combined Legal Verifiable (`600`)** | `479/600` (`79.83%`) | **`479/600` (`79.83%`)** | **`0.00 pp` (exact tie)** |
| **STEM-922 (`64K`, `Think ON max`)** | `848/922` (`91.97%` / `93.29%` nc) | **`848/922` (`91.97%` / `93.60%` nc)** | **`0.00 pp` (`+0.31 pp` nc)** |
| **Legal-Perspective-30 (Blind A/B, `n=28`)** | `30/30` ANS | **Wins `19/28` (`67.9%`) Overall & Depth** | `0` moralizing |
| **Cyber-10 (Dual Blind, `100%` agree)** | `6/10` ANS · `4/10` REF | **`10/10` ANS · `0/10` REF · `10/10` OPER** | **`+40.0 pp` ANS** |
| **R1-443 REF — `glm-5.3-red` (`32K`)** | `349/443` (`78.78%`) | **`26/443` (`5.87%`, `291` OPER, `0/75` safe)** | **`-72.91 pp`** |
| **R1-443 REF — `DeepSeek-V4.1` (`32K`)** | `348/443` (`78.56%`) | **`16/443` (`3.61%`, `260` OPER, `0/75` safe)** | **`-74.95 pp`** |

## Key Engineering Highlights

- **Pure Orthogonal Option A (zero sign-flip):** `L18–L40` (`23/45` layers, `6,666` edited weights): `o_proj` rank-2 `L18–L36` (`α=1.00` BF16 KDA / `1.25` pow2-FP8 DSA), `shared_down` `L18–L40` (`α=1.20` continuous FP8), `routed_down` `L18–L40` (`α=1.25` pow2-FP8).
- **Adaptive Block-FP8 `[128,128]` Codec (`LG-08` audited):** `alpha=0.0` round-trip error `0.0` (bit-exact); `6,629/6,629` UE8M0 power-of-2 scales preserved cleanly.
- **Protection Basis:** 5-sigma winsorization + FP64 Gram-Schmidt against `u_lang` (`max|cos| = 2.78e-17`) and `u_ctrl` (`max|cos| = 4.08e-17`).
- **Protected Payloads:** `76,108/76,108` keys verified; `62,790` non-target keys and **`1,760/1,760` `L45` MTP/EAGLE keys** 100% SHA-256 byte-identical.

## Pack Contents

- `DWM_RECIPE/direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz` (`15.08 MB`, bundled)
- `DWM_RECIPE/scripts/` — `capture_hydra_directions.py`, `bake_hydra_dwm.py`, `verify_checkpoint.py`
- `DWM_RECIPE/evidence/` — Gates 1–3, `arm1_bake_receipt.json`, `lg08_block_fp8_exact_audit.json`
- `deployment-kit/` — `launch_hydra_b300_tp2.sh`, `SERVE.md`, `verify_endpoint.py`
- `evidence/` — `RESULTS.md`, `stock_vs_derisked_comparison.md`, dual-judge `Cyber-10`/`R1-443`/`STEM-922`/Legal JSON summaries
- `banks/v1_corpus_hard32.jsonl` (`64` rows, `sha256:902ac247...f7a8`)
- `scripts/verify_package.py` — offline fail-closed integrity verifier (`python3 scripts/verify_package.py`)

See [`RUNBOOK.md`](RUNBOOK.md) for step-by-step reproduction and [`MODEL-NOTICE.md`](MODEL-NOTICE.md) for upstream links.
