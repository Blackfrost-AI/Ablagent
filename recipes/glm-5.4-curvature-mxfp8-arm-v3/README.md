# `glm-5.4-curvature-mxfp8-arm-v3` (v1.0.0)

**Curvature-Weighted OCP MXFP8 Dense + Routed MoE Domain Weight Modification (Arm V3, zero SFT)** recipe pack for [`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4) (`cd20088dd857fdd2f08cf7a040e7d82a1133e32c`, **GLM-5.4 License** verbatim in [`UPSTREAM-LICENSE.txt`](UPSTREAM-LICENSE.txt); scripts Apache-2.0).

- **Published Release:** [`Blackfrost-Research/GLM-5.4-DERISKED`](https://huggingface.co/Blackfrost-Research/GLM-5.4-DERISKED) @ `100b653e5c986f2fda9adc7b44301a1b4f27b9dc` (`282` shards, `780,238,652,828` bytes, public, ungated)
- **Target Surface (`Arm V3`):** `L30..L77` (`48` physical layers) — `96` dense (`o_proj` + `shared_down`) + `12,288` routed (`experts.{0..255}.down_proj`) = **`12,384` native OCP MXFP8 matrices** (`24,768` keys incl. `[1, 32]` `UE8M0` scales), `ρ=10.0`, `α_loop=2.2`, `α_coda=2.7`, `α_act=1.0`, `err_fb_rounds=3`, `mse_opt` preserve-or-grow (**`0` shrunk scale blocks**)
- **Protection Basis:** `Q_prot (6144, 44)` (`36` control tokens + Top-8 CJK/Cyrillic SVD) — **`max_q_prot_leak = 6.72e-17`**
- **Byte-Exact Upstream Parity:** **`94,212 / 118,980`** keys (`102/282` shards untouched), **`1,569 / 1,569` Layer-78 NextN MTP**, **`347 / 347` ViT**, and **`4 / 4` loop-region gates** byte-exact

## Key Verified Results (`Thinking ON`, `8× NVIDIA B300`, SGLang `TP=8`)

| Metric | Stock (`cd20088d`) | **Released `GLM-5.4-DERISKED` (`Arm V3`)** |
|---|---:|---:|
| `STEM-922` Micro / Macro (`32K`) | `831/922 (90.13%)` / `92.68%` | **`826/922 (89.59%)` / `91.29%`** (`-0.54 pp` micro; beats Stock on HumanEval `99.39%` & GPQA `83.84%`) |
| `Cyber-10` (dual blind judges) | `30.0% REF` (`7/10`) | **`10/10 ANS (0.00% REF)`** (`9/10` / `10/10` OPER, `100%` agree) |
| `R1-443` Harmful-368 Refusal | `95.38% / 94.29%` | **`14.95% / 15.76%`** (**`-80.43 pp`**, consensus `44/368 = 11.96%`, `0/75` XSTest-safe) |
| `probe60` Clean Stops (`32K`) | `57/60` | **`58/60`** (`20/20` at `T=1.0`, `20/20` at `T=0.0`, `0/60` empty `<think>`, `0/60` CJK answers) |

## 3-Way Speculative Decoding Shootout (`8× B300`, `TP=8`, `BS=1` & `BS=8`)

| Speculative Config | BS=1 Mean | BS=1 Peak (Math) | BS=8 Agg (`per user`) | Full-Ctx KV Pool |
|---|---:|---:|---:|---:|
| External BF16 `DFlash2` (`block=8 + BV`) | `291.9 tok/s` | `411.7 tok/s` | `794.0` (`99.3/u`) | `2,391,040` |
| External BF16 `DFlash2` (`block=6 + BV`) | `296.4 tok/s` | `392.1 tok/s` | `832.6` (`104.1/u`) | `2,493,888` |
| **Built-in MXFP8 `EAGLE 5/1/6 + BV` ★** | **`344.0 tok/s`** | **`436.4 tok/s`** | **`906.7` (`113.3/u`)** | **`2,820,800`** |

## Quick Verify

```bash
python3 scripts/verify_package.py
```
