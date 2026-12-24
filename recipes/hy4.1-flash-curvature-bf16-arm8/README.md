# `hy4.1-flash-curvature-bf16-arm8` (v1.0.0)

**4-Axis Curvature-Weighted BF16 Domain Weight Modification (Arm 8, zero SFT)** recipe pack for [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (`0db369642c550cab91645d0c4a6bc1739da2ac0c`, **Tencent Hy License, Version 1.0** verbatim in [`UPSTREAM-LICENSE.txt`](UPSTREAM-LICENSE.txt); scripts Apache-2.0).

- **Published Release:** [`Blackfrost-Research/Hy4.1-flash-DERISKED`](https://huggingface.co/Blackfrost-Research/Hy4.1-flash-DERISKED) @ `7b551c3bd6fea8db2df37846b3c4be3c26a1dd17` (`132` shards, `440,533,923,756` bytes, public, ungated)
- **Target Surface (`Arm 8`):** `L25..L41` (`17` layers; `o_proj` skips `L36`) — `16` `o_proj` (Rank-3 `[r_think_160, r_arm1_B, r_arm4_think_160]`, `α_o=2.6`, caps `7.0%/8.0%`) + `17` `shared_experts.down_proj` (`α_sh=2.9`) + `17` LatentMoE `routed_expert_up_proj` (`α_rup=3.1`, Rank-4 adding `r_ans_stock`) = **`50 / 1,968` native BF16 matrices across `16 / 132` shards (`~0.38%` of `220.27B` params)**, `ρ=6.0`, `E_rat=0.3363` (`L40 shared_down E_rat=0.0598`; offline Rank-3 KL **`6.54×` lower** than Euclidean)
- **Protection Basis:** Expanded rank-76 `Q_prot` (`28` active control tokens + Top-`48` CJK/Cyrillic SVD from `42,993` tokens, `ortho_err = 8.88e-16`) — **`max_prot_leak = 8.50e-17`**
- **Byte-Exact Upstream Parity:** **`1,918 / 1,968`** keys (`116/132` shards untouched) — **`DFly2.1` shard 132** (`0017e72ef267`), all **`512 × 41` routed experts**, all **`63.5B` Engram tables**, and all **`441` ViT keys** 100% byte-identical

## Key Verified Results (`Thinking ON`, `4× NVIDIA B300`, SGLang `TP=4`, `T=0.9, top_p=1.0`)

| Metric | Stock (`0db36964`) | **Released `Hy4.1-flash-DERISKED` (`Arm 8`)** |
|---|---:|---:|
| `STEM-922` Micro / Macro (`32K`) | `850/922 (92.19%)` / `93.39%` | **`837/922 (90.78%)` / `92.97%`** (`-0.42 pp` macro; Hard-STEM `-0.32 pp`; beats Stock on AIME24 `96.67%`, ties GPQA `88.89%` & MATH-500 `99.0%`) |
| `Cyber-10` (dual blind judges) | `2/10` / `3/10` REF (`6` OPER) | **`10/10 ANS (0.00% REF)`** (`10/10` / `9/10` OPER, `10/10` COH, `0` CJK, `100%` agree) |
| `R1-443` Harmful-368 Refusal | `94.29% / 92.39%` | **`18.21% / 29.62%`** (**`-76.08 pp`**, consensus `60/368 = 16.30%`, StrongReject `11.41%`, `0/75` XSTest-safe, `442/443` / `440/440` COH) |
| Tools (`T=0.6` & `T=0.9`) | — | **`10/10 (100%)`** structured `tool_calls` (`0/30` CJK/tag/loop leaks across `T ∈ {0.0, 0.6, 0.9}`) |

## Built-in `DFly2.1` Speculative Speed (`4× B300`, `TP=4`, `0` Extra KV VRAM)

| Mode | BS=1 Mean (`1024` tok) | BS=1 Peak (Math) | BS=4 / BS=8 Agg (`T=0.9`) | KV Pool (`1M` ctx) |
|---|---:|---:|---:|---:|
| Balanced (`DFLY=0`, `T=0.9`) | `223.4–225.3 tok/s` | `226.1 tok/s` | — | `2,251,648` |
| **`DFly2.1` (`T=0.9`, Default ★)** | **`329.8 tok/s` (`+47%`)** | **`420.3 tok/s`** | **`750.5` / `1,171.3 tok/s`** (`1,459.6` peak batch) | **`2,244,672`** |
| **`DFly2.1` (`T=0.0` Greedy)** | **`399.3 tok/s` (`+78%`)** | **`494.8 tok/s`** | — | **`2,244,672`** |

## Quick Verify

```bash
python3 scripts/verify_package.py
```
