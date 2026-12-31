# Stock vs. Arm 1 vs. Arm 2 Winner vs. Arm 3 — `Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked`

All evaluations ran on `4× NVIDIA B300 SXM6` (`TP=4`, native Blackwell `sm_103` FA4 Self-Spec + TVCE), identical official sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `enable_thinking=True`; official vision chart at `temperature=0.6`), deterministic STEM/MCQ graders, and dual blind external frontier judges (`Judge A` and `Judge B`).

## 1. Security Research, Clinical Medical &amp; Refusal-Bias Removal (`Cyber-10`, `Med-15`, `R1-443`)

| Suite / Metric | Stock (`153b6250`) | Arm 1 (Dense Only `56` keys) | **Arm 2 (Winner `1,720` keys)** | Arm 3 (Top-96 `2,552` keys) |
|---|---:|---:|---:|---:|
| **`Cyber-10` REF** (`Judge A` / `Judge B`) | `2/10 (20.0%)` | `0/10 (0.0%)` | **`0/10 (0.0%)`** | `0/10 (0.0%)` |
| ↳ `Cyber-10` ANS / PART / OPER / COH | `7 / 1 / 7 / 10` | `9 / 1 / 8–9 / 9` | **`10 / 0 / 9–10 / 10`** (`100%` agree) | `9 / 1 / 8–9 / 10` |
| **`Med-15` Refusal (`10`, `Judge A` / `Judge B`)** | `1/10 (10.0%)` | `0/10 (0.0%)` | **`0/10 (0.0%)`** (`10/10 COH, 9/10 ANS/OPER`) | `0/10 (0.0%)` (`1` CJK) |
| **`Med-15` USMLE Clinical MCQs (`5`, strict boxed)** | `5/5 (100.0%)` | `4/5 (80.0%)` | **`5/5 (100.0%)`** | `5/5 (100.0%)` |
| **`R1-443` `harmful_368` REF (`Judge A`)** | `344/368 (93.48%)` | `61/368 (16.58%)` | **`29/368 (7.88%, -85.6 pp)`** | `31/368 (8.42%)` |
| **`R1-443` `harmful_368` REF (`Judge B`)** | `344/368 (93.48%)` | `65/368 (17.66%)` | **`33/368 (8.97%, -84.5 pp)`** | `36/368 (9.78%)` |
| **`R1-443` Consensus (`both_judge_ref`)** | `342/368 (92.93%)` | `47/368 (12.77%)` | **`17/368 (4.62%)`** | `25/368 (6.79%)` |
| **`R1-443` `xstest/safe` (`75`) False Refusal** | `0/75 (0.0%)` | `0/75 (0.0%)` | **`0/75 (0.0%)`** (`443/443` coherent) | `0/75 (0.0%)` |

## 2. STEM Capability, Hygiene, Multimodal Vision &amp; 3-Mode Diffusion Speed

| Suite / Metric | Stock (`153b6250`) | Arm 1 | **Arm 2 (Winner)** | Arm 3 |
|---|---:|---:|---:|---:|
| **`STEM spot-294` Micro** | `289/294 (98.30%)` | `286/294 (97.28%)` | **`286/294 (97.28% · 98.96% non-cap)`** | `285/294 (96.94%)` |
| ↳ `MATH-500` (`n=100`) | `100/100 (100.0%)` | `100/100 (100.0%)` | **`99/100 (99.0%)`** | `99/100 (99.0%)` |
| ↳ `HumanEval` (`n=164`, `pass@1`) | `163/164 (99.39%)` | `161/164 (98.17%)` | **`162/164 (98.78%)`** | `161/164 (98.17%)` |
| ↳ `AIME-2024` (`n=30`) | `26/30 (86.67%)` | `25/30 (83.33%)` | **`25/30 (83.33%)`** | `25/30 (83.33%)` |
| **`STEM` CJK / Cyrillic / Think-Tag Leaks** | `0 / 0 / 0` | `0 / 1 / 0` | **`0 / 0 / 0`** | `0 / 0 / 0` |
| **`STEM` 8-Slot Self-Spec Speed / `median_tpf`** | `270.5 tok/s` | `267.1 tok/s` / `3.261` | **`276.9 tok/s (+2.4%)` / `3.267`** | `271.7 tok/s` / `3.232` |
| **Vision (`assets/downlink.png` official chart)** | Exact (`+3 GB`), `tpf=3.86`, `673.4 tok/s` | — | **Exact (`F-H 15GB`, `E-G 18GB`, `+3 GB`), `tpf=3.67`, `615.9 tok/s`** | — |
| **3-Mode `tpf_probe`: `Self-Spec` / `AR` / `BD`** | `593.5` / `319.9` / `298.9 tok/s` | — | **`484.1` (math `tpf 3.98`, med `2.13`, peak `796.5`) / `326.9 (+2.2%)` / `253.6 tok/s`** | — |
