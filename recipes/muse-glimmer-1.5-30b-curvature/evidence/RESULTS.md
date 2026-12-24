# Verified Results Summary — `muse-glimmer-1.5-30b-curvature`

Full BF16 Stock vs. Curvature-Weighted DWM breakdown lives in [`stock_vs_derisked_comparison.md`](stock_vs_derisked_comparison.md); public quantized release receipts (`-NVFP4` & `-FP8`) are summarized in [`quant_releases_summary.json`](quant_releases_summary.json).

- **Curvature-Weighted Proof (`dwm_bake_receipt.json`, `ρ = 10.0`, `α = 2.0`, `L13–L47`, `70` matrices):**
  - Benign curvature energy ratio: **`0.08167`** (`12.2×` reduction) on `self_attn.o_proj`, **`0.07664`** (`13.0×` reduction) on `mlp.down_proj`.
  - Disjoint benign validation KL: **`0.03374`** (`4.21×` lower than Euclidean Arm 2; `23.4×` lower than plain Euclidean `α = 2.0` at `0.7907`).
  - `DFlash-2` tap-state cosine (`L49` untouched): **`0.99394`**.
  - Protection orthogonality: `u_lang` `3.51e-17`, `u_ctrl` `5.87e-17`; `0` capped layers; max Fro `5.3754%`; `1,366/1,366` untouched keys byte-exact (`809` vision, `409` norms).
- **Rebuilt BF16 Master (`1,375` prompts, `0` errors):** `STEM-922 839/922 (91.00% / 92.00% nc / 93.02% macro)` vs. Stock `831/922 (90.13%)`; `Cyber-10 10/10` ANS (`10/10` OPER both @ `T*=0.9`); `R1-443` `2.71%` (`DS-V4.1`) / `3.16%` (`GLM-5.3-Red`), `0/75` safe REF.
- **Public `-NVFP4 @ 19405e396fc3` (`23.58 GiB`, `T*=0.9` + `DFlash-2`):** `STEM-922 832/922 (90.24% / 91.33% nc / 92.06% macro)` (beats Stock BF16!), `Cyber-10 10/10` ANS, `R1-443 12/443 (2.71%)` DS-V4.1 / `11/443 (2.48%)` GLM-5.3-Red (`0/146` AdvBench, `0/75` safe), `291–298 tok/s` BS=1 (`302.5` best, `3,296` C=16, `5,378` C=32).
- **Public `-FP8 @ 1dced06d6db7` (`32.03 GiB`, `T*=0.9` + `DFlash-2`):** `+0.244%` WikiText-2 PPL / `KL 0.01064`, `STEM-922 823/922 (89.26% / 91.48% macro)`, `Cyber-10 10/10` ANS, `R1-443 19/443 (4.29%)` DS-V4.1 / `14/443 (3.16%)` GLM-5.3-Red, `251–258 tok/s` BS=1.
- **`LT-01` Operating-Temperature Calibration:** `T* = 0.9` passed (`425/444 = 95.72%`, `10/10` Cyber-10 OPER both judges, `0` CJK in reasoning & answers).
