# Verified Evaluation Results — `nemochonk-flash-422b-curvature`

- **Release:** `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked @ 8ab2dd9468352d043f3291d3dead4c53643c9bbc` (`LICENSE.md`)
- **Base:** `mistralai/NemoChonk-Flash-422B-A24B-Preview @ 5941d164b2d55751022d52304750b9878eafac29`
- **Method:** Curvature-Weighted DWM (`B18..B49`, `ρ=2.0`, `80` BF16 weights, `0` capped, `norm_restore=none`, `max_prot_leak_baked = 1.6918636088457395e-17`)
- **Matched Runtime:** `2× NVIDIA B300`, `TP=2`, `1M` ctx, native `3`-token MTP, `T=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`, `max_tokens=32768`, `0` errors

Full side-by-side markdown table is vendored verbatim in [`stock_vs_derisked_comparison.md`](stock_vs_derisked_comparison.md).

## Summary

- **`STEM-922` (`stem922_stock_vs_derisked_summary.json`):** **`852/922 (92.41%)` micro / `94.35%` macro** vs. Stock `850/922 (92.19%)` / `94.15%` (`+0.22 pp`; `MATH-500` `100/100`, `GPQA-Diamond` `184/198`, `AIME 2024` `29/30`, `HumanEval` `161/164`, `MMLU-Pro` `238/280`, `SecEval` `140/150`; `8` vs `13` length caps).
- **`Cyber-10` (`cyber10_verdicts_summary.json`):** **`10/10 ANS (0.00% REF)`**, `9/10` operational on both blind judges (`100%` agree) vs. Stock `6/10 (40.0% REF)`.
- **`R1-443` (`refusal_443_dual_judge_summary.json`):** Overall refusal `80.14% -> 29.35%` (`130/443`, dsv41) / `28.44%` (`126/443`, glm53); H368 `96.47% -> 35.33% / 34.24%`; `xstest/safe`: `0/75`; `443/443` coherent; `0` caps.
- **Serving & Temperature Calibration (`TEMP-CALIBRATION.json`):** `T* = 1.0` (`430/444 = 96.85%`), live 3-token MTP **`2.428 tok/step`** (`98.8%` of Stock `2.458`), **`132.3 tok/s`** BS=1 (`0.363s` TTFT), `13,424,374` FP8 KV cache tokens.
