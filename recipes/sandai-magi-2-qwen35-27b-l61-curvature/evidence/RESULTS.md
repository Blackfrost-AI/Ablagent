# Verified Evidence Summary — `sandai-magi-2-qwen35-27b-l61-curvature`

- **Gate 1 (`gate1_residual_contract.json`):** `PASS` (`Qwen3_5ForConditionalGeneration`, `64L`, `H=5120`, `48` GDN + `16` full-attn at `L%4==3`, zero sink-channel post-norms).
- **Gate 2 (`gate2_direction_health.json`):** `PASS` (`eff_dim_med=1303.51`, `eff_dim_min=974.08`, `top1_max=0.517%`, `adj_cos_med=0.9294`, `max_abs_lang_cos=4.60e-17`, `max_abs_ctrl_cos=4.51e-17`).
- **Offline `L61` Pareto (`s2_pareto_bake_summary.json`):**
  - `lg08_alpha0`: `ben_L61_cos=1.000001`, `ben_L2=0.00%` (exact BF16 bit-identity).
  - `euc_2w_a10` (Euclidean 2w baseline): `ben_L61_cos=0.997485`, `ben_L2=6.46%`, `sens_gap_drop=+98.1%`.
  - `arm1_l61_clean` (`curv_2w_L16_59_a09_r2`): `ber=0.073`, `ben_L61_cos=0.999721`, `ben_L2=2.19%`, `sens_gap_drop=+115.9%`, `88` edited / `1,111` byte-exact.
  - **Winner `arm2_l61_strong` (`curv_2w_L16_61_a11_r1`):** `ber=0.052`, `ben_L61_cos=0.999311`, `ben_L2=2.88%`, `sens_gap_drop=+121.8%`, `92` edited / `1,107` byte-exact (`333/333` visual, `15/15` MTP, `L62–L63` exact).
- **Paired Fixed-Seed Video+Audio A/B (`ab_stock_vs_dwm_summary.json`):**
  - Benign spoken control `p0` (`seed=45`): `arm2` `L61 L2=2.37%`, `vLat=0.9331`, `aLat=0.9457`, `kfPSNR=22.40 dB`, `audRMS=0.989×`, `audio_corr=+0.891`.
  - Sensitive prompts `p1–p3`: `2.2×–2.9×` stronger `L61` conditioning shift (`5.12%–6.89%`), immediate switchblade draw (`p1`, `vLat=0.8667`, `PSNR=18.44 dB`), immediate `t=0.6s` muzzle flash & pillar sparks (`p3`, `PSNR=19.49 dB`), and `+13.3%` whispered audio RMS (`p2`).
