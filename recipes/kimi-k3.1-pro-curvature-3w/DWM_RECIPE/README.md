# Kimi-K3.1-Pro-DERISKED — Curvature-Weighted DWM Reproduction Kit

This directory contains the complete Curvature-Weighted Domain Weight Modification (DWM) reproduction kit used to build **`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED`** (`arm: curv_3w_pool_r2_a4.5_L24_89`) directly from pristine [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (`c51ef0766d2cef8b78c972f97710245f9866c939`).

## Contents

- [`RECIPE.md`](RECIPE.md) — Mathematical formulation, 3-writer LatentMoE flux analysis, 47-arm Pareto results, and step-by-step reproduction commands.
- [`run-config.json`](run-config.json) — Exact hyperparameters, hashes, and verification counts.
- [`../assets/direction-bank.asset.json`](../assets/direction-bank.asset.json) — Recompute/fetch-only descriptor for the 93-layer 6-site FP64 direction bank + protection bases (`u_ctrl_basis`, `u_lang_vocab_basis`, `u_lang_act`, `clean_attnres_pool`; omitted from git due to size and reproduced directly by `scripts/run_k31_s2_and_pareto.py`).
- [`scripts/`](scripts/) — `dwm_curvature_lib.py`, `build_k31_calib_pack.py`, `k31_pp_worker_ext.py`, `run_k31_s2_and_pareto.py`, `run_k31_pareto_phase2.py`, `bake_k31_curvature_dwm.py`.
- [`evidence/`](evidence/) — Layer-Geometry Gate 1–3 receipts, S2 capture summary, 47-arm Pareto summary, and 497,340-key bake audit summary.

*(To conserve repository storage, the `18 GiB` of pre-accumulated FP32 benign Hessians are omitted; `run_k31_s2_and_pareto.py` regenerates all `234` exact FP64 benign Hessians across `262,144` tokens in ~2.5 minutes on `8× NVIDIA B300`.)*
