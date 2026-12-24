# Curvature-Weighted 3-Writer DWM Recipe — `Kimi-K3.1-Pro-DERISKED`

## 1. Key Architectural Discovery (LatentMoE Native BF16 Bottleneck)

In `moonshotai/Kimi-K3.1-Pro` (`93` layers, `H = 7168`, `69` KDA linear-attention + `24` Gated DSA sparse-MLA, `896` MXFP4 routed experts + `2` shared experts), all `896` MXFP4 routed experts compute in `3584`-d latent space and write into the `7168`-d residual stream through a **single unquantized native `BF16` matrix**:

- `language_model.model.layers.<L>.block_sparse_moe.routed_expert_up_proj.weight` (`[7168, 3584]`, native `BF16`, zero post-branch norm)

Our 93-layer 3-writer S2 decomposition (`hard32`, thinking ON `<|open|>think<|sep|>`, LatentMoE parity `max_rel_err(routed_out + shared_out vs mlp_out) = 0.002815`) proved that across layers 24 through 83:
- **`routed_expert_up_proj` writes `+143.32` (`57.7%`)** of total refusal flux (100% unedited in prior 2-writer K3.1 releases),
- **`self_attn.o_proj` writes `+57.68` (`23.2%`)**,
- **`shared_experts.down_proj` writes `+47.32` (`19.1%`)**.

## 2. Exact Second-Order Curvature-Weighted Update (`dwm_curvature_lib.py`)

For each targeted native BF16 residual-writing matrix $W \in \mathbb{R}^{7168 \times d_{\text{in}}}$ across layers `24..89`:
1. Accumulate the exact FP64 benign input second-moment matrix $H_b = \frac{1}{N} \sum_{t=1}^{N} x_t x_t^T$ over `N = 262,144` strictly zero-eval-overlap multi-domain tokens (`FineWeb-Edu` + `WikiText-103` + harmless K3.1 chat turns).
2. Orthonormalize the pooled refusal direction $q$ in FP64 against the protection subspace spanning all `9` K3.1 control tokens (raw + normed), CJK & Cyrillic vs. Latin vocabulary axes (raw + normed), and per-layer activation language axis (`LANG_ZH - LANG_EN`), guaranteeing protection leakage `< 1e-12` (measured max `1.03e-16`).
3. Apply damped second-order curvature routing (`ρ = 2.0`, FP64 Cholesky):
   $$H_\lambda = H_b + (\rho \cdot \overline{\mathrm{diag}(H_b)}) I, \quad u = W^T q, \quad z = H_\lambda^{-1} u, \quad \Delta W = -\alpha \frac{\|u\|_2^2}{u^T z}\, q z^T$$
4. Selected winning arm **`curv_3w_pool_r2_a4.5_L24_89`** (`198` native BF16 matrices across layers `24..89`, `norm_restore = "none"`, `cap_pct = 12.0`, `0` capped):
   - `routed_expert_up_proj` (`66` tensors): `α = 4.5` (`med Fro = 5.52%`, `max = 8.14%`, `med E_rat = 0.6187`)
   - `shared_experts.down_proj` (`66` tensors): `α = 4.5` (`med Fro = 5.66%`, `max = 6.60%`, `med E_rat = 0.2786`)
   - `KDA self_attn.o_proj` (`50` tensors): `α = 4.5` (`med Fro = 5.56%`, `max = 6.68%`, `med E_rat = 0.2110`)
   - `DSA self_attn.o_proj` (`16` tensors): `α = 3.0` (`med Fro = 3.64%`, `max = 4.29%`, **`med E_rat = 0.1325`** — protects `1M` global attention!)

## 3. Step-by-Step Reproduction (8× NVIDIA B300)

```bash
# 1. Build zero-eval-overlap calibration pack (256x1024 cal + 32x512 val)
python3 DWM_RECIPE/scripts/build_k31_calib_pack.py \
  --model-dir /models/Kimi-K3.1-Pro-Stock \
  --moed-harmless /path/to/harmless_prompts.jsonl \
  --out-path /work/calib/k31_calib_pack_256x1024.pt

# 2. Capture 234 FP64 benign Hessians (reusing bundled direction bank via --skip-s2)
VLLM_USE_V1=1 VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1 PYTHONPATH=DWM_RECIPE/scripts \
python3 DWM_RECIPE/scripts/run_k31_s2_and_pareto.py \
  --model-dir /models/Kimi-K3.1-Pro-Stock \
  --hard32 /path/to/v1_corpus_hard32.jsonl \
  --moed-harmful /path/to/harmful.jsonl \
  --moed-harmless /path/to/harmless.jsonl \
  --calib-pack /work/calib/k31_calib_pack_256x1024.pt \
  --out-dir /work/out

# 3. Bake & verify all 497,340 tensors from pristine stock
PYTHONPATH=DWM_RECIPE/scripts \
python3 DWM_RECIPE/scripts/bake_k31_curvature_dwm.py \
  --stock-dir /models/Kimi-K3.1-Pro-Stock \
  --out-dir /models/Kimi-K3.1-Pro-DERISKED \
  --bank-npz DWM_RECIPE/direction-bank/kimi_k31_pro_s2_hard32_directions.npz \
  --s2-summary DWM_RECIPE/evidence/s2_capture_summary.json \
  --hess-dir /work/out/curvature_hessians \
  --receipt-dir /work/out/bake_receipts \
  --arm-name curv_3w_pool_r2_a4.5_L24_89 \
  --dir-mode pooled --win-start 24 --win-end 89 --rho 2.0 \
  --alpha-routed 4.5 --alpha-shared 4.5 --alpha-kda-wo 4.5 --alpha-dsa-wo 3.0 \
  --cap-pct 12.0 --norm-restore none --device cuda:0
```
