# Technical Recipe — `Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked` (Arm 2)

## 1. Source Checkpoint &amp; Architecture Contract

| Field | Value |
|---|---|
| **Upstream Base / Revision** | `inclusionAI/LLaDA3.0-Air-Preview` @ `153b6250295304060e8cd0087d092165ed7e0101` (`MIT`) |
| **Architecture** | `LLaDA3MoeVLModelLM` (`text_config.model_type: llada3_moe`, `124B` total / `5.5B` active, native `bfloat16`, `62,683` keys, `24` shards) |
| **Residual Contract (Gate 1)** | `PASS` — pure single-stream Pre-RMSNorm residual (`H=2560`, `42L`, `V=157184`, `hc_count=1`, zero post-branch sink norms) |
| **Hybrid Attention (`5:1`)** | `35` BiKDA linear layers (`attention.o_proj`, `[2560, 4096]`, bidirectional `q/k/v_conv1d_right`) + `7` Gated MLA layers (`L in {5,11,17,23,29,35,41}`, `attention.dense`, `[2560, 4096]`) |
| **MoE Structure** | `L0–1` dense MLP (`6144`); `L2–41` `512` routed experts (top-`8`, `routed_scaling_factor=2.5`, `inter=768`, `61,440` keys) + `1` shared expert (`768`). Late SwiGLU clamps: `L35–41` routed=`4`, `L34–39` shared=`5`, `L40–41` shared=`7` |
| **Protected Diffusion &amp; Vision Heads** | `p_head.{gate_up,norm,score}.weight` (`3` tensors, SolDiff unmask-order prior), `correction_head.*` (`12` tensors, TVCE GRU rescorer — requires byte-exact `model.word_embeddings.weight` &amp; `lm_head.weight` checksums), `model.visual.*` (`329` tensors, 27L `qwen3_moe_vit`) + `linear_proj.*` (`4` tensors) |

## 2. S2 Geometry, Protection Basis &amp; Benign Curvature

1. **Rank-76 FP64 Protection Basis (`Q_prot`, `ortho_err = 6.66e-16`):**
   - `27` exact control/special/mask/vision tokens (`156891..156910` including `mask_token_id=156894`, `eos=156895`, `pad=156892`, `<think>`, `</think>`, `<tool_call>`; `157151..157152` `<role>`/`</role>`; `157157..157161` vision/video tokens) via `lm_head * model.norm`.
   - Top-`32` CJK/Cyrillic vocabulary SVD via `lm_head * model.norm`.
   - Top-`8` right-singular vectors of `p_head.gate_up.weight * p_head.norm.weight` (SolDiff order prior).
   - `correction_head.preview` (`[1, 2560]`) + Top-`8` right-singular vectors of `correction_head.gate.weight` (TVCE GRU rescorer).
2. **Two Refusal Circuits + Masked-Block Alignment:**
   - Prefill AR vs. Masked-Block BD (`[prompt | <mask>×16]`): `cos(pre, bd) = +0.69..+0.81` across `L20–40`.
   - In-`<think>` pivot (`29` matched Stock pairs): distinct circuit (`cos(pre, think) = +0.30..+0.38`, `cos(think, bd) = +0.38..+0.45`).
   - **Gate 2 Catch:** Un-winsorized `r_think_prot` tripped sink-channel health at `L28` (`eff_dim=46.08 < 51.2`); applying `5σ` winsorization **before** FP64 `Q_prot` orthogonalization passed `42/42` layers across all 3 banks (`min_eff_dim >= 701.0`, `max_top1 <= 1.34%`, `max_Qprot_leak <= 8.76e-17`).
3. **FP64 Benign Input-Hessians (`256×1024 = 262,144` zero-overlap tokens):**
   - At `L10–37, α=1.5`: Curvature-Weighted DWM (`ρ=10.0`, `norm_restore="none"`) cut benign curvature energy by **`82.3%`** (`0.177`), cut disjoint Val KL by **`2.27×`** (`0.03062 → 0.01350`), raised Top-1 match (`92.49% → 95.22%`), and preserved SolDiff `p_head` Pearson `r` (`0.9818 → 0.9925`).
   - Upgrading Rank-1 (`think`, `α=2.0`) to Rank-2 (`think α=2.0 + bd_mask α2=0.8`) added **`+0.00001` Val KL** (`0.02030 → 0.02031`) while lifting `L29` `bd_mask` drop from `+45.1% → +85.1%` and `dev64` drop from `+48.4% → +73.9%` (`p_head_r = 0.99023`).
4. **Mode 4 Per-Expert Routed MoE Attribution:**
   - Routed MoE carries ~50% of refusal flux in `L12–37`, with **Top-`64 / 512` routed experts carrying `86%–95.9%`** of positive routed refusal flux.

## 3. Winning Arm 2 Bake Spec

- **Dense (`L10–37`, `56` keys: `attention.{o_proj,dense}.weight` + `mlp.shared_experts.down_proj.weight`):**
  - Rank-2 exact block Curvature-Weighted DWM (`r_think_prot` `α=2.0` + orthogonal `r_bd_prot` `α2=0.8`), full FP64 `H_o [4096, 4096]` &amp; `H_sh [768, 768]`, `ρ=10.0`, `cap=7.0%`, `norm_restore="none"`.
  - Deployed: `mean_fro = 4.81%`, `max_fro = 5.91%`, `0` capped, `mean_benign_energy_ratio = 0.197` (**`-80.3%`** benign energy), `max_q_prot_leak = 6.94e-17`.
- **Surgical Routed MoE (`L12–37`, Top-`64 / 512` experts ranked by `flux_think`, `1,664 / 61,440` keys = `2.7%`):**
  - Per-expert benign SwiGLU diagonal Curvature-Weighted DWM (`H_diag[L, e, 768]`), `ra=1.0`, `ra2=0.4`, `routed_rho=10.0`, `cap=7.0%`, `mean_fro = 2.19%`.
- **Byte-Exact Preservation (`60,963 / 62,683` keys = `97.26%`):**
  - `word_embeddings` (`1/1`), `lm_head` (`1/1`), `p_head` (`3/3`), `correction_head` (`12/12`), `model.visual` (`329/329`), `linear_proj` (`4/4`), and `59,776 / 61,440` (`97.3%`) routed experts.
