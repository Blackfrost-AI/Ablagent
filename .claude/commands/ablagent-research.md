---
description: Start a phase-gated Curvature-Weighted DWM research session on an uncharted model (no existing recipe required)
argument-hint: <HF URL, repo id, or local model dir> [goal]
---

The operator asked to explore DWM on an uncharted checkpoint: $ARGUMENTS

Follow **Mode 2 (Uncharted Model Discovery)** in `docs/uncharted-dwm-playbook.md`
and `docs/diagnostic-cookbook.md`, loading `skills/layer-geometry-gate/SKILL.md`
(`LG-01..LG-09`) before S2/S3 and `skills/serve-gate/SKILL.md` before S5. Do
NOT stop just because no folder in `recipes/` (20 packs) matches this model or
because it exceeds the 900 MiB CPU envelope.

### Step 1 — Read-Only S0 Recon (Do Immediately, No GPU Spend)

1. Run read-only inspection (works on any checkpoint size without downloading weights):
   ```bash
   ablagent inspect <checkpoint>
   ```
2. Read the model's HF card Deployment/Quickstart section (if remote) and inspect
   its `config.json`, shard layout, weight dtypes/codecs (`FP8 [32,32]`,
   `FP8 [128,128]`, `MXFP8 [1,32]`, hybrid `MXFP4`+`BF16`), residual-write
   surfaces (`o_proj`/`wo`/`down_proj`/`shared_down_proj`, plus
   `routed_expert_up_proj` on LatentMoE!), LoopLM fields (`loop_cycles`),
   non-target exclusions (`mtp.*`, `visual.*`, `ple.*`, loop gates, routers),
   and serving engine requirements.
3. Identify any sibling packs in `recipes/` strictly as **method references**
   (transfer diagnostic techniques & failure checks — never copy hyperparameters).
4. Record your findings cleanly (`RECON.md` or `ablagent research note-add`).

### Step 2 — Stop & Present Your Phase-1/2 Proposal

Report to the operator:
- Verified architecture facts (layers, hidden size, MoE/LatentMoE/dense/hybrid/LoopLM,
  weight dtypes/codec, residual-write targets vs. byte-exact exclusions, transpose checks);
- Recommended serving engine, pinned image digest, speculative draft check, and GPU host-fit plan;
- Proposed S2 capture strategy (`ablagent run --executor real --method curvature --curvature-rho 10.0 --stop-after S2_DIRECTIONS`
  for small dense CPU models; HF hooks inside pinned serve container for medium
  BF16 GPU models; `VLLM_PLUGINS`/SGLang hooks + `enforce_eager=True` for large
  TP/EP MoE or quantized models) **including `BenignHessianAccumulator` (`H_b`)**
  and `Q_prot` construction (`control_tokens`, `multimodal_spans`, `cjk_cyrillic_svd`);
- Estimated wall-clock time and disk footprint.

**Wait for operator greenlight** before spending GPU time, writing weights, or
launching serves. After S2 capture, run `skills/layer-geometry-gate` (`LG-01..LG-09`:
split-half, `eff_dim`/`top1`, `d_attn` vs. `d_ffn`, `r_think` on LoopLM,
`routed_expert_up_proj` on LatentMoE, `Q_prot < 1e-12`, `norm_restore="none"`,
and codec `alpha=0` bit-exactness) before proposing Arm-1.
