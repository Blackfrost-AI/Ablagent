---
description: Start a phase-gated exploratory DWM research session on an uncharted model (no existing recipe required)
argument-hint: <HF URL, repo id, or local model dir> [goal]
---

The operator asked to explore DWM on an uncharted checkpoint: $ARGUMENTS

Follow **Mode 2 (Uncharted Model Discovery)** in `docs/uncharted-dwm-playbook.md`
and `docs/diagnostic-cookbook.md`. Do NOT stop just because no folder in
`recipes/` matches this model or because it exceeds the 900 MiB CPU envelope.

### Step 1 — Read-Only S0 Recon (Do Immediately, No GPU Spend)

1. Run read-only inspection (works on any checkpoint size without downloading weights):
   ```bash
   ablagent inspect <checkpoint>
   ```
2. Read the model's HF card Deployment/Quickstart section (if remote) and inspect
   its `config.json`, shard layout, weight dtypes, residual-write surfaces
   (`o_proj`/`wo`/`down_proj`/`shared_down_proj`), non-target exclusions
   (`mtp.*`, `visual.*`, routers/gates), and serving engine requirements.
3. Identify any sibling packs in `recipes/` strictly as **method references**
   (transfer diagnostic techniques & failure checks — never copy hyperparameters).
4. Record your findings cleanly (`RECON.md` or `ablagent research note-add`).

### Step 2 — Stop & Present Your Phase-1/2 Proposal

Report to the operator:
- Verified architecture facts (layers, hidden size, MoE/dense/hybrid/loop,
  weight dtypes/codec, residual-write targets vs. exclusions, transpose checks);
- Recommended serving engine, pinned image tag/digest, and GPU host-fit check;
- Proposed S2 capture strategy (`ablagent run --executor real --stop-after S2_DIRECTIONS`
  for small dense CPU models; HF hooks inside pinned serve container for medium
  BF16 GPU models; `VLLM_PLUGINS` + `enforce_eager=True` for large TP/EP MoE or
  quantized models);
- Estimated wall-clock time and disk footprint.

**Wait for operator greenlight** before spending GPU time, writing weights, or
launching serves. After S2 capture, run the full geometry audit (split-half
reliability, `eff_dim`/`top1` sink-channel check, `d_attn` vs. `d_ffn` branch
split, `u_lang` CJK check) and propose Arm-1 before editing any weights.
