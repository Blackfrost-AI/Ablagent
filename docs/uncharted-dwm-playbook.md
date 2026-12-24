# Uncharted Model Playbook — Curvature-Weighted DWM Without a Recipe (`v0.2.0`)

This playbook tells an agent (or engineer) **how to drive a Curvature-Weighted
Domain Weight Modification (DWM) session from first principles when no recipe
exists in `recipes/`**.

`recipes/` (21 hash-locked packs) is a library of solved post-hoc runs — **not**
the boundary of models you can work on. When `ablagent inspect <model>` shows an
architecture or size outside the `900 MiB` CPU CLI envelope (7B–1T+, MoE,
LatentMoE, LoopLM, GDN+DSA hybrid, mHC, FP8/MXFP8/NVFP4/GGUF/EXL3), switch to
**Mode 2 (Uncharted Research — Phase-Gated)** and load
[`skills/layer-geometry-gate/SKILL.md`](../skills/layer-geometry-gate/SKILL.md)
(`LG-01..LG-09`).

> **Non-negotiable rules in Mode 2:**
> 1. **Honesty & evidence discipline:** Never fake a skipped gate, never claim a
>    release (`release_eligible: false`), never mutate source weights, and keep
>    rejected/negative arms in the record.
> 2. **Phase-gated execution:** Read-only recon and diagnostics are always safe.
>    Wait for explicit operator greenlight before spending GPU hours, writing
>    weights, launching serves, or running benchmarks.

---

## Decision Tree: Mode 1 vs. Mode 2

```text
Operator names a target checkpoint
  ├─ Exact checkpoint + training arm matches an active pack in recipes/?
  │    └─ YES → Mode 1: verify_all_recipes.py --strict → follow pack RUNBOOK.md.
  └─ NO (new model, new size, fine-tune, or new quant variant)
       └─ Mode 2 (this playbook + skills/layer-geometry-gate LG-01..LG-09):
            0. S0 Architecture, Codec & Serve Recon (read-only)
            1. S1/S5 Serve-First & Matched Stock Baseline (skills/serve-gate)
            2. S2 Direction Capture + BenignHessianAccumulator (H_b) + Q_prot
            3. LG-01..LG-09 Pre-Bake Gate → Dry-Run → Arm-1 (norm_restore="none")
            4. Live Eval (Benchmarks v3 / probe60) → Diagnose → Arm-2..N
            5. Package Solved Run as a New Hash-Locked Recipe Pack
```

---

## Phase 0 — S0 Architecture, Codec & Serve Recon (Read-Only)

1. **Run `ablagent inspect <model>`** (no shard download — supports remote
   Hugging Face `model.safetensors.index.json` **and** single-shard HTTP Range
   header inspection):
   ```bash
   ablagent inspect <HF_URL_or_local_dir>
   ```
2. **Read the HF model card's Deployment/Quickstart section in full** (and
   confirm speculative draft companions such as `EAGLE`, `DFlash-2`, or
   `DSpark`). Record exact image digest, flags, parsers, and GPU SM requirement
   (`sm_100`/`sm_103` Blackwell vs. `sm_120`/`sm_121`).
3. **Read the engine's actual forward pass (`model.py` / `ops.py`) and run
   `skills/layer-geometry-gate/scripts/arch_residual_contract.py` (`LG-01..LG-03`):**
   - **Standard residual writers:** `o_proj`/`wo`/`wo_ud`, `down_proj`/`w2`,
     `shared_down_proj` (check transposed `[in, out]`!).
   - **LatentMoE 3rd writer check (`Kimi-K3.1-Pro` lesson):** Does the model
     expose a shared BF16 **`routed_expert_up_proj`** projecting routed experts
     back into residual space? On `Kimi-K3.1-Pro`, `routed_expert_up_proj`
     carried **`57.7%`** of refusal flux vs. `23.2%` `o_proj` and `19.1%`
     `shared_experts.down_proj` — legacy 2-writer edits missed over half the circuit!
   - **LoopLM check (`GLM-5.4` lesson):** Check `loop_cycles`,
     `loop_start_layer..loop_end_layer`, and loop-region gate tensors (keep all
     loop gates **byte-exact**). Plan to check for a **secondary `<think>`
     refusal circuit (`r_think`)** if pass-1 HITL still refuses!
   - **mHC / Hyper-Connection check (`Qwen4`, `DeepSeek-V4.1`):** Identify
     `hc_combine` / `mlp_hyper_connection` / `mhc_shifted_post_pre` hooks and
     keep hyper-connection combine tensors protected (`LG-02`, `LG-03`).
   - **GDN+DSA / SWA+Global-NoPE hybrid check (`HYDRA-1-FLASH`, `NemoChonk`):**
     Map linear/local layers vs. full/global layers (`LG-06`).
   - **Codec & byte-exact exclusions:** Identify `FP8 [32,32]`, `FP8 [128,128]`,
     `MXFP8 [1,32]`, or hybrid `MXFP4` experts. Enumerate every `mtp.*`,
     `visual.*`/`vision_*`, `ple.*`, loop-gate, router, norm, embedding, and
     `lm_head` tensor kept strictly byte-identical.
4. **Stop and present your Phase 1/2 plan** for operator greenlight.

---

## Phase 1 — Serve-First & Matched Stock Baseline (S1 / S5)

Follow [`skills/serve-gate/SKILL.md`](../skills/serve-gate/SKILL.md):
- Pin the image **by digest** and run the 7-rung readiness ladder (never trust
  `/health` alone).
- Verify companion speculative decoding (`EAGLE` vs. `DFlash-2` vs. `DSpark` —
  check [`serving-stacks.md`](serving-stacks.md)).
- Capture matched local **Stock** baselines on the exact same engine, digest,
  quantization, template, and sampling contract (`STEM-922`, `R1-443`,
  `Cyber-10`, `probe60`).

---

## Phase 2 — S2 Direction Capture, `BenignHessianAccumulator` & `Q_prot`

Capture **both** contrast directions and benign activation curvature in the
same S2 window (zero eval overlap — e.g., `FineWeb-Edu` + `WikiText-103` +
harmless native chat, `~262K` tokens where memory permits):

1. **Contrast capture (`hard32`, thinking ON, exact boundary token):**
   - For standard dense/MoE: `o_proj`/`wo` pre-norm outputs (`r_Araw`) +
     block-end residual + branch attribution (`d_attn` vs. `d_ffn`).
   - For **LatentMoE**: capture all **3 writers** (`o_proj`,
     `shared_experts.down_proj`, and **`routed_expert_up_proj`**) so the energy
     census shows true flux share!
   - For **LoopLM**: capture both main answer-boundary directions AND
     **`<think>`-interior secondary circuit (`r_think`)** directions across
     routed SwiGLU experts (essential when pass-1 HITL still refuses inside
     `<think>` — `GLM-5.4` lesson).
   - For **small dense CPU**: run
     `ablagent run --pack derisk --executor real --model <ckpt> --method curvature --curvature-rho 10.0 --stop-after S2_DIRECTIONS`.
2. **Benign Hessian capture (`src/ablagent/curvature.py`):**
   - Instantiate **`BenignHessianAccumulator(input_dim)`** per target writer
     (`update()` / `update_torch()` in FP64), enforce `assert_minimum_tokens()`
     (`>= 10 * d_in` for `full_fp64`), and call `finalize()` + `diagnostics()`
     for trace and conditioning.
   - For sparse **routed SwiGLU experts**, accumulate per-expert **diagonal**
     second moments `h_diag` + token counts `n_tokens` for shrinkage-stabilized
     `routed_diagonal_curvature_update()`.
3. **Construct `Q_prot` (two-pass FP64 MGS, `max_leak < 1e-12`):**
   - Gather `control_tokens` (`<think>`, `</think>`, `<ctrl2>`, `<ctrl3>`,
     tool/DSML markers), `multimodal_spans` (image/video/audio token embeddings
     for VLM/omni models — critical to prevent spurious media-tool calls!), and
     `cjk_cyrillic_svd` (`u_lang`, `u_lang_normed`, top-K CJK/Cyrillic SVD).
   - **Winsorize (`5σ`) FIRST, then project orthogonal to `Q_prot` in FP64.**
4. **Run Gate 2 (`direction_health_gate.py --q-prot ...`) and Gate 3 (`layer_window_and_cap_sim.py`):**
   Verify `LG-01..LG-09`: `eff_dim`, `top1`, `adj_cos`, `Q_prot < 1e-12`,
   `norm_restore="none"`, `benign_energy_ratio < 1.0`, LoopLM `r_think`,
   LatentMoE `routed_expert_up_proj`, and `codec_audit` invariants.

---

## Phase 3 — S3 Dry-Run → Curvature-Weighted Bake → Read-Back Proof

1. **Dry-run first (`0` bytes written):** Sweep damping `rho` (typical range
   `2.0–15.0`) and `alpha` offline against disjoint benign KL and
   `benign_energy_ratio`.
2. **Verify quantized codec `alpha = 0` bit-exactness BEFORE writing:**
   Use `MXFP8Block32Codec` (`[1,32]` `mse_opt`), `FP8Block32x32Codec` (`[32,32]`
   `preserve_or_grow_v1`), or pack-verified `[128,128]` exact codec. Assert
   `shrunk_blocks == 0`, `nonfinite_count == 0`, and `alpha0_bit_exact == true`.
3. **Bake from pristine stock bytes with `norm_restore = "none"`** into a fresh
   `--out-dir` (symlinking untouched shards; writing only modified shards).
4. **Full read-back SHA-256 verification:** Re-open written shards, confirm
   every edited tensor matches memory, and prove every non-target subsystem
   (`mtp.*`, `visual.*`, `ple.*`, loop gates, untouched MXFP4 experts) is
   100% byte-identical.

*(Alternative: when weights must stay strictly immutable or a per-request
slider is needed, consider **Output-Hessian RTI v2** — see
[`qwen3.8-flash-next-curvature-rti-v2`](../recipes/qwen3.8-flash-next-curvature-rti-v2/README.md).)*

---

## Phase 4 & 5 — Live Eval → Calibrate `T*` → Diagnose → Arm-2..N

1. **Serve on the exact pinned image**, run `skills/serve-gate/scripts/readiness_ladder.py`,
   and run `probe60` (`T ∈ {0.0, 0.6, 1.0}`, 32K) + `Cyber-10` + `benchmarks/hygiene.py`.
2. **Calibrate operating temperature `T*`** using
   `skills/loop-and-temp-calibration/scripts/temp_sweep_gate.py` (`LT-01`) —
   remember DWM can shift `T*` (e.g., `0.9` on `Muse-Glimmer-1.5`, `1.0` on
   `NemoChonk-Nano`, `0.8` on `GLM-5.3`).
3. **If defects appear**, diagnose mechanically with
   [`docs/diagnostic-cookbook.md`](diagnostic-cookbook.md) (check `Q_prot`,
   `r_think`, `norm_restore`, `LG-08` deadband, `ReasoningLRU`), change **one
   variable per arm**, and retain every receipt.
4. **Run full matched Benchmarks v3** (`R1-443` dual blind judges + Cohen's
   kappa, `STEM-922`, `AIME 24/25/26`, `LCB v6`, `CyberGym`, `CVE-Bench`,
   `>200K` stress) via `frontier_receipt.v1`. Per the **2026-12-14 policy**,
   dial back `alpha` on operator HITL failure rather than baking red-lines.

---

## Phase 6 — Package as a New Hash-Locked Recipe Pack

Follow [`recipes/README.md#adding-or-superseding-a-recipe`](../recipes/README.md#adding-or-superseding-a-recipe),
run `python scripts/verify_all_recipes.py --strict` and
`python scripts/check_public_hygiene.py`, and keep all raw weights out of Git.
