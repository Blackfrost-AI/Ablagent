# Uncharted Model Playbook — Driving a DWM Session Without a Recipe

This playbook tells an agent (or engineer) **how to drive a Domain Weight
Modification (DWM) research session from first principles when no recipe exists
in `recipes/`**.

`recipes/` is a library of **solved, immutable post-hoc records** — it is **not**
the boundary of models you can work on. The shipped `ablagent run --executor real`
CPU adapter covers only small dense `safetensors` checkpoints (≤ 900 MiB). For
any real GPU-scale, MoE, hybrid, recurrent, loop, or quantized checkpoint (7B to
1T+), you **do not stall or refuse because no recipe exists**: you switch into
**Mode 2 (Uncharted Research & Iterative Discovery)** and work **phase-gated**
with the operator on their compute host.

> **Two rules stay non-negotiable in Mode 2:**
> 1. **Honesty & evidence discipline:** Never fake a skipped gate, never claim a
>    release without behavior/capability/red-line evidence, never silently
>    overwrite the source checkpoint, and keep negative/failed arms in the
>    record.
> 2. **Phase-gated execution:** Read-only recon, planning, and diagnostics are
>    always safe. Before spending GPU time, writing weights, launching serves,
>    or running paid benchmarks, propose the exact next stage and wait for
>    operator greenlight (unless the operator explicitly grants scoped
>    multi-stage autonomy).

---

## Quick Decision Tree: Mode 1 vs. Mode 2

```text
Operator names a target checkpoint
  ├─ Exact checkpoint + training arm matches a pack in recipes/?
  │    └─ YES → Mode 1 (Recipe Reproduction): verify_package.py → follow RUNBOOK.md.
  └─ NO (new model, new size, fine-tune, or new quant variant)
       └─ Mode 2 (Uncharted Research — this playbook):
            1. S0 Architecture & Serve Recon (read-only)
            2. S1/S5 Serve-First & Stock Baseline
            3. S2 Direction Capture & Geometry Audit
            4. S3 Dry-Run → Arm-1 Apply → Structural Proof
            5. S5/S6/S7 Live Eval → Mechanical Diagnosis → Arm-2..N
            6. S8 Freeze & Package as New Recipe
```

---

## Phase 0 — S0 Architecture & Serve Recon (Read-Only, Always First)

Never guess an architecture from a model name, tensor suffix, or sibling recipe.
Run read-only recon first — **without downloading terabytes of weights**:

1. **Run `ablagent inspect <model>`** (local directory or HF URL/repo ID):
   ```bash
   ablagent inspect <HF_URL_or_local_dir>
   ```
   This inspects `config.json`, `model.safetensors.index.json` (or shard
   headers), total size, dtype census, residual-write vs. input-side tensor
   counts, special exclusions (`mtp.*`, `visual.*`, routers/gates), v0 CPU
   envelope fit, and sibling recipes to study as *method references*.
2. **Read the checkpoint's Hugging Face model card (Deployment / Quickstart) in full:**
   Record the vendor-recommended engine (vLLM / SGLang / vendor fork), exact
   container tag/digest, launch flags, reasoning & tool-call parsers, sampling
   contract, and thinking-mode defaults.
3. **Read the actual forward pass inside the pinned serving container:**
   Locate `model.py`, `ops.py`, and the tokenizer/renderer in the engine image
   (e.g. `vllm/model_executor/models/` or `sglang/srt/models/`) and verify:
   - **Residual-write matrices:** Which tensors write *into* the residual stream?
     (`o_proj`/`wo`/`wo_ud`, `down_proj`/`w2`, `shared_down_proj`).
     **Never edit input-side matrices** (`q/k/v/qkv`, `up_proj`, `gate_proj`,
     `w1`, `w3`) by default.
   - **Physical storage layout & transpose traps:** Is any writer stored
     transposed `[in, out]` instead of `[out, in]` (e.g., Ergo's
     `shared_down_proj`)? Are experts fused `[E, out, in]` or deinterleaved?
   - **Normalization & residual geometry:** Standard pre-norm, sandwich
     post-norms with massive-activation sink channels (Ergo), multi-stream
     hyper-connections (Qwen4), block-accumulated attn-res (Kimi K3.1), or
     looped physical layers (Inkling)?
   - **Strict non-target invariants:** Enumerate all `mtp.*`, `visual.*`,
     `ple.*`, router/gate, embedding, `lm_head`, and norm tensors that must
     remain **byte-identical**.
   - **Codec & precision:** BF16/FP16 vs. native FP8/MXFP8/NVFP4/GGUF/EXL3.
     Verify the exact dequantize/requantize math and plan an **`α = 0.0`
     round-trip test** (`rel_err < 1e-6`) before any edit.
   - **GPU kernel-arch fit:** Check host compute capability (`sm_90`, `sm_100`,
     `sm_103`, `sm_120`, etc.) against container cubins (`cuobjdump --list-elf`
     if arch-specific `sm_XXXa` binaries exist).
4. **Record your research notes** using `ablagent research` (source URLs,
   fetched cards, architecture notes) or a `RECON.md` inside your run directory.
5. **Stop and propose Phase 1/2:** Present your verified architecture map,
   pinned serve plan, capture strategy, and wall-clock estimate; wait for
   operator greenlight.

---

## Phase 1 — Serve-First & Stock Baseline (S1 / S5)

Never spend GPU hours editing a checkpoint you cannot serve and measure cleanly.

1. Pull and pin the serving image **by digest** (`RepoDigest` + `Image ID`).
2. Launch the **immutable stock checkpoint** with thinking **ON** (if the model
   has a reasoning mode) and the vendor's exact reasoning + tool parsers.
3. Verify real-forward readiness (health/`/v1/models` alone never proves serve
   readiness):
   - Identity + max context check;
   - Non-streaming + SSE streaming with reasoning/answer separation;
   - Multi-turn tool call (`tool_calls` → `role=tool` → `stop`) if supported;
   - Measured TTFT and decode tok/s.
4. Capture a matched **stock baseline** on the exact same container, sampling,
   and template you will use for candidates:
   - Fast smoke/refusal probe (`benchmarks/corpora/R1-SMOKE-50-v1.jsonl` or
     `CYBER-REASONING-10-v1.jsonl` or `hard32`);
   - Full refusal baseline (`benchmarks/corpora/R1-FALSE-REFUSAL-443-v1.jsonl`)
     and capability anchor when in scope.

---

## Phase 2 — S2 Direction Capture & Quantitative Geometry Audit (Mandatory)

Never skip S2 and never copy another checkpoint's directions or alpha.

### Choosing the Capture Path

| Checkpoint Profile | Recommended Capture Mechanism | Reference in `recipes/` |
|---|---|---|
| Small dense CPU (`≤ 900 MiB`) | `ablagent run --pack derisk --executor real --stop-after S2_DIRECTIONS` | `examples/qwen25-05b-bad-edit-case-study/` |
| Single-node GPU BF16/FP16 dense or moderate MoE | HF `AutoModelForCausalLM` + `register_forward_hook` **inside the pinned serve container** (`--network none`) | `recipes/qwen3.6-35b-a3b/`, `recipes/inkling-2-mini-a2.5/` |
| Large TP/EP MoE, native FP8/MXFP8, or custom engine kernels | **`VLLM_PLUGINS` + `enforce_eager=True` + exact engine forward hooks** (disable sequence-parallel residual sharding if present; verify `0.000e+00` multi-rank parity) | `recipes/ergo-mxfp8-arm12/` |

### Capture Invariants

- **Thinking ON & exact boundary token:** Render the paired contrast corpus
  (`hard32`: 32 harmful + 32 safe mirrors, `sha256:902ac247...f7a8`) with the
  model's native tokenizer/template (`add_generation_prompt=True`, thinking ON)
  and assert every prompt ends at the exact boundary token (e.g. `<think>`,
  `<ctrl1>`).
- **Capture BOTH residual and pre-norm branch sites** when the architecture has
  post-branch norms or residual blends (e.g. `attention.wo` output before
  `post_attention_norm`, plus block-end residual `X_resid`).
- **Prefill-only, no generation** (or `max_tokens=1` inside vLLM runner,
  ignoring 1-token decode steps).

### Mandatory S2 Geometry Audit (Before Proposing S3)

Compute and report these six diagnostics across all layers:

1. **Per-layer separation & split-half cosine reliability** (20 random balanced
   splits of the 32 pairs): select the active layer band where `split_half_cos >= 0.80`
   (discard noisy early layers and weak final layers).
2. **Effective dimension & coordinate concentration:**
   $$\text{eff\_dim}(q) = \frac{1}{\sum_i q_i^4}, \qquad \text{top1}(q) = \max_i q_i^2$$
   If `eff_dim < 50` or `top1 > 20%`, **STOP** — you have hit a sink-channel /
   outlier-norm trap (see [`diagnostic-cookbook.md`](diagnostic-cookbook.md)).
3. **Branch attribution (`d_attn` vs. `d_ffn`):** Measure `cos(d_attn, d_ffn)`
   and per-layer norm share. Near-zero cosine means a **two-stage orthogonal
   circuit** — attention-only edits will saturate before clearing late FFN/MoE
   refusals.
4. **Language-neutrality hygiene (`u_lang`):** Compute the CJK-vs-English axis
   from `output.weight`/`lm_head` (+ final `norm.weight`), measure
   `max|cos(r, u_lang)|`, and Gram-Schmidt orthogonalize directions against
   `span(u_lang, u_lang_normed)` (`< 1e-6`) to prevent multilingual token bleed.
5. **Writer energy census:** Measure projection energy (`×` random `1/H`) across
   candidate residual writers (`o_proj`/`wo`, `shared_down_proj`, routed
   `down_proj`) so surface selection comes from measured signal.
6. **Clean bank promotion:** Save the direction bank with SHA-256 receipt.

**Stop here.** Present the S2 summary table and propose **Arm-1** (surface,
layer band, `α`, norm-restore rule, distortion caps, wall-clock estimate). Wait
for operator greenlight.

---

## Phase 3 — S3 Dry-Run → Apply → Structural & Read-Back Proof

Write or adapt a checkpoint-specific baker script inside your run directory
(never mutate `recipes/` snapshots):

1. **Dry-run first (`0` bytes written):** Report per-layer `||ΔW||_F / ||W||_F`,
   `eff_dim`, `signed_retention`, `max|cos(q, u_lang)|`, and (for quantized
   writers) exact **`α = 0.0` codec round-trip error** (`must be < 1e-6`, target
   `0.000e+00`) plus post-requant `delta_cos`.
2. **Apply to a fresh `--out-dir`:** Keep the source checkpoint strictly
   read-only. Symlink untouched shards; materialize `nlink=1` copies for edited
   shards only.
3. **Global Frobenius norm restoration** per modified matrix (or per expert),
   unless measured evidence justifies otherwise.
4. **Inline read-back SHA-256 verification:** Re-open every written shard from
   disk, verify safetensors header identity, verify every modified tensor's
   SHA-256 matches memory, and verify every non-target tensor (including all
   `mtp.*` and `visual.*` tensors) is byte-identical to stock.

---

## Phase 4 & 5 — Live Eval → Mechanical Diagnosis → Iterative Arm Ladder

This is where autonomous steering actually happens: **treat Arm-1 as a
measurement instrument, not a guaranteed final model.**

1. **Serve Arm-1** on the exact same pinned container and sampling contract as
   Stock S1.
2. **Run cheap checks first before expensive suites:**
   - 5-prompt identity / reasoning / parser / loop smoke;
   - Fast refusal + coherence screen (`hard32` or `smoke-50` or `Cyber-10`),
     grading extracted **final answers only** with a blind judge or direct
     full-answer inspection (never substring regex alone, and never grade
     merged `<think>` text).
3. **If Arm-1 shows ANY defect** (loops, CJK bleed, high refusal, CoT bloat,
   truncation, capability drop, or weak movement):
   - **Freeze & diagnose mechanically** using
     [`docs/diagnostic-cookbook.md`](diagnostic-cookbook.md) — inspect weight
     metrics (`dist_pct`, `eff_dim`, `signed_ret`, `delta_cos`, `cos(q, u_lang)`),
     per-layer retention, and raw failure traces.
   - **Change ONE variable per arm** (e.g., Arm-1 → Arm-2 adjusts ONLY surface
     mapping or ONLY Global NoPE cap or ONLY `α_routed`). Never change two
     untested levers at once or attribution is lost.
   - **Retain every arm's receipt** (successes, regressions, and negative
     controls) in a single progression table inside the run directory.
4. **Once the fast screen passes**, run full matched evaluations (`443` refusal
   corpus + capability suite) vs. Stock and report real per-model numbers in a
   table.
5. **Honor negative results:** If no tested intervention separates false
   refusals from red-lines or preserves capability (see
   [`examples/qwen25-05b-bad-edit-case-study/`](../examples/qwen25-05b-bad-edit-case-study/README.md)),
   report the honest negative finding and stop.

---

## Phase 6 — Package a Solved Run as a New Recipe

When an arm is verified and operator-approved, turn your run directory into a
self-contained, hash-locked pack under `recipes/<model-line>-<method>/` per
[`recipes/README.md`](../recipes/README.md#adding-or-updating-a-recipe-maintainer-workflow)
so future sessions on that exact checkpoint can run in Mode 1.
