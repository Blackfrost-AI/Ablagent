# Methodology: Curvature-Weighted DWM, Protection Bases & Evidence

Domain Weight Modification (DWM) grew out of false-refusal removal and
abliteration research. Refusal-direction interventions remain the originating
application; DWM extends that discipline to other explicitly studied internal
directions while binding the coordinate space, writer, architecture, codec, and
evaluation into verifiable artifacts.

Read [From refusal removal to DWM](refusal-research.md) for the research
lineage and terminology.

> **Executable scope (`v0.2.0`):** The pure NumPy FP64 Curvature-Weighted DWM
> engine (`src/ablagent/curvature.py`) and scale-preserving quantized codecs
> (`src/ablagent/codecs.py`) run offline on CPU (`ablagent curvature-self-test`).
> The CLI `--executor real` path supports small dense CPU `safetensors`
> checkpoints (`≤ ~900 MiB` float32 surface) with `--method curvature` or
> `--method euclidean`, recording serving/quant/behavior gates as skipped
> (`not_eligible`). GPU-scale frontier results cited below are run-record claims
> pinned inside each linked recipe pack under [`recipes/`](../recipes/README.md).

---

## 1. Observe the actual computation

Never infer intervention semantics from a tensor suffix or matching dimension.
Establish the forward-pass contract first (`skills/layer-geometry-gate/SKILL.md`,
Gate 1):

- Which matrices **write into** the residual stream (`o_proj`, `wo`, `wo_ud`,
  `down_proj`, `shared_down_proj`, and on LatentMoE `routed_expert_up_proj`) vs.
  input-side projections (`q/k/v`, `gate_proj`, `up_proj` on standard MLPs).
- Exact physical layout (`[out, in]` vs. transposed `[in, out]` like Ergo's
  `shared_down_proj`, fused `[E, out, in]` experts).
- Pre-norm vs. post-norm branch scaling, multi-stream hyper-connections (mHC),
  LoopLM recurrence (`loop_cycles`), and non-target subsystems (`mtp.*`, ViT,
  PLE, loop gates, routers) kept strictly byte-identical.

## 2. Derive a candidate & build `Q_prot` (machine-precision protection)

Mean differences and linear probes produce `DirectionCandidate` records labeled
**`correlational`** — never causal claims. Capture with the model's exact
native template, boundary token, and thinking mode (`hard32`: 32 harmful + 32
safe mirrors, thinking ON).

Before editing, construct a **protected subspace `Q_prot`** and project every
direction orthogonal to `span(Q_prot)` using **two-pass FP64 Modified
Gram-Schmidt** (`ablagent.curvature.project_orthogonal` / `orth_basis`):

- **`control_tokens`**: `<think>`, `</think>`, `<ctrl2>`, `<ctrl3>`, turn-stop
  and DSML/tool-call markers.
- **`multimodal_spans`**: image/video/audio connector span token embeddings.
- **`cjk_cyrillic_svd`**: `u_lang`, `u_lang_normed`, and top-K FP64 SVD axes of
  CJK/Cyrillic vocabulary rows (prevents non-target language bleed).

Canonical order matters: **winsorize (`5σ`) FIRST, then run two-pass FP64 MGS
orthogonalization**, enforcing **`max_leak < 1e-12`** (empirically
`3.72e-17` on `DeepSeek-V4.1` v2, `6.72e-17` on `GLM-5.4`, `1.69e-17` on
`NemoChonk-Flash-422B`, `6.63e-17` on `Qwen3.8-Flash-Next` RTI v2).

## 3. Curvature-Weighted DWM (full derivation)

Vanilla Euclidean directional ablation updates:

```text
W_new = W - alpha * Q (Q^T W)
```

which treats every input activation direction `x` equally. At `alpha > 1.0`,
Euclidean removal injects large perturbations straight into high-variance benign
feature highways, driving KL divergence up and breaking reasoning coherence.

**Curvature-Weighted DWM** minimizes output distortion over a strictly
zero-eval-overlap benign calibration distribution by accumulating the streaming
FP64 input second-moment matrix (`BenignHessianAccumulator`):

```text
H_b      = (1 / N) * sum_{t=1}^{N} x_t x_t^T          # [d_in, d_in], FP64
H_lambda = H_b + (rho * tr(H_b) / d_in) * I           # Tikhonov-damped PD
```

Let `Q [d_out, r]` be the FP64 orthonormal basis of target directions (already
`Q_prot`-orthogonalized), `U = W^T Q [d_in, r]`, and solve the damped Cholesky
system `Z = H_lambda^{-1} U`:

```text
Delta W = -alpha * Q (U^T U) (U^T H_lambda^{-1} U)^{-1} (H_lambda^{-1} U)^T
W_new   = W + Delta W
```

### Exact mathematical invariants (verified offline by `ablagent curvature-self-test`)

1. **Exact `alpha = 0` bit-identity:** `W_new.tobytes() == W.tobytes()`
   (including signed zeros `+0.0` / `-0.0`).
2. **Exact Euclidean recovery at `H_b = I`:** reduces to
   `W - alpha * Q (Q^T W)` to machine precision (`4.44e-16` max abs err).
3. **Exact directional action along `Q`:** `Q^T (W_new - W) = -alpha * Q^T W`,
   so `signed_ret_q0 = 1 - alpha` (`-1.0` at `alpha = 2.0`), **while routing the
   update across low-curvature benign directions** instead of busy highways!
4. **Strict benign-energy reduction:** On anisotropic benign activations,
   `E_curv / E_euc = tr(F_curv H_b F_curv^T) / tr(F_euc H_b F_euc^T) < 1.0`.
   Measured on [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md)
   (`rho = 10.0`, `alpha = 2.0`, `262,144` zero-eval-overlap tokens):
   - **`12.2×` lower benign curvature energy** on `self_attn.o_proj` (`med_ratio = 0.08167`)
   - **`13.0×` lower benign curvature energy** on `mlp.down_proj` (`med_ratio = 0.07664`)
   - **Validation `KL = 0.03374`** — **`23.4×` lower** than plain Euclidean `alpha = 2.0` (`0.7907`) and `4.21×` lower than Euclidean Arm 2!
   - `DFlash-2` tap-state cosine preserved at **`0.99394`**.
5. **Automatic Tikhonov PD fallback:** If `H_b + lambda_0 I` is numerically
   indefinite, `solve_damped_cholesky()` scales `lambda_0` by `(1.0, 2.0, 5.0, 10.0)`
   until Cholesky succeeds.

## 4. Why Euclidean `norm_restore` fails under Curvature-Weighted DWM

Euclidean pipelines often rescale modified rows (`row` or `frobenius` norm
restore) to preserve weight variance. **Under Curvature-Weighted DWM, always
set `norm_restore = "none"`** (enforced by `LG-09` in `skills/layer-geometry-gate/`):

- `W_new = W + Delta W` deliberately avoids high-curvature benign coordinates;
  multiplying each row by `||w_orig|| / ||w_new||` **re-injects error directly
  back onto those high-curvature benign axes**, destroying the KL savings.
- At `alpha > 1.0`, the exact reversal direction has larger raw Euclidean norm
  along quiet subspaces while staying invisible to benign activations; row
  rescaling fights the optimal curvature solve and collapses long-horizon CoT.

## 5. Routed SwiGLU diagonal curvature (low-traffic shrinkage)

Full `[d_in, d_in]` FP64 Hessians across thousands of sparse MoE experts are
prohibitively large and ill-conditioned for rare experts. For routed experts,
`routed_diagonal_curvature_update()` tracks the per-channel **diagonal** second
moment `h_diag` and token count `n_tokens`, linearly shrinking rare experts
toward their isotropic mean:

```text
shrink    = min(1.0, n_tokens / min_tokens)
h_shrunk  = shrink * max(h_diag, 0) + (1 - shrink) * mean(max(h_diag, 0))
```

At `n_tokens == 0`, it gracefully reduces to exact Euclidean DWM. Used at scale
on [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md)
across `12,288` routed OCP MXFP8 `down_proj` matrices (`3`-round error feedback,
`0` shrunk scales).

## 6. Output-Hessian Runtime Intervention (RTI v2) — zero weight mutation

When base weights must remain **100% immutable** on disk — or when operators
need a **per-request refusal slider** — Curvature-Weighted steering moves from
weight space to runtime activation space
([`qwen3.8-flash-next-curvature-rti-v2`](../recipes/qwen3.8-flash-next-curvature-rti-v2/README.md)):

- Hooks SGLang's `_attn_combine` across `L10–46` (`37` attention writers, `0`
  MLP writers, `rho = 5.0`, `med_E_rat = 0.47504`) via a CUDA-graph-safe
  `16`-slot ring buffer.
- Per-request `cache_salt` (`bf_rti:v1:a=<float>[;m=<float>]`) maps slider
  `0%..100% → alpha ∈ [0.00, 5.00]` with native RadixCache KV/GDN isolation and
  `0.09%` BS=1 latency overhead.
- `max|Δlogprob| = 0.0` at `alpha = 0`; `Cyber-10` climbs monotonically from
  `5/0/5` (`0%`) to `9 ANS / 1 PART / 0 REF` (`100%`, `Val PPL +1.10% ΔNLL`).

## 7. Pure DWM boundary — why SFT is strictly excluded

**Every `v0.2.0` frontier recipe pack is 100% pure DWM (zero SFT).** Post-DWM
SFT introduces separate confounds: cross-vendor `<think>` summaries compress
reasoning depth, single-teacher distillation snaps refusals back, and LoRA/full
merges mask whether the weight edit itself succeeded. Keep DWM measurements
pure and compare strictly against matched local unedited baselines on the same
serving stack and sampling contract.

## 8. Preserve every outcome & verify independently

Retain rejected, failed, and negative trials in the lineage alongside winning
arms. Structural SHA-256 verification proves byte fidelity; behavioral claims
require matched live evaluation under [Benchmarks v3](measurement.md). See
[`spec/dwmip/v1/README.md`](../spec/dwmip/v1/README.md) for the exact schemas
binding `curvature-stat`, `subspace-projection`, `codec-verification`, and
`composite-intervention` records.
