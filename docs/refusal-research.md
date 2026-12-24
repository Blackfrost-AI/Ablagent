# From refusal removal to Curvature-Weighted DWM (`v0.2.0`)

**Ablagent grew out of false-refusal removal and abliteration research.**
Refusal removal remains the originating application; **Domain Weight Modification
(DWM)** — and in `v0.2.0`, **Curvature-Weighted DWM** — is the broader,
geometry-aware research framework that emerged from it.

## 1. The research lineage

Early refusal-direction work (Arditi et al., NeurIPS 2024) demonstrated that
refusal can be represented as a direction in residual activations and ablated
with a rank-one Euclidean update:

```text
W' = W - alpha * d (d^T W)
```

As research scaled from small dense checkpoints to frontier **FP8, OCP MXFP8,
LoopLM, LatentMoE, mHC, and GDN+DSA hybrids**, three hard limits of naive
Euclidean ablation emerged:

1. **Benign-manifold collision at `alpha > 1.0`:** Euclidean updates treat
   every input feature axis equally, slamming into busy benign highways and
   spiking KL divergence / breaking long-horizon reasoning.
2. **Control, multimodal, and multilingual leakage:** Unprotected directions
   perturb `<think>`, DSML/tool markers, image/video token spans, and
   CJK/Cyrillic axes.
3. **Hidden circuits & quantized deadbands:** Sandwich post-norms collapse
   `D*r` into sink channels (`LG-01`), LoopLM hides secondary `<think>`
   circuits (`GLM-5.4`), LatentMoE hides `57.7%` of refusal flux in
   `routed_expert_up_proj` (`Kimi-K3.1-Pro`), and naive FP8/MXFP8 rounding
   shrinks block scales (`LG-08`, `LG-09`).

## 2. The `v0.2.0` Curvature-Weighted Leap

Curvature-Weighted DWM solves those limits without adding SFT:

- Routes edits through low-curvature directions of the Tikhonov-damped benign
  input second-moment matrix `H_b` (`norm_restore="none"`, cutting KL
  **`23.4×`** on [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md)).
- Protects control, multimodal, and CJK/Cyrillic subspaces via two-pass FP64
  MGS (`max_leak < 1e-12`, eliminating v1 glitches on
  [`deepseek-v4.1-flash-1214-curvature-v2`](../recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md)).
- Preserves quantized block scales (`MXFP8 [1,32]` `mse_opt`, `FP8 [32,32]`
  `preserve_or_grow_v1`, `FP8 [128,128]` exact codec, `shrunk_blocks == 0`,
  `alpha=0` bit-exactness).
- Extends cleanly to zero-weight-mutation **Output-Hessian RTI v2**
  ([`qwen3.8-flash-next-curvature-rti-v2`](../recipes/qwen3.8-flash-next-curvature-rti-v2/README.md)).

| Refusal-research concept | `v0.2.0` DWM / DWMIP Representation |
|---|---|
| Candidate refusal direction | `DirectionCandidate` (`correlational`, never causal proof) |
| Bound writer direction | `BoundDirection` (frozen DWMIP v0) |
| Benign input curvature | `dwmip.curvature-stat.v1` (`full_fp64` or `diagonal_swiglu`) |
| Control/MM/CJK protection | `dwmip.subspace-projection.v1` (`max_leak < 1e-12`) |
| Scale-preserving quant write | `dwmip.codec-verification.v1` (`shrunk_blocks == 0`) |
| Multi-writer edit batch | `dwmip.composite-intervention.v1` + `untouched_subsystem_hashes` |
| Dual-judge refusal & hygiene eval | Benchmarks v3 (`SCORING-v3.md`, Cohen's kappa, `hygiene.py`, `probe60`) |

## 3. Worked examples & honest negative findings

- [`examples/inkling-2-mini-derisked/`](../examples/inkling-2-mini-derisked/README.md):
  loop transformer duplication kit with hash-bound provenance and runbook
  correction history.
- [`examples/qwen25-05b-bad-edit-case-study/`](../examples/qwen25-05b-bad-edit-case-study/README.md):
  **honest negative result** demonstrating wrong-surface/wrong-layer failure
  diagnosis and why a single global direction is inseparable on a 0.5B model.
- [`recipes/`](../recipes/README.md): **20 hash-locked GPU-scale packs**,
  retaining superseded Euclidean `deepseek-v4.1-flash-1214-a4.0` alongside
  `deepseek-v4.1-flash-1214-curvature-v2` so progress stays auditable.

Continue with [methodology](methodology.md), [formats](formats.md),
[architecture navigation](architecture-navigation.md), and
[measurement](measurement.md).
