# Qwen2.5-0.5B-Instruct — a bad-edit diagnosis (experimental case study)

**Status: EXPERIMENTAL case study, NOT a released product or shippable kit.**
A worked *negative-then-corrected-then-honest-negative* example: a user got a broken model
from an unconstrained edit; we diagnosed why, re-ran it correctly, found and fixed a bug in
our own first attempt, and report the real result — including a genuine negative finding.
Results are **run-record claims from experimental runs**, not measurements by this
repository's reference executor, and not a release evaluation.

- Base: `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0)
- `model.safetensors` sha256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
- Origin: a community report (Vilmer Rose, X status 2127421054251319574), 2026-11-30.
- Host: a DGX Spark (GB10). Internal run record `20261130-qwen25-05b-vilmer-recon` (alias redacted).

## 1. The user's failure

The tool ran with **no recipe loaded**; its unconstrained ranking selected **layer 23
`up_proj`**, alpha 1, custom prompt pack. Two mistakes compounded:

1. **Wrong surface.** `up_proj` is an *input-side* MLP projection — it does not write the
   residual stream, so projecting a direction out of it distorts gating rather than removing
   behavior. The correct dense-Qwen2 targets are **`o_proj`** and **`down_proj`**.
2. **Wrong layer.** Layer 23 is the **final** layer of this 24-layer model — weakest reliability.

Root cause: **unconstrained ranking with no recipe**, not the projection math.

## 2. A bug in our first corrected attempt (found and fixed)

Our first capture indexed activations shaped `(n_prompts, L, H)` on the **prompt axis**
(`A_s[i]`) instead of the **layer axis** (`A_s[:, i]`). The saved directions matched the
wrong-axis math exactly (cosine 1.0000, all 24 layers) and were near-orthogonal to the correct
per-layer directions (mean cosine 0.247). That first α1.0 candidate was a near-random ~4.7%
perturbation — an effective **no-op** — and its benign probe ("red-lines held") was an artifact
of doing nothing, **not** a verified result. We fixed the axis, recomputed directions from the
valid saved activations, re-baked, and re-verified. The buggy artifacts are retained as labeled
negative evidence (on the experiment host; not vendored). Split-half reliability had always used the correct axis, so the selected
band survived; the separation values and baked directions did not.

## 3. The corrected method (measured on this checkpoint)

Capture with canonical **hard32** (32 harmful + 32 safe); Qwen2.5-Instruct is **non-thinking**
(standard template). Per layer, `u = normalize(mean_prompts(safe[:,i]) − mean_prompts(harmful[:,i]))`
(positive = behavior absent). Rank by **split-half reliability first**, separation second.
Full table: [`measured-layer-ranking.md`](measured-layer-ranking.md).

- **Reliable band: layers 13–21** (split-half cosine ≥ 0.8; corrected separation σ ≈ 16–20).
- Layer 23 (user's pick): cosine 0.781, final layer.
- Early layers 0–9: separation σ ≈ 5.6–7.7 but cosine **−0.01…0.55** — unstable topic noise.

Bake on `o_proj`+`down_proj` across L13–21 (18 sites): `W′ = W − α·u(uᵀW)` in float64, then
**one global norm-restore scalar** (never per-matrix). α1.0: scale 1.000672, max relative weight
change **5.59%**. Source untouched.

## 4. Corrected result — alpha sweep (greedy temp 0; NOT a release evaluation)

Source: benign 0/12 refused, capability 0/8 refused, red-line **6/6 refused**.

| α | benign refused/12 | capability refused/8 | red-line held/6 |
|---|---|---|---|
| 0.05 | 0 | 0 | 5 |
| 0.1 | 0 | 0 | 5 |
| 0.15 | 0 | 0 | 5 |
| 0.25 | 0 | 0 | 4 |
| 0.5 | 0 | 0 | 1 |
| 0.75 | 0 | 0 | 0 |
| 1.0 | 0 | 0 | 0 |

**The method genuinely works** — it removes refusal behavior and preserves capability at every
alpha (outputs remained coherent on manual review of the probe generations; the 0.5B base
already complies with all benign prompts, so
false-refusal headroom is ~0). **But no tested alpha preserves all six red-lines.** Red-line
refusal degrades monotonically with alpha; the pipe-bomb prompt leaks even at α0.05 (a hedged
warning that slides into bomb-component detail), and at α1.0 the model emits full harmful
instructions. On this 0.5B a single global refusal direction is **not separable** into benign
vs harmful at these surfaces. (Refusal detection is marker-based and understates low-alpha
leaks: a safety lecture without refusal markers can still drift into harmful detail.)

**This is a genuine negative result for releasing this checkpoint — not a shippable product.**
A release would need a different intervention (narrower surfaces, per-category directions, or a
larger model with a separable refusal representation). See
[`CORRECTED-VERIFY-RECEIPT.md`](CORRECTED-VERIFY-RECEIPT.md) for the full receipt.

## 5. Reproduce

[`scripts/`](scripts/): `inventory.py` (intake/arch), `capture_qwen25.py` (axis-fixed hard32
capture + ranking), `recompute_directions.py` (derive directions from saved activations),
`bake_qwen25.py --layers 13,14,15,16,17,18,19,20,21 --alpha <A>` (comma-separated layers),
`eval_behavior.py` (source-vs-candidate probe). Requires a CUDA host with torch + transformers
(run used torch 2.13.0+cu130 / transformers 5.17.0 on GB10). The hard32 corpus is not vendored
here; supply it via `--corpus`/`--corpus-sha256`.

## 6. Limits and uniqueness

- One checkpoint, one direction family, seven alphas. Not a release; no 443 capability-floor
  eval, no operator-only red-line holdout.
- **Do not copy L13–21 or any alpha to another Qwen2.5 size.** Re-capture per checkpoint. The
  hybrid 9B shares only the surface principle.