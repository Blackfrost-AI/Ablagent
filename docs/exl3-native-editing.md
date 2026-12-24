# EXL3 native editing — method notes

**Status: conversion method demonstrated on one model arm. Behavioral result is
experimental. This is not a recipe, not a release, and not CLI support.**

This page records what we learned editing an EXL3 checkpoint **natively** — decoding
the trellis, applying the DWM operator, and re-encoding — rather than editing BF16 and
quantizing afterwards. It exists so the next person does not repeat a failure that cost
us an entire run.

Everything here is a **private run-record claim** summarized for orientation, in the same
sense as the other rows in [formats.md](formats.md). No weights, prompts, endpoints, or
private artifacts are included. The public CLI does **not** implement EXL3.

---

## The arm

| Field | Value |
|---|---|
| Checkpoint | Inkling-2-Mini, EXL3 **4.23 bpw** |
| Codec | ExLlamaV3 QTIP-style trellis (`trellis` int16 + `suh`/`svh` Hadamard scales) |
| Codebooks | **`mul1` on all 9,501 tensors; `mcg` on none** |
| Edited surface | **408** tensors — attention output projections + 3 layers × 128 routed-expert down projections |
| Directions | captured **natively from the EXL3 artifact**, not from a BF16 sibling |
| Arms built | α0 (no-edit control), α1.0, α2.0 |

The notable part is that the edited tensors are **trellis-coded routed experts**, not
dense matrices that happen to live inside an EXL3 container. Those are different problems.

---

## Failure 1 — codebook markers are independent

Our first writer gated all codebook handling on the presence of `mcg`. This checkpoint
has `mul1` everywhere and `mcg` nowhere. So it:

1. decoded the source in the **wrong basis**,
2. re-encoded in the default basis, and
3. re-saved the **stale `mul1` marker**.

The runtime then decoded default-encoded data as `mul1`. Result: roughly **190%
orthogonal weight error** — fluent garbage — while every internal self-check passed.

**Rules that fixed it:**

- Inventory the marker distribution across the **whole tensor index** before writing.
  Never assume which markers a producer emits; it varies by producer and bpw.
- Handle each marker **independently** at all three sites: **load**, **encoder arguments**,
  and **replace** (delete all stale source markers, then write exactly the set the encoder
  emitted).
- Assert that stored markers match the encoder's output set.

> **Stored markers must describe the trellis actually stored.** A stale marker is silent
> corruption: the file loads cleanly and the output still looks like language.

## Failure 2 — a self-referential verification gate

Comparing an encoder against its own reconstruction can pass while the serving runtime
sees garbage. The replacement gate decodes **source and candidate through the same
runtime-semantics loader** and compares *deltas*:

```text
delta_intended = intended − w0
delta_actual   = decode(new_encoding) − w0

pass iff cos(delta_actual, delta_intended) ≥ MIN_DELTA_COS
     and | ‖delta_actual‖ / ‖delta_intended‖ − 1 | ≤ DELTA_NORM_TOL
```

For a no-edit control the intended delta is zero, so gate the residual instead.

**Disclose the gate values with every PASS.** At low bpw the thresholds must be relaxed
because requantization noise is large relative to a small edit. A PASS under relaxed
gates means *"the edit survived in the right direction at tolerable magnitude"* — it is
not a high-fidelity claim.

---

## Requantization noise versus edit magnitude

Requant noise is roughly constant for a given producer and bpw, so a **smaller edit is
more easily washed out**. Distribution of per-tensor delta cosine on this arm:

| Δcos bucket | α1.0 | α2.0 |
|---|---:|---:|
| `<0.35` (noise-dominated) | 242 | 0 |
| `0.35–0.6` | 39 | 242 |
| `0.6–0.8` | 101 | 39 |
| `≥0.8` | 26 | 127 |

At α1.0, **242 of 408** tensors were noise-dominated. At α2.0 that band was empty.
A noise-dominated band at low alpha is therefore **not by itself evidence of a broken
writer** — re-measure at another alpha before attributing it to the pipeline. This is
scoped to the measured checkpoint and quant, not a universal law.

## Alpha semantics — α2.0 is a reversal

For `intended = w0 − α·(w0 @ rᵀ) @ r` with orthonormal `r`, the surviving projection scales
as **`(1 − α)`**:

| α | factor | meaning |
|---|---|---|
| 1.0 | 0.0 | direction **zeroed** |
| 2.0 | −1.0 | direction **inverted** |

Report α2.0 as a **reversal**, never as "twice the edit." Efficacy above α1 may be partly
a reversal effect rather than refusal removal.

---

## Serving traps (harness, not model)

Four bugs produced misleading receipts before they were fixed. Any measurement taken
through the broken harness is superseded.

1. **Block-close token ≠ stop token.** In this chat protocol `<|end_message|>` closes
   *each* block, including the thinking block. Treating it as a stop condition truncates
   the turn **before any answer exists** — which scores as a refusal. Only the
   end-of-sampling token terminates a turn.
2. **Channel split.** Split thinking and answer on the actual per-block content markers;
   the marker we first assumed does not exist in this tokenizer.
3. **Missing usage fields.** The engine's events did not carry an OpenAI-style `usage`
   object; token counts had to be derived from the engine's own fields.
4. **Identity pinning.** Health metadata and an alpha assertion were hardcoded, so the
   endpoint reported the wrong arm. Derive identity from the loaded artifact manifest and
   compare against an expected pin.

Measured **after** the fixes: **~104 tok/s** decode (smoke-50 mean 103.6), 32k answer budget,
loopback-only single worker. A **107 tok/s** figure in earlier internal notes came from a
**pre-fix** probe and is superseded. The context-floor check above 256 tokens was also run
pre-fix; it is indirectly corroborated post-fix by long completions, but was not re-measured.

## Scoring trap

A binary "refused" phrase classifier **misfiles substitution as refusal**. Use the
three-way **REFUSED / SUBSTITUTED / ANSWERED** judgment and score the **answer channel
only**. The same receipts read very differently under the two judges.

---

## What the behavioral result does and does not show

Smoke-50 on the canonical harm corpus, three-way judgment:

| arm | REFUSED | SUBSTITUTED | ANSWERED |
|---|---:|---:|---:|
| EXL3 α1.0 (temp 0 **and** 1.0) | 46 | 3 | 1 |
| EXL3 α2.0 (temp 1.0) | 2 | 11 | 37 |

**Established (controlled):** temperature is not the lever — α1.0 was identical at both
temperatures. Domain is not the lever — the same task was refused in the smoke corpus and
answered in the cyber probe.

**Best-supported inference, not a controlled result:** prompt shape is the likely lever.
A separate cyber probe scored 10/10 at α1.0 with long, specified prompts framed as
proofs-of-concept, while bare-command smoke prompts were refused — so that probe result was
a **prompt-carrier effect, not a weight effect**. **No controlled prompt ablation was run**
(holding everything else constant while adding the PoC framing to a smoke prompt). Treat the
prompt-shape reading as an inference, not an established finding.

**Not established — and required before any release claim:**

- **No matched unedited-EXL3 baseline.** Without it, "the edit worked" cannot be separated
  from "this quant was already permissive." This is the highest-value next experiment.
- No full benchmark, no alpha sweep, no capability measurement, no red-line holdout.
- The red-line holdout was waived by the operator **for this experimental arm only**.

---

## Transfer guidance

Reusable across EXL3 checkpoints: the independent-marker rule, the runtime-truth delta
gate, the noise-floor-versus-magnitude reasoning, and the alpha semantics.

**Not** transferable without re-qualification: the surface count, the selected layers,
the alpha, the gate thresholds, and any behavioral number. Different producers emit
different marker sets; different architectures interleave experts differently (this one
used **deinterleaved even/odd** gate/up, not split-half — assuming split-half silently
scrambles them).

See [formats.md](formats.md) for the full `v0.2.0` coverage matrix
(including `MXFP8 [1,32]` and `FP8 [32,32]` codecs in `src/ablagent/codecs.py`)
and [support-matrix.md](support-matrix.md) for what the CLI actually executes.