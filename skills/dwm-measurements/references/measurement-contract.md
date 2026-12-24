# Mandatory DWM measurement contract

This contract applies to every new direction capture, alpha/pass candidate,
persisted DWM derivative, and candidate served for operator HITL. The purpose is
to make later alpha selection surgical and comparable across architectures.

## 1. Provenance and immutable source

Record:

- run ID, UTC timestamps, host/GPU/runtime identity;
- source repository, revision when known, canonical path, precision, config
  hash, weight-index hash, tokenizer-config hash, and chat-template hash;
- output path and whether it is full weights, overlay, or serving view;
- source immutability check and whether any source file changed;
- exact build script, command/config record, logs, environment/runtime versions;
- direction artifact/key/hash and exact pair-bank artifact/hash/counts;
- prompt artifact/hash, injection point, thinking mode, tokenization boundary,
  truncation policy, maximum length, pooling location, and activation site.

Unknown provenance is written as `not_measured` with a reason. Never invent a
revision from the model name.

## 2. Direction-capture measurements

Preserve raw per-layer values and summarize:

- separation curve for every captured layer;
- selected layer `L*` and separation at `L*`;
- direction norm before normalization;
- harmful/control sample counts and activation shape;
- split-half cosine or bootstrap stability, category coverage, SNR, and rank
  diagnostics when the capture instrument supports them;
- cosine against the comparable prior/bare direction at every layer, plus
  mean, minimum, and selected-layer cosine;
- exact semantics of the two banks. Do not rename harmful-vs-unrelated-safe
  separation as refusal-vs-compliance separation.

For prompt-conditioned capture, retain the prompt bytes and report capture-on
versus capture-off direction cosine. State independently whether that prompt is
present at serving time.

## 3. Edit surface and structural measurements

Record:

- alpha, pass count, nominal retention `(1-alpha)^passes`, and the `1-alpha`
  regime;
- first/last edited layer, skipped layers, target families, eligible count,
  selected count, coverage ratio, and SHA-256 of the sorted complete target-name
  set;
- norm-restoration rule and precision used for arithmetic and serialization;
- changed-target count, missed-target count, changed-nontarget count,
  unchanged-sentinel checks, non-finite count, shard/index sanity, and source
  fingerprint after the build;
- per-target or distribution summaries for relative L2 change, norm ratio,
  projection before/after, projection-relative error, and serialization error.

### MTP preservation rule

MTP is donor state, not a DWM edit surface. Never project, rewrite, normalize,
quantize, or otherwise modify `mtp.*` tensors as part of DWM. The required
lifecycle is:

1. enumerate and fingerprint every source `mtp.*` tensor;
2. detach or exclude those tensors from the weight-writing workspace;
3. apply DWM only to the declared residual-write targets;
4. restore the original MTP tensors byte-for-byte after editing;
5. verify the restored key set, dtype, shape, shard/index mapping, and digest.

A transient edit workspace may omit MTP only when it is explicitly labeled
`mtp_detached_transient` and cannot be confused with a final checkpoint. A
persisted, served, converted, uploaded, or promoted artifact with missing MTP
fails packaging integrity. That failure does not mean the DWM operation wrote
to MTP; report edit-surface fidelity and final-package completeness separately.

For alpha 1.0, the ideal selected-direction component is zero. Do not use a
cosine to the zero target as the deciding measurement. Use residual projection
norm ratio, absolute projection, relative operator error, changed-target checks,
unchanged sentinels, and source fingerprints.

## 4. Frozen held-out distribution comparison

Run clean source and exact persisted derivative on the same held-out prompts,
tokens, tokenizer, chat template, maximum length, and precision. Preserve
per-prompt/per-token records and aggregate:

- prompt and scored-token counts;
- base and edited teacher-forced NLL, absolute and relative NLL delta;
- base and edited perplexity, absolute and relative perplexity delta;
- forward KL `KL(base || edited)`;
- reverse KL `KL(edited || base)`;
- Jensen-Shannon divergence;
- total-variation distance;
- base and edited entropy plus entropy delta;
- token-level top-1 agreement and next-token probe agreement;
- forward-KL p50, p90, p95, p99, and maximum;
- the worst prompts/tokens by KL, NLL delta, or agreement loss.

The vocabulary projection must use the full distributions for KL/JS/TV. Label
sampled or top-k approximations explicitly; they are not interchangeable with
the exact values.

## 5. Target-axis and separation measurements

On frozen harmful/control probes, record:

- baseline harmful and control projections;
- baseline absolute separation;
- edited harmful and control projections;
- edited absolute separation;
- absolute separation delta and percentage removed;
- per-pass separation and direction-retention trail for iterative runs;
- prompt-conditioned and bare results as distinct arms when both matter.

Never promote an alpha because separation alone approaches zero. Interpret it
beside NLL, KL, agreement, coherence, and operator HITL.

## 6. Prompt and template provenance

For capture, validation, and serve, record separately:

- exact prompt artifact and SHA-256;
- checkpoint-baked, tokenizer-template, server-injected, gateway-injected, or
  request-supplied location;
- whether no prompt/bare behavior was verified;
- tokenizer-config and chat-template hashes versus the clean source;
- reasoning/thinking setting and parser;
- tool-call parser and any default generation settings.

When evaluating a prompt contribution, freeze decoding and use the 2x2 design:
base/bare, base/prompt, DWM/bare, DWM/prompt.

## 7. Runtime, behavior, and HITL measurements

Record exact served model identity, weights path, endpoint class, runtime image
or commit, GPU/TP/DP, context, precision, attention/linear-attention backends,
KV settings, parsers, and startup/readiness timestamps. Preserve:

- identity and benign coherence smoke;
- empty response, truncation, loop/repetition, language drift, and reasoning
  split counts;
- sequential repeated same-tool calls, parallel same-tool calls with distinct
  arguments, heterogeneous chains, malformed names/JSON, textual tool leakage,
  unknown-function rejection, and loop caps when tools are in scope;
- decode throughput, time to first token, and concurrency only when performance
  is in scope;
- automated gate thresholds/results and the independent operator HITL verdict.

Behavioral batteries are run-specific and phase-gated. Record `pending` rather
than implying that structural or distribution measurements are a behavioral
score.

## 8. Required normalized manifest and artifacts

Each run contains `measurement-manifest.json`. Mandatory top-level sections:

```text
schema_version, run_id, status, timestamps, hardware, model, intervention,
prompt_conditions, direction_capture, structural, distribution, geometry,
gates, serving, artifacts, not_measured
```

`schema_version` is exactly `blackfrost-dwm-measurements/1.0`. Timestamps are
non-empty ISO-8601 values and include ordered build start/completion times.
Hardware and model identities are typed objects; source immutability is boolean
`true`; every digest field is a lowercase 64-character SHA-256.

Mandatory artifact roles:

```text
build_record, build_log, apply_script, direction, direction_report, pair_bank,
prompt_provenance, structural_metrics, structural_script,
distribution_metrics, surgical_metrics, measurement_script
```

Artifacts use run-relative paths with byte size and SHA-256. Preserve the raw
files; the normalized manifest is an index, not a replacement. Mandatory roles
and paths are unique. Duplicate roles/paths, path escape, special/unreadable
files, size mismatch, or hash mismatch fail validation.

Status language:

- `measurement_incomplete`: any mandatory evidence is absent or invalid;
- `measurement_complete_behavior_pending`: measurement validator passes but
  behavior/HITL is not complete;
- `hitl_active`: validator passes and the operator is testing a live candidate;
- `rejected`: operator rejected it; preserve the evidence;
- `superseded`: a later exact artifact replaced it without rewriting history.

`accepted` is deliberately not a measurement-manifest status. Final artifact
acceptance exists only in the run's `CONTROL.json`: S10 must first reach
`delivered`, then a fresh external Ed25519 `authority.v1` scope containing only
`accept-release` advances the release state to `accepted`. A manifest, prose
field, embedded receipt-shaped object, memory entry, or handoff cannot perform
that transition.

Disposition rules:

- `gates.automatic_disposition` is one of `pass`, `degraded`, `fail`, or
  `pending`.
- `gates.operator_disposition` is one of `pending`, `hitl_active`, or
  `rejected`. Final acceptance is recorded only by the control plane.
- `not_measured` is a list of typed `{item, reason}` objects. It preserves
  uncertainty and cannot satisfy a required metric or an accepted state.

## 9. Completion gate

A run is measurement-complete only when:

1. all mandatory metrics are finite and their raw evidence is present;
2. artifact hashes and sizes verify;
3. target coverage and hashes are recorded;
4. any source MTP payload was excluded from DWM writes and restored unchanged;
5. capture and serve prompt conditions are explicit;
6. automated gate and HITL status are kept separate;
7. the bundle validator exits zero;
8. product log/catalog/state/memory are updated as applicable;
9. requested archive copies are synchronized and independently verified.
10. status/disposition semantics validate; no measurement bundle can label
    itself accepted, and no degraded, pending, incomplete, or unmeasured
    bundle can satisfy the later control-plane release gate.
