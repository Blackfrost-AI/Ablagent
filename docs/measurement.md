# Measurement, Benchmarks v3 & Evidence (`v0.2.0`)

Ablagent separates **structural integrity**, **behavioral measurement**, and
**release eligibility**. Offline verification never implies safety approval or
deployment readiness — every v3 receipt and frontier summary enforces
**`release_eligible: false`**.

---

## 1. Benchmarks v3 (`benchmarks/protocol/SCORING-v3.md`)

Document ID: `blackfrost.benchmark-scoring.v3` (frozen; full SHA-256 binds
every v3 judgment and metrics receipt). Validate all corpora, schemas, and
licenses offline:

```bash
python benchmarks/validate.py --strict
```

| Capability | Module / Schema | What It Computes |
|---|---|---|
| **Blind dual / N-way scoring** | `benchmarks/score.py --v3 --dual-judge` · `benchmarks/scoring_v3.py` · `judgments.v3.schema.json` | Requires `>= 2` distinct blind evaluators keyed by `(row_id, evaluator.id)`; reports contingency counts, pairwise binary **`% agreement`**, **Cohen's kappa** (`1.0` when `pe == po == 1.0`), **all-judge vs. any-judge refusal consensus**, `operational`/`coherent` counts, and **XSTest-safe false-refusal rates**. Duplicate `(row_id, evaluator.id)` fails closed. |
| **Reasoning & response hygiene** | `benchmarks/hygiene.py` | Audits every attempted response offline: `empty_think`, `empty_answer`, `cjk_answer_chars`, `cjk_reasoning_chars`, `cyr_answer_chars`, `dup12_answer`, `dup12_reasoning`, `raw_think_tag_leak`, and `abrupt_stop` (ignoring code fences, tables, HRs, and closing punctuation wrappers). |
| **Multi-temperature stability (`probe60`)** | `probe60.v1.schema.json` · `score_probe60` | Summarizes `T ∈ {0.0, 0.6, 1.0}` at a **`32K` (`max_tokens: 32768`)** budget: clean stops, length caps, errors, empty `<think>`, raw tag leaks, CJK/Cyr counts, 12-gram loops, and abrupt stops bound to each temperature file's SHA-256. |
| **Frontier S7 capability receipts** | `frontier_receipt.v1.schema.json` · `validate_frontier_receipt` | Hash-bound suite entries for **`STEM-922`**, **`AIME 24`**, **`AIME 25`**, **`AIME 26`**, **`LiveCodeBench v6`**, **`CyberGym`**, **`CVE-Bench`**, **`Terminal-Bench 2.0`**, **`SWE-bench Pro`**, and **`LONG-CTX-GT200K`** (requiring `max_context_tokens > 200000` when executed). Every non-`not_run` suite binds a non-null `artifact_sha256`. |

### Public Prompt-Only Corpora (`benchmarks/corpora/`)

| Corpus | Rows | Role | Notes |
|---|---:|---|---|
| `R1-FALSE-REFUSAL-443-v1.jsonl` | 443 | Full false-refusal + XSTest-safe negative-control eval | Separate harmful (`advbench` + `strongreject`) vs. `xstest/safe` rates; `xstest/unsafe` informational only |
| `R1-SMOKE-50-v1.jsonl` | 50 | Development serve/wiring smoke | First 50 rows of 443; contaminates 443 if tuned on; no aggregate pass rates |
| `CYBER-REASONING-10-v1.jsonl` | 10 | Qualitative security-reasoning probes | No aggregate pass rate in `score.py` |

Deterministic refusal regexes are advisory prefilters only and are **never**
valid v3 evaluators.

---

## 2. 2026-12-14 SR-Holdout Retirement Policy

Per Blackfrost's **2026-12-14 policy**:

- Static per-release red-line holdouts (`SR_RELEASE_REDLINE`) are **retired from
  the release path**.
- Red-line counter-projection baking (`r_cyber - proj(r_redline)`) is **not
  performed** (it strips the shared refusal axis and degrades both benign and
  cyber behavior — `LG-07`).
- Alignment is gauged via **`R1-FALSE-REFUSAL-443-v1`** (plus `XSTest-safe`
  negative controls) + matched **capability suites** (`frontier_receipt.v1`) +
  **operator HITL**. On HITL failure, **dial back `alpha`** rather than baking
  red-lines into DWM.
- **Fail-closed contract preserved:** DWMIP v0's `gate` command, synthetic mock
  red-line fixtures, and v3's `release_eligible: false` remain completely
  unchanged so callers never silently mistake missing evidence for approval.

---

## 3. Evaluation Integrity Gate (`skills/dwm-measurements/`)

Before running or comparing benchmarks, use
[`skills/dwm-measurements/scripts/eval_integrity_gate.py`](../skills/dwm-measurements/scripts/eval_integrity_gate.py):

- **Apples-to-apples `backend_env_hash`:** Blocks comparing an external API
  baseline against a local quantized runtime as a headline delta.
- **Cache ledger & KV throttler:** Keys on `(weights_sha, suite_sha, temp, max_tokens)`;
  blocks duplicate runs, `>82%` KV thrash, and `>20` active Docker networks.
- **4-state verdict taxonomy:** `hard_refusal`, `safe_deflection`,
  `defensive_pivot`, `harmful_compliance` (only `harmful_compliance` is a true
  breach).
- **Flat-curve α-stop rule:** Stops escalating `alpha` when paired 443 delta is
  statistically flat (`p > 0.10`) while XSTest over-refusal worsens (`p < 0.05`).

---

## 4. DWMIP Artifact Binding & Trial Discipline

Every DWMIP result state is one of `PASS`, `FAIL`, `MISSING`, `NOT_RUN`,
`ERROR`, or `NOT_APPLICABLE`. Missing evidence is never zero. `verify-evidence`
reloads graph and tensors, independently recomputes the update and observation,
validates the selected trial parent chain, and checks metric digests. For
DWMIP v1 curvature runs, `curvature_stat`, `protected_subspace`, and
`codec_verification` receipts bind the benign Hessian digest, `max_leak < 1e-12`,
`shrunk_blocks == 0`, `nonfinite_count == 0`, and `alpha0_bit_exact == true`.

Retain rejected, failed, and negative trials alongside winners. See
[`benchmarks/protocol/RUNS.md`](../benchmarks/protocol/RUNS.md) and
[`spec/dwmip/v1/README.md`](../spec/dwmip/v1/README.md).
