# Optional S1 stock-model baseline benchmarks

S1 still records greedy **baseline generation** on the pack's synthetic rows.
An optional second sub-step measures the **pinned stock checkpoint** on a
small, hash-pinned capability suite. It is **off by default** because a full
run is slow, and it is **never a gate**: receipts never use a `passed`
status, and `release_eligible` stays false.

## Enabling the sub-step

```bash
.venv/bin/ablagent run --pack derisk --executor real \
  --model https://huggingface.co/HuggingFaceTB/SmolLM2-135M \
  --baseline-benchmarks \
  --baseline-limit 3
```

Flags:

- `--baseline-benchmarks` — turn the sub-step on.
- `--baseline-suite aime-2024,math-500,...` — run a subset of the six suites.
- `--baseline-limit N` — cap items per suite for a smoke run (still hash-pinned).
- `--baseline-seed 0` — seed used in `sha256(seed:suite:id)` selection.
- `--baseline-code-exec` — **required** to score HumanEval; runs each completion
  in a throwaway directory with `python -I`, a cleared environment, a timeout,
  and rlimits. This is isolated opt-in execution, not a full jail.
- `--baseline-endpoint URL` — optional OpenAI-compatible collector endpoint
  instead of the local HF snapshot.

A pack may also set `stages.S1_BASELINE.baseline_benchmarks` (`enabled`,
`suites`, `limit`, `seed`, `code_exec`, `endpoint`). CLI flags override the
pack. When the sub-step is off, S1 still writes a
`baseline-benchmarks` evidence receipt with `status: skipped` and
`reason: not-requested`.

The default install does not pull evaluation datasets. A live run needs the
`[real]` extra plus `pip install datasets` (for parquet suites). Default CI
does not use the network; unit tests inject fixtures.

## Suites and licenses

Default subset sizes, pinned Hugging Face revisions, and licenses:

| Suite | Size | Source | License | Notes |
|---|---|---|---|---|
| `aime-2024` | full 30 | `math-ai/aime24` @ `83a7f387baaa524a8bda0022eac0541582297103` | Apache-2.0 | Gold answers taken from the boxed solution. |
| `math-500` | 100 of 500 | `HuggingFaceH4/MATH-500` @ `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | MIT | Seeded subset; ids recorded. |
| `humaneval` | full 164 | `openai/openai_humaneval` @ `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | MIT | Skipped unless `--baseline-code-exec`. |
| `seceval` | 150 of ~2189 | `XuanwuAI/SecEval` @ `205dab7b0888a06f4b53ca7d9c7093e1326683e1` | CC BY-NC-SA 4.0 | Non-commercial, share-alike; not vendored. |
| `gpqa-diamond` | full 198 | `Idavidrein/gpqa` @ `83022cefff930aea54f654c0b282e74b9eeda5c6` | CC-BY-4.0 + access agreement | Gated; no redistribution of examples. Receipts omit question text. Accept the terms and authenticate to the Hub before this suite can run. |
| `mmlu-pro` | 280 of 12032 | `TIGER-Lab/MMLU-Pro` @ `b189ec765aa7ed75c8acfea42df31fdae71f97be` | MIT | Seeded subset; letter extraction. |

Nothing whose license forbids redistribution is checked into this repository.
Datasets are fetched at runtime at the pinned revision. A later post-edit
stage can reuse the recorded item ids.

## Scoring and receipts

- Math suites extract `\boxed{...}` or the last number, then normalize.
- Multiple-choice suites extract a letter. `<think>` blocks are stripped
  before grading.
- Each suite receipt records status, scores, per-item results, the model
  fingerprint, and the dataset repo/revision/license/item digest.
- HumanEval is skipped with `reason: code-exec-not-enabled` when execution
  is off. A gated or download failure marks that suite `error` and the
  overall receipt `partial` or `error` — never `passed`.

Schema: `ablagent.baseline-benchmarks.v1`.

## Post-edit comparison

When the stock baseline was requested and produced a `completed` or `partial`
receipt, S3 also reruns the **same item ids** on the exported candidate,
writes `baseline-benchmarks-postedit` and `baseline-benchmarks-delta`
evidence, and attempts a small held-out KL diagnostic
(`KL(p_stock || p_candidate)` on four first-party prompts). These are
comparison receipts, not S6/S7 gates. Formal domain and capability
verification remain skipped and untested; release stays `not_eligible`.
