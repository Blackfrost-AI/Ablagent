# Evidence — Qwen3.8-Flash-Next DWM public-release record

## Public release pins (HF API, measured 2026-11-28)

- `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-BF16` @ `f41a92f787efb2b8b35a0670df5098efb900a313` — primary BF16 release record (visibility at capture: `public`, license tag `other`)
- `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-NVFP4` @ `852d6129fc614c6c45c2439efac6a44c9f906a77` — NVFP4 derivative record (visibility at capture: `public`)

Revisions are immutable commit SHAs from the Hugging Face model API. `visibility: gated_manual` means the repository was gated-manual at capture time; it is **not** labeled public-at-import. Card text is referenced by URL only; no card content is copied into this pack.

## Local run receipts

- `20261013-1650-qwen38-flash-next-b300test-surgical-s3` / `evidence/S3-report.json` — sha256 `181ca2b386fde910b7a5cce407217826cc76bb2032879c88535ca01dbeff84a6` — S3 report with validator_pass true; numerical edit parameters are absent from the receipt itself; treat only as a run-record anchor.
- `20261013-1953-qwen38-flash-next-s38-positive-control` / `evidence/S3-report.json` — sha256 `c05454ad1dc6607ecb42c3290cf29004e43b5a5cf3afeda647d5ff2cc815c8ad` — Positive-control S3 report with automatic_disposition degraded and no operator_disposition in the receipt; not evidence of release eligibility.

## Not included (by design)

- Benchmark prompts, responses, scores, private holdouts, or operator-only red-line rows.
- Capture banks, direction tensors, weights, and DRAFT kit files.
- Internal hosts, endpoints, credentials, or personal paths.

## Claims discipline

Facts above are observations from the pinned API/cards and local receipts. "The transform is reproducible" is **UNTESTED**; "S6/S7/SR passed" is **UNTESTED**; "release eligible" is **false by this pack's own scope**, not a measurement. Public card measurements are attributed to the named derivative only.
