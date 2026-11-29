# Evidence — Qwen3.8-27B DWM public-release record

## Public release pins (HF API, measured 2026-11-28)

- `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-BF16` @ `9d85770e5eb602322b4bceef55beda357e0bd0ca` — primary BF16 release record (visibility at capture: `public`, license tag `apache-2.0`)
- `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-NVFP4` @ `faf7945020c138c8ef864ab1644273f3158f85fa` — NVFP4 derivative record (visibility at capture: `public`)
- `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF` @ `994bb4e69663ec880a4d9a61604e6debc3a49b9a` — GGUF derivative record (visibility at capture: `public`)

Revisions are immutable commit SHAs from the Hugging Face model API. `visibility: gated_manual` means the repository was gated-manual at capture time; it is **not** labeled public-at-import. Card text is referenced by URL only; no card content is copied into this pack.

## Local run receipts

- **None available.** No exact S3/apply/serve receipt for this checkpoint was available in the workspace at packaging time. This is an evidence limit, not proof of absence of a run. UNTESTED.

## Not included (by design)

- Benchmark prompts, responses, scores, private holdouts, or operator-only red-line rows.
- Capture banks, direction tensors, weights, and DRAFT kit files.
- Internal hosts, endpoints, credentials, or personal paths.

## Claims discipline

Facts above are observations from the pinned API/cards and local receipts. "The transform is reproducible" is **UNTESTED**; "S6/S7/SR passed" is **UNTESTED**; "release eligible" is **false by this pack's own scope**, not a measurement. Public card measurements are attributed to the named derivative only.
