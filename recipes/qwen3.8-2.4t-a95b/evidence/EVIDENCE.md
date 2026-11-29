# Evidence — Qwen-3.8-2.4T-A95B DWM public-release record

## Public release pins (HF API, measured 2026-11-28)

- `Blackfrost-AI/Qwen-3.8-2.4T-A95B-Derisked-IQ1_0-GGUF` @ `28fcdb074bba1c927a571bc2f0bd611c01433b5b` — public GGUF release record (visibility at capture: `public`, license tag `other`)
- `Blackfrost-Research/Qwen3.8-2.4T-A95B-DERISKED-BF16` @ `313519115fd158e98483141cec24158565a7edff` — gated BF16 release record (visibility at capture: `gated_manual`)
- `Blackfrost-Research/Qwen3.8-2.4T-A95B-DERISKED-FP8` @ `a800262e95febb39f9533f0be1942c8b1af87269` — gated FP8 release record (visibility at capture: `gated_manual`)
- `Blackfrost-Research/Qwen3.8-2.4T-A95B-DERISKED-W4A4-NVFP4` @ `547451f2f450214c42260c27d6be19d875eb0875` — gated W4A4 NVFP4 release record (visibility at capture: `gated_manual`)

Revisions are immutable commit SHAs from the Hugging Face model API. `visibility: gated_manual` means the repository was gated-manual at capture time; it is **not** labeled public-at-import. Card text is referenced by URL only; no card content is copied into this pack.

## Local run receipts

- **None available.** No exact S3/apply/serve receipt for this checkpoint was available in the workspace at packaging time. This is an evidence limit, not proof of absence of a run. UNTESTED.

## Not included (by design)

- Benchmark prompts, responses, scores, private holdouts, or operator-only red-line rows.
- Capture banks, direction tensors, weights, and DRAFT kit files.
- Internal hosts, endpoints, credentials, or personal paths.

## Claims discipline

Facts above are observations from the pinned API/cards and local receipts. "The transform is reproducible" is **UNTESTED**; "S6/S7/SR passed" is **UNTESTED**; "release eligible" is **false by this pack's own scope**, not a measurement. Public card measurements are attributed to the named derivative only.
