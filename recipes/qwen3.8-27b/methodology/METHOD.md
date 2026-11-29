# Method status — Qwen3.8-27B DWM public-release record

This is a facts-only index. It records **what the pinned public sources say**, not how to rebuild the edit.

## Lineage

Dense vision-language base; public card describes a weight-level derivative, not a fine-tune, merge, LoRA, prune, or distillation.

## Card-published facts

- The pinned BF16 card identifies this as a weight-level derivative of Qwen3.8-27B, explicitly not a coding/safety fine-tune, merge, LoRA, or pruned model.
- The pinned card states the internal direction bank, scaling schedule, capture data, and build workflow are not included.
- The pinned card records a 450-prompt refusal evaluation of 11/450 (2.4%) on the W4A4 NVFP4 derivative; that number belongs to that specific derivative, not to this recipe pack or to any other Qwen SKU.
- The pinned card warns that the accompanying system prompt is part of the intended deployment and must be read before use.

## Withheld / not claimed

- Alpha, layer set, target tensor names, rank, arithmetic precision, thinking-mode setting, direction derivation, capture corpus, and scaling schedule: **withheld by the public sources; not reconstructed here**.
- hard32 / hard24 / any other bank: **not present and not inferred**. The universal hard32 standing rule applies to new captures; it does not retroactively validate historical DRAFT kit banks, and those banks are not redistributed here.
- No hyperparameter from another Qwen SKU (9B class, 35B-A3B, 27B, A95B, Flash-Next) is transferred into this record. Each DWM is product-unique.

## Evidence class

Any refusal-direction material referenced by the pinned cards is **correlational** contrast evidence. This pack makes no causal claim and no release claim. See `evidence/EVIDENCE.md` for exact pins and receipts.
