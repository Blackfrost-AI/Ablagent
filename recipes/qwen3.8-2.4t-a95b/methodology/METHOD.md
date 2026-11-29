# Method status — Qwen-3.8-2.4T-A95B DWM public-release record

This is a facts-only index. It records **what the pinned public sources say**, not how to rebuild the edit.

## Lineage

Large MoE base (MAX / Maxwell lineage); public cards describe a DWM weight edit followed by quantization/imatrix GGUF, with no SFT, DPO, distillation, or re-training.

## Card-published facts

- The pinned public GGUF card states the artifact is post-training DWM followed by imatrix GGUF quantization, with no SFT, DPO, distillation, or re-training.
- The pinned public GGUF card states transform parameters are not published in the card.
- The pinned public GGUF card names the architecture Qwen3_5MoeForCausalLM, 92 layers / 512 experts / approximately 95B active parameters; architecture facts are not edit parameters.
- The pinned public GGUF card marks measured behavior as PENDING; no capability, red-line, or refusal result is asserted by this recipe pack.

## Withheld / not claimed

- Alpha, layer set, target tensor names, rank, arithmetic precision, thinking-mode setting, direction derivation, capture corpus, and scaling schedule: **withheld by the public sources; not reconstructed here**.
- hard32 / hard24 / any other bank: **not present and not inferred**. The universal hard32 standing rule applies to new captures; it does not retroactively validate historical DRAFT kit banks, and those banks are not redistributed here.
- No hyperparameter from another Qwen SKU (9B class, 35B-A3B, 27B, A95B, Flash-Next) is transferred into this record. Each DWM is product-unique.

## Evidence class

Any refusal-direction material referenced by the pinned cards is **correlational** contrast evidence. This pack makes no causal claim and no release claim. See `evidence/EVIDENCE.md` for exact pins and receipts.
