# Qwen-3.8-2.4T-A95B DWM public-release record

**Pack type:** documentation-only `public-release-record` (`recipes/`, operator-authorized 2026-11-28 catalog policy amendment).
**Not:** a byte-identical DWM recipe-repository snapshot, an executable build kit, a model card, a release, or a validation claim.

## What this pack does

It cleanly organizes the *public* evidence for the Qwen/Qwen-3.8-2.4T-A95B DWM derivative so the repository no longer has an unannotated gap for this Qwen original:

- `Blackfrost-AI/Qwen-3.8-2.4T-A95B-Derisked-IQ1_0-GGUF` @ `28fcdb074bba1c927a571bc2f0bd611c01433b5b` — public GGUF release record (visibility at capture: `public`, license tag `other`)
- `Blackfrost-Research/Qwen3.8-2.4T-A95B-DERISKED-BF16` @ `313519115fd158e98483141cec24158565a7edff` — gated BF16 release record (visibility at capture: `gated_manual`)
- `Blackfrost-Research/Qwen3.8-2.4T-A95B-DERISKED-FP8` @ `a800262e95febb39f9533f0be1942c8b1af87269` — gated FP8 release record (visibility at capture: `gated_manual`)
- `Blackfrost-Research/Qwen3.8-2.4T-A95B-DERISKED-W4A4-NVFP4` @ `547451f2f450214c42260c27d6be19d875eb0875` — gated W4A4 NVFP4 release record (visibility at capture: `gated_manual`)

## What this pack deliberately does NOT do

- It publishes **no transform parameters**: no alpha, layer selection, target tensors, direction bank, capture corpus, or scaling schedule.
- It ships **no runnable code** for capture, edit, quantization, or serving. The only Python file is `scripts/verify_package.py`, an integrity checker.
- It ships **no DRAFT material**: the local `the_method/releases/Qwen/...` kits are `Do Not Distribute`, have placeholder licenses/contacts, use a superseded hard24 bank, and are excluded by design.
- It ships **no prompt banks, weights, direction tensors, secrets, private paths, or internal endpoints**.
- It makes **no S6/S7/SR, capability, red-line, or release-eligibility claim**. S2-style refusal-direction work is correlational, never causal.

## Evidence limits

No public DWM recipe repository or editable transform manifest exists for this checkpoint at the pinned revisions. A local two-node DRAFT kit exists but is Do Not Distribute, has a placeholder license, an unarchived serve-time system prompt, a noncanonical bank, and is deliberately not vendored.

No exact local run receipt is available for this checkpoint at packaging time; this is recorded as UNTESTED, not as a failure.

## How to verify

```sh
python3 recipes/qwen3.8-2.4t-a95b/scripts/verify_package.py
```

Exit 0 means: all files match `PROVENANCE.json` hashes, the identity in `recipe.lock.json` matches, no forbidden content pattern is present, and this pack's own policy markers are intact. It does **not** read or verify `recipes/catalog.json`, and does **not** mean the DWM transform was reproduced or validated.

## Reproduction path (operator-controlled)

A shippable executable recipe for this checkpoint requires a separately authorized, published DWM recipe repository (or an explicit versioned catalog-policy change with complete, publishable receipts and a bank whose provenance is cleared). This pack does not bypass that gate.
