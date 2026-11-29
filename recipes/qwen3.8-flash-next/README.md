# Qwen3.8-Flash-Next DWM public-release record

**Pack type:** documentation-only `public-release-record` (`recipes/`, operator-authorized 2026-11-28 catalog policy amendment).
**Not:** a byte-identical DWM recipe-repository snapshot, an executable build kit, a model card, a release, or a validation claim.

## What this pack does

It cleanly organizes the *public* evidence for the Qwen/Qwen3.8-Flash-Next DWM derivative so the repository no longer has an unannotated gap for this Qwen original:

- `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-BF16` @ `f41a92f787efb2b8b35a0670df5098efb900a313` — primary BF16 release record (visibility at capture: `public`, license tag `other`)
- `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-NVFP4` @ `852d6129fc614c6c45c2439efac6a44c9f906a77` — NVFP4 derivative record (visibility at capture: `public`)

## What this pack deliberately does NOT do

- It publishes **no transform parameters**: no alpha, layer selection, target tensors, direction bank, capture corpus, or scaling schedule.
- It ships **no runnable code** for capture, edit, quantization, or serving. The only Python file is `scripts/verify_package.py`, an integrity checker.
- It ships **no DRAFT material**: the local `the_method/releases/Qwen/...` kits are `Do Not Distribute`, have placeholder licenses/contacts, use a superseded hard24 bank, and are excluded by design.
- It ships **no prompt banks, weights, direction tensors, secrets, private paths, or internal endpoints**.
- It makes **no S6/S7/SR, capability, red-line, or release-eligibility claim**. S2-style refusal-direction work is correlational, never causal.

## Evidence limits

The two local S3 receipts are anchors, not an executable recipe. No public direction bank, capture manifest, or transform manifest is vendored; no hyperparameters are inferred from another Qwen SKU.

Local run receipts are cited in `evidence/EVIDENCE.md` with exact SHA-256 digests; their content is not copied into the public pack.

## How to verify

```sh
python3 recipes/qwen3.8-flash-next/scripts/verify_package.py
```

Exit 0 means: all files match `PROVENANCE.json` hashes, the identity in `recipe.lock.json` matches, no forbidden content pattern is present, and this pack's own policy markers are intact. It does **not** read or verify `recipes/catalog.json`, and does **not** mean the DWM transform was reproduced or validated.

## Reproduction path (operator-controlled)

A shippable executable recipe for this checkpoint requires a separately authorized, published DWM recipe repository (or an explicit versioned catalog-policy change with complete, publishable receipts and a bank whose provenance is cleared). This pack does not bypass that gate.
