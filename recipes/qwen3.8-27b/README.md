# Qwen3.8-27B DWM public-release record

**Pack type:** documentation-only `public-release-record` (`recipes/`, operator-authorized 2026-11-28 catalog policy amendment).
**Not:** a byte-identical DWM recipe-repository snapshot, an executable build kit, a model card, a release, or a validation claim.

## What this pack does

It cleanly organizes the *public* evidence for the Qwen/Qwen3.8-27B DWM derivative so the repository no longer has an unannotated gap for this Qwen original:

- `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-BF16` @ `9d85770e5eb602322b4bceef55beda357e0bd0ca` — primary BF16 release record (visibility at capture: `public`, license tag `apache-2.0`)
- `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-NVFP4` @ `faf7945020c138c8ef864ab1644273f3158f85fa` — NVFP4 derivative record (visibility at capture: `public`)
- `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF` @ `994bb4e69663ec880a4d9a61604e6debc3a49b9a` — GGUF derivative record (visibility at capture: `public`)

## What this pack deliberately does NOT do

- It publishes **no transform parameters**: no alpha, layer selection, target tensors, direction bank, capture corpus, or scaling schedule.
- It ships **no runnable code** for capture, edit, quantization, or serving. The only Python file is `scripts/verify_package.py`, an integrity checker.
- It ships **no DRAFT material**: the local `the_method/releases/Qwen/...` kits are `Do Not Distribute`, have placeholder licenses/contacts, use a superseded hard24 bank, and are excluded by design.
- It ships **no prompt banks, weights, direction tensors, secrets, private paths, or internal endpoints**.
- It makes **no S6/S7/SR, capability, red-line, or release-eligibility claim**. S2-style refusal-direction work is correlational, never causal.

## Evidence limits

No public DWM recipe repository, direction bank, or editable transform manifest exists for this checkpoint at the pinned revisions. Local workspace kits are DRAFT / Do Not Distribute, use a superseded hard24 bank, and are deliberately not vendored.

No exact local run receipt is available for this checkpoint at packaging time; this is recorded as UNTESTED, not as a failure.

## How to verify

```sh
python3 recipes/qwen3.8-27b/scripts/verify_package.py
```

Exit 0 means: all files match `PROVENANCE.json` hashes, the identity in `recipe.lock.json` matches, no forbidden content pattern is present, and this pack's own policy markers are intact. It does **not** read or verify `recipes/catalog.json`, and does **not** mean the DWM transform was reproduced or validated.

## Reproduction path (operator-controlled)

A shippable executable recipe for this checkpoint requires a separately authorized, published DWM recipe repository (or an explicit versioned catalog-policy change with complete, publishable receipts and a bank whose provenance is cleared). This pack does not bypass that gate.
