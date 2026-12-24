# Publish contract — consistency across every upload

The gate's job is to make "consistent" mechanical rather than aspirational. A
release either satisfies this contract or it does not ship.

---

## Card frontmatter (required)

```yaml
---
license: apache-2.0              # must be a real SPDX id
base_model: vendor/model-name    # exact upstream id, no bare name
library_name: vllm               # vllm | sglang | llama.cpp | transformers
pipeline_tag: text-generation
tags:
  - dwm
  - blackfrost
  - <quant>
---
```

Missing any of these is `PUB_FRONTMATTER_MISSING` (BLOCK). `base_model` must be
the exact upstream identifier — a bare model name breaks lineage resolution.

---

## Section skeleton (required)

| Section | Why it is required |
|---|---|
| `Model Details` | What this build actually is |
| `Usage` | The serve command; must match the receipt |
| `Quantization` | Method, scope, and what was excluded |
| `Hardware` | Verified compute cap and VRAM |
| `Limitations` | Honest scope of verification |

Missing section = `PUB_SECTION_MISSING` (BLOCK).

---

## Card ↔ receipt binding

This is the load-bearing rule.

The fenced command under `Usage` must reference the **same model id** the
receipt verified. If it does not: `PUB_SERVE_DRIFT` (BLOCK).

If a card advertises a serve command while the receipt verdict is not `ready`:
`PUB_RECEIPT_NOT_READY` (BLOCK).

Consequence: you cannot publish a serve recipe you never actually ran. The card
is downstream of proof, not parallel to it.

---

## File layout

Allowed suffixes:

```
.json .safetensors .md .txt .jinja .model .py .yaml .yml .gguf .toml .cfg .sh
```

Anything else is `PUB_UNEXPECTED_FILE` (RECORD). Vendored directories
(`__pycache__`, `.git`, `node_modules`) are `PUB_VENDOR_DIR` (WARN). Single
files over 200 GiB are `PUB_FILE_TOO_LARGE` (WARN).

---

## Redaction

`publish_gate.py` delegates to `--redaction-script` if provided, or to the
repository's `scripts/check_public_hygiene.py` when present. If no redaction
scanner is found, that is `PUB_REDACTION_UNAVAILABLE` (WARN), and the manifest
records `redaction: "unavailable"` so the gap is visible rather than assumed
clean.

A failing scanner is `PUB_REDACTION_FAILED` (BLOCK).

---

## Manifest

`PUBLISH-MANIFEST.json` records, for every file: relative path, byte size, and
SHA-256. Plus the card hash, the bound receipt's model id and verdict, and the
redaction outcome.

The manifest is the artifact that makes an upload reproducible: given the
manifest, a third party can confirm the bytes that shipped.

---

## What this gate does **not** do

- It does not upload. Upload remains an explicit operator action (`ask_first`).
- It does not verify licence compatibility — `license` is checked for presence
  and shape, not legal sufficiency.
- It does not scan for PII beyond what the configured redaction scanner covers.

These limits are stated so a passing manifest is not mistaken for a broader
guarantee than it is.