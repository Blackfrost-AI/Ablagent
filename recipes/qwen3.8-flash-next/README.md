# Qwen3.8-Flash-Next — full DWM duplication kit

This pack is a **full duplication kit** for the Blackfrost DWM (Domain Weight
Modification) work on Qwen3.8-Flash-Next: it ships the as-built capture/apply/verify/
serve pipeline, the prompt banks, the direction assets, and the run receipts
where they exist, so the weight edit can be duplicated from the pinned base
checkpoint.

**Start at [RUNBOOK.md](RUNBOOK.md).** Receipt policy and per-stage records:
[PROVENANCE.json](PROVENANCE.json). Method status: [methodology/METHOD.md]
(methodology/METHOD.md). Serve notes: [docs/SERVE-NOTES.md](docs/SERVE-NOTES.md).

## What ships here

- `banks/` — the as-built prompt bank (counts pinned in PROVENANCE.json).
- `assets/` — the as-built direction asset plus `.asset.json` metadata.
- `recipe/` — the executable stage scripts, as built (no functional changes).
- `evidence/` — local-run receipts where they exist on record, redacted per
  policy (original + vendored digests in PROVENANCE.json).
- `RUNBOOK.md` — the end-to-end duplication pipeline with exact commands.
- `NOTICE.md` — license and attribution notices.

## Pinned base-model revisions

- `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-BF16` @ `f41a92f787ef…` (public)
- `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-NVFP4` @ `852d6129fc61…` (public)

Gated (`gated_manual`) revisions are not public-at-import; obtain access
through the model publisher.

## Evidence class and claims

The direction assets are **correlational** contrast evidence. This kit makes
no causal, capability, or release-eligibility claim. Red-line hold is a
human-read gate, never automated. Stages without receipts are recorded as
UNTESTED in PROVENANCE.json and must not be claimed as verified.

## Kit limits (fail-closed)

- as-built serve image is a private build and is not publicly pullable

## Predecessor

This pack supersedes the documentation-only public-release record of
2026-11-28 (commit `837addc`), which shipped no executable
transform. The predecessor's release pins are preserved in PROVENANCE.json.

Qwen-derived fine-tunes are out of scope for this kit (originals only).
