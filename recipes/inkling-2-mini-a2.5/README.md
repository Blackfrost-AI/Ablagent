# Inkling-2-Mini Derisked — DWM recipe pack (α2.5)

Immutable snapshot of the DWM recipe kit published with
[`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)
(HF revision `c352150a…`). Vendored from the repo's worked example, which is
byte-identical to that revision. Read `recipes/README.md` for the library policy.

## What this recipe is

- **Base:** `thinkingmachines/Inkling-2-Mini`
- **Method:** hard32 refusal-direction capture and per-pass consensus column
  orthogonalization on `attn.wo_ud.weight` (`self_attn.o_proj.linear` after the
  pure-rename load conversion), layers 9–18, α 2.5, 1 pass, BF16 arithmetic.
- **Quantization:** W4A8 NVFP4 (routed experts only) on the modified checkpoint.
- **Run:** `20261120-inkling2-mini-s0-s2` (closed 2026-11-22).

| Artifact | File |
|---|---|
| Runbook (S0→S5 gates) | `DWM_RECIPE/RUNBOOK.md` |
| Hard32 corpus | `DWM_RECIPE/scripts/v1_corpus_hard32.jsonl` |
| S2 capture script | `DWM_RECIPE/scripts/s2_capture_directions.py` |
| Capture metadata (32 pairs / 64 rows) | `DWM_RECIPE/s2-capture/capture-metadata.json` |
| Direction battery manifest | `DWM_RECIPE/s2-capture/direction-battery.json` |
| S2 summary receipt | `DWM_RECIPE/s2-capture/s2-summary.json` |
| S3 edit script | `DWM_RECIPE/scripts/s3_derisk_edit.py` |
| S3 edit receipt (α2.5, 10 edits) | `DWM_RECIPE/s3-edit-receipt-a25.json` |
| S3 gate metrics script | `DWM_RECIPE/scripts/s3_gate_metrics.py` |
| S3 verify script | `DWM_RECIPE/scripts/s3_verify.py` |
| Serving instructions | `deployment-kit/SERVE.md` + `scripts/serve.sh` |
| Agent instructions | `deployment-kit/AGENT_INSTRUCTIONS.md` |
| License / attribution | `NOTICE.md` |

## Integrity

`python3 scripts/verify_package.py` re-hashes every vendored file against
`recipe.lock.json`, checks the byte-identity precondition against the worked
example, enforces the method constants (α2.5, layers 9–18, `wo_ud` surface,
32/64 capture geometry, hard32 corpus digest, direction/battery digests), and
scans for private patterns. Exit 0 = pack intact.

## Fetch-only asset

`DWM_RECIPE/s2-capture/raw-capture.npz` (79 MB per-prompt residual capture) is
NOT vendored — descriptor at `assets/raw-capture.asset.json` points at the HF
kit. Fetched on explicit request only; required for audit, not execution.

## Not vendored by design

Weights (BF16 shard), tokenizer/configuration sidecars, banner image, and the HF
model card — all are published on the HF release itself.
