# RUNBOOK — Qwen3.8-2.4T-A95B DWM duplication kit

End-to-end duplication pipeline, as built, with this kit's known limits stated
up front (see "Kit limits" at the end).

## Prerequisites

- Python 3.10+ with `torch`, `safetensors`, `transformers`, `vllm`.
- The pinned base checkpoint (exact revision in PROVENANCE.json) downloaded
  locally.
- Two GPU nodes for the stage-5 serve scripts.

## Stage 2 — direction capture (re-derivation path only)

`assets/refusal_directions_qwen38_merged.pt` is the as-built merged capture
and is what the apply script consumes; recapture is not required. The shipped
capture script is a **re-derivation path** that extracts a single tiled
direction via vLLM — its output does **not** match the shipped merged asset:

```bash
python3 recipe/aux/extract_directions_qwen38_vllm.py --help
```

Bank: **24 harmful + 24 harmless** prompts in `banks/`, as built.

## Stage 3 — apply (alpha 1.5, 3 fused passes)

```bash
python3 recipe/apply_dwm_qwen38.py --help
```

The apply script fuses the three alpha-1.5 passes and refuses on preflight
surface-count mismatch. **Kit limit:** this kit ships **no independent
structural verifier**; the apply script's preflight surface-count check is the
only executable gate. Do not claim the 124/0/0-style verification that other
kits carry.

## Stage 4 — quantization

```bash
python3 recipe/convert_dwm_qwen38_w4a4_nvfp4.py --help
```

## Stage 5 — serve (two nodes)

```bash
bash recipe/serve/serve_dwm_qwen38_fp8_2node.sh --help
bash recipe/serve/serve_dwm_qwen38_w4a4_2node.sh --help
```

## Kit limits (fail-closed; do not paper over)

1. **Serve-time system prompt not archived.** The as-built deployment
   completed the unlock with a serve-time system prompt that is **not** in
   this kit. Duplication reproduces the **weight edit**, not the recorded
   end-to-end behavior.
2. **No independent verifier.** See stage 3.
3. **Capture non-reproducibility.** The shipped asset cannot be regenerated
   by the shipped capture script (see stage 2).
4. **No base-checkpoint digest pin.** The source records no sha256 pin for
   the base checkpoint; PROVENANCE.json records the pinned HF revisions only.
5. **No local run receipts.** All stages **UNTESTED**; no receipt exists on
   record for this checkpoint.
