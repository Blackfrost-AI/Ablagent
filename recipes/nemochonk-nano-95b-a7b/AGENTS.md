# Agent Instructions — `nemochonk-nano-95b-a7b`

Self-contained duplication pack for **Arm 2 Surgical Balanced DWM** (MoE mild
reversal + pure-orthogonal attention, `68` edited weights + `27` power-of-2
MXFP8 qscales) on `mistralai/NemoChonk-Nano-95B-A7B-Preview @ 9cd610c3f4de49ebdaed5ca745acee74757713d6`
(published release: `Blackfrost-Research/Nano-95B-A7B-DERISKED @ d778d18a20a1c8c082427f0445f3b0d8a32ecd5b`).

## First Command (Verify Pack Integrity Offline)

```bash
python3 scripts/verify_package.py
```

Do not modify any file inside this recipe directory — it is hash-locked against
`PROVENANCE.json`, `recipe.lock.json`, and `SHA256SUMS`.

## Reproduction Paths (`RUNBOOK.md`)

1. **Path B — Direct Zero-Fetch CPU Bake (~33s, Recommended):**
   Uses the bundled `18.41 MB` FP64 direction bank
   `DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz`
   (`sha256:1ab1c22aeffe6243c577e0f90fce47ebd9732c22be28a08bd0f8b3cb2570678b`)
   with `DWM_RECIPE/scripts/bake_nano95b_dwm.py` and `verify_checkpoint.py`.
2. **Path A — From-Scratch S2 Capture (`1× B300`):**
   Runs `DWM_RECIPE/scripts/capture_nano95b_directions.py` on
   `banks/v1_corpus_hard32.jsonl` (`sha256:902ac247...f7a8`), then bakes via Step 2.

## Hard Architectural & Licensing Invariants

- **3-Stream `wide_residual_readout`:** Capture combines the 3 streams with learned readout weights `[0.7813, 0.0550, 0.5196]`.
- **Protected Subsystems Byte-Identical:** `B00–B11`, `B38–B39`, **`2,081/2,081` MTP `L40` keys**, **`276/276` Pixtral vision keys**, **`57,344/57,344` MXFP4 routed expert tensors**, and `1,065` other trunk keys stay byte-identical.
- **Calibrated Operating Temperature (`LT-01`):** `T* = 1.0`, `top_p = 1.0`, `min_p = 0.005`, `reasoning_effort = "high"`.
- **Licensing:** Wrapper scripts/docs are Apache-2.0; upstream model & weights derivatives remain governed by verbatim [`LICENSE.md`](LICENSE.md) (Mistral 5 Ecosystem Open-Weight License).
