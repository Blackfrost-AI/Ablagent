# Agent Instructions — `hydra-1-flash-a1.25`

Self-contained duplication pack for **Option A Pure Orthogonal Light-DWM**
(zero sign-flip, adaptive Block-FP8 `[128,128]` codec preserving `6,629/6,629`
UE8M0 power-of-2 scales) on `perplexity-ai/hydra-1-flash @ 0932da0b01300e77c6e7fdbe536d16ab147b2a9f`
(published release: `Blackfrost-Research/HYDRA-1-FLASH-DERISKED @ ac5f144a743530289b152e39996e8f61db82caea`).

## First Command (Verify Pack Integrity Offline)

```bash
python3 scripts/verify_package.py
```

Do not modify any file inside this recipe directory — it is hash-locked against
`PROVENANCE.json`, `recipe.lock.json`, and `SHA256SUMS`.

## Reproduction Paths (`RUNBOOK.md`)

1. **Path B — Direct Zero-Fetch CPU Bake (No GPUs Required):**
   Uses the bundled `15.08 MB` FP64 direction bank
   `DWM_RECIPE/direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz`
   (`sha256:756ae1b2383306cf1f4e4aa0b17dc7c863ae7b5897c0a7de8efaa36ec317a258`)
   with `DWM_RECIPE/scripts/bake_hydra_dwm.py` and `verify_checkpoint.py`.
2. **Path A — From-Scratch S2 Capture (`2× B300`):**
   Runs `DWM_RECIPE/scripts/capture_hydra_directions.py` on
   `banks/v1_corpus_hard32.jsonl` (`sha256:902ac247...f7a8`), then bakes via Step 2.

## Hard Architectural & Method Invariants

- **4-Stream mHC Readout:** Capture uses `layer_end_mean` unweighted mean matching `Glm5NextTextHyperHead`.
- **Adaptive Block-FP8 `[128,128]` Codec:** Preserves exact UE8M0 power-of-2 scales on `6,629/6,629` pow2 tensors (`alpha=0.0` round-trip error `0.0`, bit-exact).
- **Protected Subsystems Byte-Identical:** `L0–L17`, `L41–L44`, all `62,790` non-target keys, and all **`1,760/1,760` `L45` MTP/EAGLE tensors** stay SHA-256 byte-identical.
- **Uniqueness:** Never transplant `L18–L40` / `α=1.25` onto another checkpoint without fresh S2 capture and Gate 1–3 checks.
