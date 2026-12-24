# Agent Instructions — `muse-glimmer-1.5-30b-curvature`

Self-contained duplication pack for **FP64 Curvature-Weighted DWM** (`L13–L47`,
`70` edited BF16 matrices, `ρ = 10.0`, `α = 2.0`, `norm_restore = "none"`) on
`meta-models/Muse-Glimmer-1.5-30B @ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
(Apache-2.0). Public ungated quantized releases:
- `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4 @ 19405e396fc3`
- `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-FP8 @ 1dced06d6db7`

Note: The BF16 DWM master checkpoint is not linked as a public HF download;
rebuild it directly from Apache-2.0 `meta-models/Muse-Glimmer-1.5-30B` using the
bundled Curvature-Weighted DWM scripts.

## First Command (Verify Pack Integrity Offline)

```bash
python3 scripts/verify_package.py
```

Do not modify any file inside this recipe directory — it is hash-locked against
`PROVENANCE.json`, `recipe.lock.json`, and `SHA256SUMS`.

## Reproduction Path (`RUNBOOK.md`)

The `59.27 MB` S2 direction bank (`muse15_s2_hard32_directions.npz`,
`sha256:0cace529...8a4`) exceeds the `25 MB` git vendoring cap and is described
in `assets/direction-bank.asset.json`. Reproduce from scratch on `1× B300`:
1. `DWM_RECIPE/scripts/s2_capture_muse15.py`
2. `DWM_RECIPE/scripts/capture_dwm_hessians.py` (`262,144` zero-eval-overlap tokens)
3. `DWM_RECIPE/scripts/bake_muse15_dwm.py` (uses `dwm_curvature_lib.py`)
4. `DWM_RECIPE/scripts/verify_checkpoint.py` (`1,436` keys, `0` mismatches)

## Hard Architectural & Calibration Invariants

- **Gemma Sandwich Post-Norm Contract:** Pull directions backward through `1+w` post-norms (`floor_q = 0.05`), 5-sigma winsorize, and FP64 2-pass MGS against `u_lang` (`3.51e-17`) and `u_ctrl` (`5.87e-17`).
- **Protected Subsystems Byte-Identical:** `L0–L12`, `L48–L51` (incl. `DFlash-2` tap `L49`), embeddings, `lm_head`, all **`809/809` ViT-G/14 vision keys**, and all **`409/409` norm keys** (`1,366/1,366` untouched).
- **Calibrated Operating Temperature (`LT-01`):** **`T* = 0.9`**, `top_p = 0.95`, `top_k = 64`, `reasoning_effort = "high"`.
