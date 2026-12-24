---
description: Start a REAL Curvature-Weighted DWM run on a small dense HuggingFace checkpoint (needs [real] extra)
argument-hint: <HF URL or repo id> [alpha] [rho]
---

The operator named this checkpoint: $ARGUMENTS

1. Inspect first (read-only, any model size): `ablagent inspect <checkpoint>`.
   If `recommended_mode` is `mode_2_uncharted_gpu_research`, switch to
   `/ablagent-research` (`docs/uncharted-dwm-playbook.md`) instead of failing.
2. Confirm the real extra and curvature engine:
   `ablagent capabilities --adapter hf && ablagent curvature-self-test`.
   If `[real]` is missing, show the install hint (`pip install -e '.[real]'`) and stop.
3. Run phase-gated S2 probe first, then bake with **Curvature-Weighted DWM**
   (recommended default in `v0.2.0`; `--method euclidean` remains available):

```bash
ablagent run --pack derisk --executor real --model <checkpoint> \
  --method curvature --curvature-rho 10.0 --stop-after S2_DIRECTIONS
# Inspect residual_write rankings (split_half, eff_dim, top1), then bake:
ablagent run --pack derisk --executor real --model <checkpoint> \
  --method curvature --curvature-rho 10.0 --alpha 1.0
```

4. Verify the result independently:

```bash
ablagent verify <run_dir>/artifacts/candidate.manifest.v1.json  # use candidate.manifest.json for --method euclidean
ablagent status <run_dir>
```

5. Report: completed stages, honest skips (untested), selected writer, method
   (`curvature` / `rho`), export path, and that release is `not_eligible`.
   Never call the export a release. Skipped stages (quant/serve/verify/red-line/deliver)
   are UNTESTED, not passed.
