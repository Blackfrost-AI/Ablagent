---
description: Start a REAL DWM run on a HuggingFace checkpoint (needs [real] extra)
argument-hint: <HF URL or repo id> [alpha]
---

The operator named this checkpoint: $ARGUMENTS

1. Inspect first (read-only, any model size): `ablagent inspect <checkpoint>`.
   If `recommended_mode` is `mode_2_uncharted_gpu_research`, switch to
   `/ablagent-research` (`docs/uncharted-dwm-playbook.md`) instead of failing.
2. Confirm the real extra: `ablagent capabilities --adapter hf`. If it fails,
   show the install hint (`pip install 'ablagent[real]'`) and stop.
3. Run phase-gated S2 probe first, or run full small-dense CPU slice:

```bash
ablagent run --pack derisk --executor real --model <checkpoint> --stop-after S2_DIRECTIONS
# Inspect residual_write rankings (split_half, eff_dim, top1), then bake:
ablagent run --pack derisk --executor real --model <checkpoint> --alpha 1.0
```

3. Verify the result independently:

```bash
ablagent verify <run_dir>/artifacts/candidate.manifest.json
ablagent status <run_dir>
```

4. Report: completed stages, honest skips (untested), selected writer, export
   path, and that release is `not_eligible`. Never call the export a release.
   Skipped stages (quant/serve/verify/red-line/deliver) are UNTESTED, not passed.