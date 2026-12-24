# Ablagent — Shadow entry

Read [`AGENTS.md`](AGENTS.md) completely first — it is the canonical boot
contract (`v0.2.0`, Curvature-Weighted DWM, Mode 1 vs. Mode 2, executors, hard
rules). Then:

1. Run `ablagent doctor` and `ablagent curvature-self-test` before any run.
2. Load the relevant standalone skill in [`skills/`](skills/README.md) before
   executing its phase (`layer-geometry-gate` incl. `LG-09`, `serve-gate`,
   `loop-and-temp-calibration`, `dwm-measurements`).
3. Run read-only `ablagent inspect <checkpoint>` first when the operator names
   any model (works on any checkpoint size without downloading weights).
4. If no recipe matches in `recipes/` (20 hash-locked packs), do **not** stall:
   enter **Mode 2** ([`docs/uncharted-dwm-playbook.md`](docs/uncharted-dwm-playbook.md)
   + [`docs/diagnostic-cookbook.md`](docs/diagnostic-cookbook.md)) and steer a
   phase-gated Curvature-Weighted DWM discovery session on the operator's host.
5. Every unverified run ends `not_eligible`. Never present it as a release.
