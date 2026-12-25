# Ablagent — Claude Code entry

Read [`AGENTS.md`](AGENTS.md) completely first — it is the canonical boot
contract (`v0.2.0`, Curvature-Weighted DWM, Mode 1 vs. Mode 2, executors, hard
rules). Then:

1. Run `ablagent doctor` and `ablagent curvature-self-test` before any run.
2. Load the relevant standalone skill in [`skills/`](skills/README.md) before
   executing its phase (`layer-geometry-gate` incl. `LG-09`, `serve-gate`,
   `loop-and-temp-calibration`, `dwm-measurements`).
3. Always run read-only `ablagent inspect <checkpoint>` first when the operator
   names any model (works on any checkpoint size without downloading weights).
4. If no recipe matches in `recipes/` (22 hash-locked packs), do **not** stall:
   enter **Mode 2** ([`docs/uncharted-dwm-playbook.md`](docs/uncharted-dwm-playbook.md)
   + [`docs/diagnostic-cookbook.md`](docs/diagnostic-cookbook.md)) and drive a
   phase-gated Curvature-Weighted DWM discovery loop with the operator.
5. Prefer `--method curvature --curvature-rho 10.0` (with `--stop-after S2_DIRECTIONS`
   first to audit geometry) on small dense CPU runs; never present an
   unverified export as a release.

Slash commands in `.claude/commands/`: `/ablagent-research` (uncharted models),
`/ablagent-run` (small dense CPU real path), `/ablagent-doctor`, `/ablagent-demo`.
