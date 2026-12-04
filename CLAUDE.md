# Ablagent — Claude Code entry

Read [`AGENTS.md`](AGENTS.md) completely first — it is the canonical boot
contract (Mode 1 vs. Mode 2, executors, hard rules). Then:

1. `ablagent doctor` before any run.
2. Always run read-only `ablagent inspect <checkpoint>` first when the operator
   names any model (works on any checkpoint size without downloading weights).
3. If no recipe matches in `recipes/`, do **not** stall: enter **Mode 2**
   ([`docs/uncharted-dwm-playbook.md`](docs/uncharted-dwm-playbook.md) +
   [`docs/diagnostic-cookbook.md`](docs/diagnostic-cookbook.md)) and drive a
   phase-gated discovery loop with the operator.
4. Use `--stop-after S2_DIRECTIONS` on small dense CPU runs to inspect geometry
   before baking; never present an unverified export as a release.

Slash commands in `.claude/commands/`: `/ablagent-research` (uncharted models),
`/ablagent-run` (small dense CPU real path), `/ablagent-doctor`, `/ablagent-demo`.
