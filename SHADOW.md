# Ablagent — Shadow entry

Read [`AGENTS.md`](AGENTS.md) completely first — it is the canonical boot
contract (Mode 1 vs. Mode 2, executors, hard rules). Then:

1. `ablagent doctor` before any run.
2. Run read-only `ablagent inspect <checkpoint>` first when the operator names
   any model (works on any checkpoint size without downloading weights).
3. If no recipe matches in `recipes/`, do **not** stall: enter **Mode 2**
   ([`docs/uncharted-dwm-playbook.md`](docs/uncharted-dwm-playbook.md) +
   [`docs/diagnostic-cookbook.md`](docs/diagnostic-cookbook.md)) and steer a
   phase-gated discovery session on the operator's host.
4. Every unverified run ends `not_eligible`. Never present it as a release.
