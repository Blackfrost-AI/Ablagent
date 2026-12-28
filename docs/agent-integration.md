# Ablagent for agent integrators (`v0.2.0`)

Ablagent separates **control-plane integrity** (proposals are not permissions;
never hand-edit `CONTROL.json`, manifests, or evidence) from **research agency**
(agents inspect uncharted models, audit geometry with `LG-01..LG-09`, run
Curvature-Weighted DWM, and steer phase-gated GPU runs when no recipe exists).

## Standalone Public Skills (`skills/`, Blackfrost OWCL-1.0)

Load the matching `SKILL.md` before executing its pipeline stage:

| Stage | Skill | What It Gates |
|---|---|---|
| S2 → S3 pre-bake | [`skills/layer-geometry-gate/SKILL.md`](../skills/layer-geometry-gate/SKILL.md) | `LG-01..LG-09`: sink-channel `D*r`, mHC `hc_head`/`hc_combine`, windows/caps, `Q_prot < 1e-12`, `norm_restore="none"`, LoopLM `r_think`, LatentMoE `routed_expert_up_proj`, MXFP8/FP8 codec invariants |
| S5 serve / HF publish | [`skills/serve-gate/SKILL.md`](../skills/serve-gate/SKILL.md) | Generic host profile, 7-rung generative / 6-rung decision readiness, Rung-8 auth/OPSEC, receipt-bound card consistency |
| Post-serve tuning & tool proxies | [`skills/loop-and-temp-calibration/SKILL.md`](../skills/loop-and-temp-calibration/SKILL.md) | `T*` drift gate, no-sidecar A/B default, `id:`-first `ReasoningLRU`, `norm_args`, 2-tier loop breaker |
| S6/S7 evaluation & archiving | [`skills/dwm-measurements/SKILL.md`](../skills/dwm-measurements/SKILL.md) | Benchmarks v3 (`SCORING-v3.md`, `hygiene.py`, `probe60`, `frontier_receipt.v1`), `backend_env_hash`, KV throttler, 2026-12-14 policy |

See [`skills/README.md`](../skills/README.md) for offline self-test commands.

## Control-plane & honesty boundaries (always enforced)

An agent must not:

- Hand-edit `CONTROL.json`, evidence bundles, DWMIP v0/v1 manifests, or
  immutable snapshots inside `recipes/`.
- Fake a skipped gate, mark `release_eligible: true`, or claim a release
  without verified evidence.
- Copy a sibling recipe's `alpha`, `rho`, layer band, or direction bank onto a
  different checkpoint or training arm.
- Bake red-line counter-projections (see 2026-12-14 policy in
  [`measurement.md`](measurement.md)).
- Commit secrets, internal paths, private endpoints, or unpublished weights —
  run `python scripts/check_public_hygiene.py` before committing.

## Two Steering Paths

### 1. Small dense CPU path (CLI)

```bash
ablagent curvature-self-test
ablagent inspect <HF URL or local dir>
ablagent capabilities --adapter hf
ablagent run --pack derisk --executor real --model <HF URL> \
  --method curvature --curvature-rho 10.0 --stop-after S2_DIRECTIONS
ablagent run --pack derisk --executor real --model <HF URL> \
  --method curvature --curvature-rho 10.0 --writer <residual_writer> --alpha 1.0
```

### 2. Uncharted GPU-scale / MoE / LatentMoE / LoopLM / Quantized path (Mode 2)

When `ablagent inspect` places a model outside the `900 MiB` CPU envelope and
no exact pack matches among the 22 packs in `recipes/`, follow
[`docs/uncharted-dwm-playbook.md`](uncharted-dwm-playbook.md) and
[`docs/diagnostic-cookbook.md`](diagnostic-cookbook.md):

1. Complete read-only S0 recon (`ablagent inspect`, HF Deployment card,
   engine `model.py`/`ops.py`, `arch_residual_contract.py`).
2. Propose **one phase at a time** (S1/S5 serve-first → S2 capture +
   `BenignHessianAccumulator` + `Q_prot` → `LG-01..LG-09` → S3 dry-run & bake
   with `norm_restore="none"` → Benchmarks v3 & `T*` calibration → one variable
   per debug arm).
3. Wait for explicit operator greenlight before spending GPU time or writing
   new candidate weights in a fresh `--out-dir`.
4. Retain every arm's receipts (including failed and negative arms).

See [`AGENTS.md`](../AGENTS.md) for the complete boot contract.
