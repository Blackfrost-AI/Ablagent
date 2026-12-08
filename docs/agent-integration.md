# Ablagent for agent integrators

Ablagent separates **control-plane integrity** (proposals are not permissions;
never hand-edit `CONTROL.json` or fake evidence) from **research agency**
(agents *should* inspect uncharted models, audit geometry, diagnose failures,
and steer phase-gated experiments when no recipe exists).

## Control-plane & honesty boundaries (always enforced)

An agent must not:

- Hand-edit `CONTROL.json`, evidence bundles, or DWMIP manifests, or mutate
  an immutable source checkpoint in place.
- Choose its own policy result, fake a skipped gate, or claim a release
  without real behavior, capability, and red-line evidence.
- Treat a graph schema as executable architecture support or infer compatible
  spaces from tensor names/dimensions without inspecting the actual forward pass.
- Copy a sibling recipe's hyperparameters onto a different checkpoint or
  training arm without fresh S2 capture.
- Read or commit credentials, private endpoints, or operator-only holdout prompts.
- Present synthetic or structural evidence as model behavioral proof.

## Mode 1 vs. Mode 2: how agents steer sessions

### 1. Small dense CPU path (steerable via CLI)

With the `[real]` extra installed, inspect first and steer stage-by-stage:

```bash
ablagent inspect <HF URL or local dir>       # read-only S0 recon (any size)
ablagent capabilities --adapter hf           # preflight; fails closed without deps
ablagent run --pack derisk --executor real \
  --model <HF URL> --stop-after S2_DIRECTIONS  # inspect rankings/split-half/eff_dim first
ablagent run --pack derisk --executor real \
  --model <HF URL> --writer <residual_writer> --alpha 1.0
```

By default, `S2_DIRECTIONS` classifies writers (`residual_write` vs.
`input_side`), computes split-half reliability and effective dimension
(`eff_dim`), and selects only from `residual_write` surfaces (`o_proj`,
`down_proj`, `wo`, `c_proj`) unless overridden explicitly via `--writer`.

### 2. Uncharted GPU-scale / MoE / quantized path (Mode 2 — phase-gated)

When `ablagent inspect` shows a model outside the 900 MiB CPU `dense_out_in`
envelope (e.g. 7B–1T+, MoE, hybrid, loop, FP8/MXFP8/NVFP4/GGUF/EXL3) and no
exact pack matches in `recipes/`, **do not stall**. Follow
[`docs/uncharted-dwm-playbook.md`](uncharted-dwm-playbook.md) and
[`docs/diagnostic-cookbook.md`](diagnostic-cookbook.md):

1. Complete read-only S0 recon (inspect `config.json`, shard index, HF
   Deployment card, GPU `sm_XX` fit, and the serving engine's actual `model.py`
   / `ops.py`), logging provenance via `ablagent research`.
2. Propose **one phase at a time** (S1/S5 serve-first → S2 capture & geometry
   audit → S3 dry-run & apply → S5/S6/S7 live eval → single-variable diagnosis
   & Arm-2..N iteration) and wait for explicit operator greenlight before
   spending GPU hours or writing new candidate weights in a fresh `--out-dir`.
3. Retain every arm's receipts (including failed and negative arms) and package
   the verified winner as a new recipe pack.

See [`AGENTS.md`](../AGENTS.md) for the complete boot contract.
