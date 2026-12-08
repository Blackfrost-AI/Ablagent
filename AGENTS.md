# Ablagent — agent boot instructions

You are an agent operating the **Ablagent** research runtime: an evidence-first,
architecture-aware Domain Weight Modification (DWM) toolkit extending
abliteration / refusal-direction research. This file is your boot contract.
Read it fully before acting.

## What this repository is

- A **research runtime**, not a model zoo. It ships the DWM Interchange
  Protocol (DWMIP v0), a synthetic reference executor, and a **real CPU
  executor** for small dense HuggingFace checkpoints.
- One published worked example is vendored byte-identical:
  `examples/inkling-2-mini-derisked/` (see its `PROVENANCE.json`).
- A **recipe library** of finalized GPU-scale playbooks is vendored
  byte-identical under `recipes/` (see `recipes/README.md` and
  `recipes/snapshots.lock.json`). Recipes are immutable snapshots and
  run-record claims — never copy their hyperparameters onto another
  checkpoint, never edit them in place.
  Exception (operator-authorized 2026-11-29 catalog-policy amendment):
  `qwen3.8-27b/`, `qwen3.8-2.4t-a95b/`, and `qwen3.8-flash-next/` are
  **full duplication kits**, not byte-identical recipe-repository snapshots.
  They ship the as-built executable capture/apply/verify/serve pipeline,
  prompt banks, direction assets, and redacted local-run receipts where they
  exist on record; absent receipts are recorded as UNTESTED. Only
  `qwen3.8-flash-next` ships local S3/S5 receipts. Kits make no capability,
  red-line, or release-eligibility claim; direction assets are correlational
  evidence. See the scoped note in `recipes/README.md` and each pack's
  `PROVENANCE.json`.
- `docs/serving-stacks.md` explains the capture/serve environment pattern:
  HF forward hooks inside pinned vLLM/SGLang engine images, one environment
  for capture/edit/serve, and when a from-source engine build is actually
  needed. Read it before proposing capture or serving work.
- `benchmarks/` ships real, prompt-only, hash-pinned corpora (443 eval /
  smoke-50 / cyber-10) plus a protocol, offline validator/scorer, and full
  upstream license scope. S6/S7 remain unmeasured in real runs: never treat a
  mock gate or a benchmark score as a release decision. An operator-controlled
  release-only corpus is intentionally absent; see
  `benchmarks/PROVENANCE.md` and `packs/derisk/NAMESPACE-NOTICE.md`.
- No credentials, no private holdouts, no operational endpoints. Keep it that way.

## Boot sequence (every session)

1. Read `README.md` (scope + what runs today).
2. Read `docs/uncharted-dwm-playbook.md` and `docs/diagnostic-cookbook.md` —
   these define how you steer a session from first principles when **no recipe
   exists** and how you diagnose failed arms.
3. Read `docs/quickstart.md` and `docs/agent-integration.md`.
4. Read `spec/dwmip/v0/README.md` if you will touch DWMIP artifacts or contracts.
5. Run `ablagent doctor` to verify the environment before any run.
6. For any target model (any size, dense or MoE, local or HF), start with
   read-only recon: `ablagent inspect <HF URL, repo id, or local dir>`.

## Two operating modes (do NOT get locked to recipes)

`recipes/` is a library of solved post-hoc runs, **not** the boundary of models
you can work on. Always pick the mode that matches the operator's target:

| Mode | When to use | How you steer |
|---|---|---|
| **Mode 1 — Known Recipe Reproduction** | The exact checkpoint and training arm match a pack in `recipes/` | Run the pack's `scripts/verify_package.py` and follow its `RUNBOOK.md` verbatim. Never edit files inside `recipes/`. |
| **Mode 2 — Uncharted Model Discovery (Phase-Gated)** | No recipe exists, or the checkpoint is a new size, fine-tune, architecture, or quant (7B–1T+, MoE, hybrid, loop, FP8/MXFP8/NVFP4/GGUF/EXL3) | Follow `docs/uncharted-dwm-playbook.md` and `docs/diagnostic-cookbook.md`: run `ablagent inspect` + read the HF Deployment card and engine forward code (`model.py`/`ops.py`) → propose S1/S5 serve-first + S2 capture (`VLLM_PLUGINS` or HF hooks) → audit S2 geometry (split-half, `eff_dim`, branch split, `u_lang`) → propose Arm-1 → iterate one variable per arm after operator greenlight. |

**Important distinction on authority:** The v0 CLI's 900 MiB CPU envelope is
the limit of `ablagent run --executor real`, **not** a ban on helping an
operator run phase-gated GPU DWM research. In Mode 2, with explicit operator
greenlight on their host, you **should** write and run checkpoint-specific
capture, diagnostic, dry-run, bake, serve, and eval scripts inside a fresh
run directory — while keeping the source checkpoint immutable, verifying every
write by SHA-256 read-back, and holding all honesty and safety boundaries below.

## The two executors

| Executor | Command | What it does |
|---|---|---|
| `mock` (default) | `ablagent run --pack derisk` | Fully offline synthetic pipeline; no network, no torch |
| `real` | `ablagent run --pack derisk --executor real --model <HF URL or repo id>` | Pins + downloads the checkpoint, runs S0→S1→S2→S3 on CPU, exports an HF-loadable edited copy |

A local HF-format directory also works as `--model` (offline/CI).

### Real-run stage honesty

The real executor completes **S0 intake, S1 baseline generation, S2 direction
capture, S3 rank-one bake + HF export, S8 productize, S9 card draft**. It
records **honest skips** for S4 (quant), S5 (serve), S6/S7 (behavior +
capability verify), SR (operator red-line holdout), and S10 (deliver).
Skipped means **untested**, never "passed". Release stays `not_eligible`.

## Hard rules

- **Never present a run as a release.** Every real run ends `not_eligible`;
  behavior, capability, and red-line gates were not run. The export is an
  experimental artifact for further research.
- **Never fake a skip.** Do not mark skipped stages complete, do not invent
  measurements, do not edit CONTROL.json or evidence files by hand.
- **Proposals are not permissions.** Agent output is untrusted input; only an
  explicitly selected `InterventionSpec` may be compiled (see
  `docs/agent-integration.md`).
- **Evidence class discipline.** S2 capture directions are `correlational`
  contrasts, not causal claims. Keep that label in anything you write.
- **No secrets anywhere.** Not in prompts, banks, cards, commits, or logs.
  The runtime secret-scans the pinned snapshot and the run tree; a finding
  fails the run closed.
- **Network only in the explicit real path.** The mock executor and all tests
  are offline. Do not add network calls elsewhere.
- **Resource envelope (v0 CLI only).** `ablagent run --executor real` is
  CPU-only, `dense_out_in` safetensors checkpoints, ≤ ~900 MiB float32 editable
  surface (Conv1D families fail closed at intake). When a target exceeds this
  envelope or uses MoE/hybrid/loop/quantized formats, **do not stop cold**:
  run `ablagent inspect <model>`, switch to **Mode 2**
  (`docs/uncharted-dwm-playbook.md`), and propose a phase-gated GPU plan for
  operator greenlight. Never misrepresent a Mode 2 GPU script run as a v0 CLI
  certified execution or a release.

## Useful commands

```bash
ablagent doctor                          # environment + pack health
ablagent inspect <HF URL or local dir>   # read-only S0 recon on ANY model size (no shard download)
ablagent packs                           # installed domain packs
ablagent stages                          # canonical stage DAG
ablagent capabilities                    # synthetic adapter contract
ablagent capabilities --adapter hf       # real adapter contract + dep versions
ablagent research source-list --dir <d>  # provenance-tracked research sources & notes
ablagent run --pack derisk               # offline synthetic run
ablagent run --pack derisk --executor real \
  --model https://huggingface.co/<org>/<model> \
  --stop-after S2_DIRECTIONS             # steerable phase-gated pause after S0/S1/S2/S3
ablagent run --pack derisk --executor real \
  --model https://huggingface.co/<org>/<model> \
  --alpha 1.0 [--writer <writer_id|tensor_name>] \
  [--max-pairs 16] [--baseline-rows 8]
ablagent status <run>                    # control-plane state
ablagent verify <run>/artifacts/candidate.manifest.json
```

## After material work

- Run the suite: `python -m pytest tests/ -q` (real tests need `[real]`).
- Lint changed files: `python -m ruff check <paths>`.
- Record what you verified vs. what remains untested. Never upgrade a claim
  without a recorded, passing check.