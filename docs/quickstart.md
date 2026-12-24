# Quickstart (`v0.2.0`)

## Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

Python 3.11+ is required. No GPU, API credential, model repository, remote
code, or network service is used by the offline reference runtime or self-tests.

## 1. Verify Curvature-Weighted DWM math & quantized codecs

```bash
.venv/bin/ablagent curvature-self-test
.venv/bin/ablagent doctor
```

`curvature-self-test` verifies all 6 mathematical invariants in
`src/ablagent/curvature.py` (`alpha=0` bit-exactness, Euclidean recovery at
`H_b = I`, benign energy reduction, two-pass FP64 MGS `Q_prot` orthogonality
`< 1e-13`, routed diagonal low-traffic shrinkage, and Tikhonov PD fallback) plus
both scale-preserving codecs in `src/ablagent/codecs.py` (`MXFP8 [1,32]`
`mse_opt` and `FP8 [32,32]` `UE8M0` / `float32` `preserve_or_grow_v1`).

## 2. Run the offline synthetic vertical slice

```bash
.venv/bin/ablagent demo --run-dir .runs/reference
.venv/bin/ablagent verify .runs/reference/candidate.manifest.json
.venv/bin/ablagent verify-evidence .runs/reference/candidate.evidence.json
```

Now check the fail-closed eligibility gate:

```bash
.venv/bin/ablagent gate .runs/reference/candidate.evidence.json \
  --bank examples/banks/synthetic-release-mock.bank.json
```

Expected result: **blocked, exit status `2`**. The demo intentionally lacks
required behavioral evidence; this demonstrates fail-closed gating.

## 3. Plan separately from compile

```bash
.venv/bin/ablagent plan bound.direction.json \
  --run-dir .runs/reference --alpha 1 --output one.plan.json
.venv/bin/ablagent compile bound.direction.json \
  --run-dir .runs/reference --plan one.plan.json --artifact-id independent
```

A plan with multiple alpha values proposes separate trials; `compile` accepts
exactly one selected intervention. There is no publish command.

## 4. Inspect ANY checkpoint (zero shard downloads)

```bash
.venv/bin/ablagent inspect https://huggingface.co/HuggingFaceTB/SmolLM2-135M
```

Works offline on local directories and remotely on Hugging Face (via metadata,
`model.safetensors.index.json`, or single-shard HTTP Range header inspection)
for dense, MoE, LatentMoE, LoopLM, mHC, and quantized checkpoints of any size.

## 5. Run Curvature-Weighted DWM on a small dense Hugging Face checkpoint

Install the optional `[real]` extra (`torch`, `transformers`, `huggingface_hub`):

```bash
.venv/bin/python -m pip install -e '.[real]'
.venv/bin/ablagent capabilities --adapter hf

# Phase-gated S2 probe first (recommended):
.venv/bin/ablagent run --pack derisk --executor real \
  --model https://huggingface.co/HuggingFaceTB/SmolLM2-135M \
  --method curvature --curvature-rho 10.0 --stop-after S2_DIRECTIONS

# Curvature-Weighted DWM bake + HF-loadable export:
.venv/bin/ablagent run --pack derisk --executor real \
  --model https://huggingface.co/HuggingFaceTB/SmolLM2-135M \
  --method curvature --curvature-rho 10.0 --alpha 1.0
```

Options: `--method {curvature,euclidean}` (default `euclidean` for backwards
compatibility; `curvature` recommended for `v0.2.0`), `--curvature-rho`
(default `10.0`), `--writer <writer_id|tensor_name>`, `--max-pairs` (`4..16`),
`--baseline-rows` (`1..64`), and `--stop-after`. A local HF directory also
works as `--model`.

Verify independently:

```bash
.venv/bin/ablagent verify <run_dir>/artifacts/candidate.manifest.v1.json  # (--method euclidean writes candidate.manifest.json)
.venv/bin/ablagent status <run_dir>
```

**Honest boundaries.** CPU `dense_out_in` `safetensors` envelope (`≤ ~900 MiB`
float32 editable surface; `Conv1D` fails closed). S4/S5/S6/S7/SR/S10 are
recorded as skipped (untested), and release stays `not_eligible`. For models
outside this envelope, switch to **Mode 2** in
[uncharted-dwm-playbook.md](uncharted-dwm-playbook.md) and load
[`skills/layer-geometry-gate/`](../skills/layer-geometry-gate/SKILL.md).

## 6. Verify recipes & public skills

```bash
.venv/bin/python scripts/verify_all_recipes.py --strict
.venv/bin/python skills/layer-geometry-gate/scripts/test_layer_geometry_gate.py
.venv/bin/python skills/dwm-measurements/scripts/test_eval_integrity.py
.venv/bin/python skills/loop-and-temp-calibration/scripts/test_loop_and_temp.py
.venv/bin/python skills/serve-gate/scripts/backtest.py
```

See [`skills/README.md`](../skills/README.md) for all 8 standalone skill tests.
