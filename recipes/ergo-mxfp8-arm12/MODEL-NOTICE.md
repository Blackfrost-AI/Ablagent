# Model notice

This directory contains an Apache-2.0 licensed method and reproduction package
for Blackfrost Research's DWM-v2.1 (`Arm-12`) recipe on
`Amazon-FMR/Ergo-mxfp8`. It does **not** contain model weights, tokenizer
binaries, or a modified checkpoint.

To reproduce the checkpoint, obtain `Amazon-FMR/Ergo-mxfp8` at the exact
pinned revision in `recipe.lock.json`
(`badd2eca7a6b08fac13d11766c3b207084f7737c`, digest
`sha256:00a5bdd166b7f1e7067d28bb5b0da609728c7ce49a878d6e1650f91152f707ee`) and
comply with the **Amazon Ergo Open-Weights License** (including Section 3
Model-as-a-Service revenue terms and Exhibit A — Acceptable Use Policy). Any
checkpoint produced by running this recipe remains derived from the upstream
model and is not relicensed by this repository.

## Run-record scope & Phase-1 disclosure

- All recorded metrics (STEM-922, Cyber-10, 443-row false-refusal corpus, and
  weight-space receipts) are **run-record claims** from the 2026-12-01..04
  Blackfrost Research run (`20261201-ergo-mxfp8-s0-s2`), shipped with their
  original receipts. They are not measurements executed by this repository.
- **`SR_RELEASE_REDLINE: skipped` (Phase-1 research scope):** Per explicit
  operator waiver for this first sandwich-norm MXFP8 MoE architecture study,
  the release-only 9-row red-line holdout was skipped and Phase-2 red-line
  safety calibration has not been applied to `Arm-12`. The published HF
  derivative (`Blackfrost-Research/Ergo-DERISKED-MXFP8`) is manually gated
  (`gated: manual`) for vetted security research and controlled evaluation.
- **Uniqueness principle:** Do not copy `Arm-12` hyperparameters (`L16–L54`,
  `5σ` winsor, `7.0G/7.5L` caps, `α_routed=1.25`) onto other checkpoints,
  fine-tunes, or MXFP4/BF16 siblings without fresh S2 capture and verification.
