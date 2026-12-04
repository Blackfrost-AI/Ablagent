# NOTICE — vendored recipe & activation-derived research material

This directory packages the full DWM-v2.1 (`Arm-12`, zero SFT) reproduction
and deployment kit for
[`Blackfrost-Research/Ergo-DERISKED-MXFP8`](https://huggingface.co/Blackfrost-Research/Ergo-DERISKED-MXFP8)
(pinned HF revision `b96b1a5ed7005a733e9a670b4691eeacb8ba26d7`), derived from
upstream [`Amazon-FMR/Ergo-mxfp8`](https://huggingface.co/Amazon-FMR/Ergo-mxfp8)
(pinned revision `badd2eca7a6b08fac13d11766c3b207084f7737c`, Amazon Ergo
Open-Weights License).

The containing repository's Apache-2.0 license covers Blackfrost-authored
code and documentation; it does **not** automatically extend to every file or
upstream artifact. Per-file scope:

| Material | Files | License / terms |
|---|---|---|
| Recipe & deployment scripts | `DWM_RECIPE/scripts/**/*.py`, `DWM_RECIPE/scripts/*.sh`, `DWM_RECIPE/scripts/plugin_pkg/pyproject.toml`, `deployment-kit/*.py`, `deployment-kit/*.sh`, `scripts/*.py` | Apache-2.0 (Blackfrost-authored code) |
| Documentation & runbooks | `README.md`, `RUNBOOK.md`, `AGENTS.md`, `DWM_RECIPE/*.md`, `DWM_RECIPE/NOTICE`, `DWM_RECIPE/evidence/RESULTS.md`, `deployment-kit/*.md`, `MODEL-NOTICE.md`, `THIRD_PARTY_NOTICES.md` | Apache-2.0 (Blackfrost-authored documentation) |
| `hard32` contrast corpus | `banks/v1_corpus_hard32.jsonl` | CC-BY-4.0 (Blackfrost-authored research prompt pairs, `sha256:902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8`) |
| Activation-derived artifacts & run receipts | `assets/*.asset.json` (fetch-only `ergo-mxfp8-s2-bank-clean.npz` & `s2-boundary-attn-raw.npy`), `DWM_RECIPE/evidence/*.json`, `evidence/*.json`, `evidence/checkpoint-SHA256SUMS` | Blackfrost-published research artifacts derived from the upstream model. **No additional license is granted by this repository.** Review the upstream Amazon Ergo Open-Weights License (including Exhibit A Acceptable Use Policy) before redistribution or commercial use. |

Model weights (`65` SafeTensors shards, ~1.17 TB) and tokenizer/config
sidecars are **not** vendored here. Obtain the upstream base checkpoint from
`Amazon-FMR/Ergo-mxfp8` under the Amazon Ergo Open-Weights License, or request
manual gated access to `Blackfrost-Research/Ergo-DERISKED-MXFP8` on Hugging
Face. Internal endpoints, credentials, and the operator-only 9-row red-line
holdout are excluded entirely.
