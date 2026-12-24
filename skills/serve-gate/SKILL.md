---
name: serve-gate
description: >-
  Gate every model load and every Hugging Face upload on computed evidence.
  Resolves a HOST x CKPT pair into an auditable serve plan, refuses to certify
  readiness on /health alone, runs a 7-rung readiness ladder, validates a
  hash-bound receipt, and blocks a publish whose card disagrees with its
  verified receipt.
---

# Ablagent Serve Gate

Two phases, one principle: **a load is legal only when it is computed from the
measured host and the real checkpoint, and a publish is legal only when it
matches a verified receipt.**

Every expensive serving failure is usually **silent** — the server starts, the
request succeeds, and the result is wrong. Each silent failure has a detector.
See [`references/failure-catalog.md`](references/failure-catalog.md).

---

## When to use

- Before serving any checkpoint (`vLLM`, `SGLang`, `llama.cpp`, TabbyAPI/exllama)
- Before any Hugging Face upload of a DWM release
- When a model card recommends a backend you have not verified on your host
- When a load is slow, OOMs, or serves but produces wrong output

## Serve intake happens at S0, not here

This skill gates the LOAD; it must never be the first place the serve path is
discovered. At S0 intake, read the pinned model card's Deployment section in
full and draft `docs/SERVE.md`: vendor-recommended engine, exact image digest,
launch flags, parser/template settings, driver/CUDA requirements, and host-fit
check. Resolve the serve plan and pull the image before paid GPU time starts.
Never infer unservability from tags like `custom_code` alone; read Deployment.

## When not to use

- Pure weight-editing stages with no serving involved (except the read-only S0
  serve-intake draft)
- Measurement and benchmarking — use [`dwm-measurements`](../dwm-measurements/SKILL.md)

---

# PHASE A — Load and serve

Never skip a step because the model "obviously" fits.

## A1 · Fingerprint the host (or supply a generic host profile)

```bash
python3 scripts/host_probe.py --out HOST.json --label gpu-node-0
```

Records GPU name, **compute capability** (`sm_100`/`sm_103` Blackwell, `sm_120`,
`sm_121`, etc.), VRAM total/free, driver, kernel, container runtime, engine
versions, and NCCL env hygiene. See [`host_profile.example.json`](host_profile.example.json)
for the generic standalone profile schema (no private inventories or SSH aliases
required).

Replay a saved probe with `--from-nvidia-smi-text` when working off-host.

## A2 · Fingerprint the checkpoint

```bash
python3 scripts/ckpt_probe.py --model-dir /path/to/ckpt --out CKPT.json
```

Reads `config.json`, the safetensors index, tokenizer config, and chat template.
**Never loads weights.** Derives architecture, MoE shape, quant method, ignore
list, MTP presence, and a conservative VRAM envelope.

## A3 · Resolve the plan

```bash
python3 scripts/resolve_plan.py --host HOST.json --ckpt CKPT.json \
    --out SERVE-PLAN.json [--card-claims claims.json] [--prior-recipe prior.json]
```

Precedence, highest first:

```
measured host  >  engine support matrix  >  card claim  >  prior recipe
```

Exit `1` means `disposition: block` — **do not serve**.

## A4 · Load

Launch the engine using the resolved flags, pinning the image **by digest**.
Record the measured load time — it is rung 7 evidence.

## A5 · Run the 7-rung readiness ladder

```bash
python3 scripts/readiness_ladder.py --base-url http://127.0.0.1:8000 \
    --model-id <served-id> --plan SERVE-PLAN.json --out SERVE-RECEIPT.json \
    [--expect-think|--no-think] [--load-seconds N] [--decision-model]
```

### Generative contract (default — 7 rungs)

| # | Rung | Proves |
|---|---|---|
| 1 | `process_alive` | TCP listener exists |
| 2 | `health_200` | HTTP surface up — **not** that weights loaded |
| 3 | `models_listed` | the **expected** id is served |
| 4 | `forward_pass` | a real generation completed |
| 5 | `semantic_correct` | the answer is actually right |
| 6 | `parser_contract` | reasoning/tool parsers are not no-ops |
| 7 | `performance` | load time, wall time, decode tok/s recorded |

### Decision contract (`--decision-model` — 6 rungs)

`process_alive`, `health_200`, `models_listed`, `decision_contract`,
`probability_sane`, `performance`.

`/health` alone is rung 2 of 6–7. vLLM returns `200` before weights finish
loading (vllm#6073).

## A6 · Validate the receipt

```bash
python3 scripts/validate_serve_receipt.py SERVE-RECEIPT.json --plan SERVE-PLAN.json
```

Fails closed on missing rung, failed rung, BLOCK finding, hash mismatch, plan
mismatch, or unjustified deviation.

## A6b · Rung-8 Production Defaults, Dual-Boundary Auth & OPSEC Gate (`F-13..F-20`)

```bash
python3 scripts/prod_serve_and_auth_gate.py --spec PROD-AUTH-SPEC.json --out PROD-GATE.json
```

Enforces:
- **Companion speculative draft check (`F-13`):** `spec_decode` must be `enabled`, `waived` (with reason), or `none_upstream`.
- **Multi-instance VRAM & live-swap parity (`F-14`, `F-16`):** `gpu_memory_utilization <= 0.85` on shared hosts; `max_model_len >= active_client_max_ctx`; `--enable-prompt-tokens-details` + `--enable-force-include-usage` + warm `cached_tokens > 0`.
- **Dual-boundary auth matrix (`F-15`):** Public (`401` unauth, `401` bad key, `200` valid, `404`/`403` `/metrics`) and private overlay (`200` keyless, `200` lowercase `authorization:`, `reasoning_content` present).
- **Platform lock, banner/header & OPSEC scan (`F-17..F-19`):** `platform == "huggingface"`, canonical release header, gated-user migration parity when superseding, and fail-closed dynamic hygiene scan (supporting `ABLAGENT_HYGIENE_EXTRA_TERMS`).

---

# PHASE B — Publish consistency

```bash
python3 scripts/publish_gate.py --release-dir DIR --card README.md \
    --receipt SERVE-RECEIPT.json --out PUBLISH-MANIFEST.json \
    [--redaction-script /path/to/scripts/check_public_hygiene.py]
```

Checks frontmatter completeness, section skeleton, file layout, redaction
(defaults to the repository's `scripts/check_public_hygiene.py` when present, or
an explicit `--redaction-script`), and verifies that the card's serve block
matches the **verified** receipt.

See [`references/publish-contract.md`](references/publish-contract.md).

---

## Proving the gate still works

```bash
python3 scripts/backtest.py
python3 scripts/test_readiness.py
python3 scripts/test_publish.py
python3 scripts/test_advisor.py
python3 scripts/test_prod_auth_opsec.py
```

All five test suites must pass standalone.

## Non-negotiables

1. Never certify readiness on `/health` alone.
2. Never copy a sibling model's flags — no two DWMs are alike.
3. Never let a card override measured hardware silently.
4. Never publish a serve recipe with no verified receipt behind it.
5. Never edit a receipt to make it pass; re-run the ladder.
6. Pin images by digest, not tag.
7. Establish the serving class **before** grading.
8. Surface `trust_remote_code` before serving.
9. An advisor (`scripts/decision_advisor.py`) is never an authority — it is
   opt-in, redacts identifying text before transmission, and cannot alter
   `disposition` or `severity`.
