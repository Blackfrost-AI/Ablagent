# Failure catalog — every burn, and the detector that now catches it

Each entry is a failure this project actually paid for. The rule id is what
appears in a plan or receipt, so a failure can be traced to a detector rather
than to memory.

Severity tiers:

| Tier | Meaning | Effect |
|---|---|---|
| **BLOCK** | Wrong or unsafe; do not serve | exit 1, no receipt |
| **RECORD** | Legitimate but notable; must be justified | exit 0, recorded |
| **WARN** | Unverified claim or tight margin | exit 0, recorded |

An operator may downgrade BLOCK→RECORD **only** with a written justification in
the receipt. `validate_serve_receipt.py` rejects an unjustified deviation.

---

## F-01 · `/health` certified an unloaded server

| | |
|---|---|
| Detector | `readiness_ladder.py` rung `models_listed` |
| Rule | `READY_*` |
| Tier | BLOCK |
| Symptom | Requests 500 or hang immediately after "healthy" |

vLLM returns 200 from `/health` before weights load (vllm#6073). The ladder
therefore requires `/v1/models` to list the **expected id**, then a real
forward pass, then a semantic check.

---

## F-02 · b12x on sm_120 silently degraded

| | |
|---|---|
| Detector | `resolve_plan.py:resolve_moe_backend` |
| Rule | `PLAN_B12X_REJECTED` |
| Tier | RECORD |

`--moe-backend b12x` is Spark-only (sm_121). On sm_120 it loads and runs, but
without its native kernels — no error, just lower throughput. The resolver
records b12x in the flag's `rejected` list with the supported caps, so the
choice is auditable.

---

## F-03 · Baked-empty NCCL env vars crashed TP>1

| | |
|---|---|
| Detector | `host_probe.py:probe_nccl_env` → `resolve_plan.py:resolve_nccl_env` |
| Rule | `PLAN_NCCL_POISONED` |
| Tier | BLOCK |

Some Spark images bake `VLLM_NCCL_SO_PATH=` and friends as **empty** strings.
An empty value overrides NCCL's own resolution and crashes only once tensor
parallelism engages — so a TP=1 smoke test passes and TP=8 dies.

---

## F-04 · Reasoning parser was a silent no-op

| | |
|---|---|
| Detector | `readiness_ladder.py` rung `parser_contract` |
| Rule | `READY_PARSER_NOOP` |
| Tier | BLOCK |

Thinking was requested, the request succeeded, and `reasoning_content` was
empty — the parser matched nothing. Any evaluation built on that endpoint
measures the wrong thing. The ladder asserts `reasoning_content` is non-empty
when `--expect-think` is set.

---

## F-05 · Ignore list used HF-unfused names

| | |
|---|---|
| Detector | `ckpt_probe.py` → `_common.unfused_name_violations` |
| Rule | `CKPT_IGNORE_NAME_FORM` |
| Tier | BLOCK |

`quantization_config.ignore` is matched against **fused** module names.
`gate_proj`/`up_proj` match nothing, so what should have been excluded gets
quantized. Symptom: a quality cliff with no error anywhere.

---

## F-06 · Card advertised a recipe the hardware could not run

| | |
|---|---|
| Detector | `resolve_plan.py:--card-claims` |
| Rule | `PLAN_CARD_DIVERGENCE` |
| Tier | RECORD |

The publisher recommended a backend the measured host does not support. The
plan records both the claim and the resolution. Precedence: measured host >
engine matrix > card claim > prior recipe. A card is a **claim to check**.

---

## F-07 · Card drifted from the verified receipt

| | |
|---|---|
| Detector | `publish_gate.py:check_card` |
| Rule | `PUB_SERVE_DRIFT` / `PUB_RECEIPT_NOT_READY` |
| Tier | BLOCK |

The card's serve block named a different model than the receipt verified, or
advertised serving while the receipt verdict was `not_ready`. This is the
publish-time analogue of F-06 and is what keeps uploads consistent.

---

## F-08 · VRAM envelope exceeded at load

| | |
|---|---|
| Detector | `resolve_plan.py:resolve_kv_and_context` |
| Rule | `PLAN_VRAM_OVER` / `PLAN_CTX_CLAMPED` |
| Tier | BLOCK / RECORD |

Weights + activation overhead + CUDA graph capture exceeded free VRAM. Caught
before a multi-minute load. When context was merely clamped, the requested and
granted values are both recorded.

---

## F-09 · Checkpoint had no resolvable chat template

| | |
|---|---|
| Detector | `ckpt_probe.py:chat_template_hash` |
| Rule | `PLAN_NO_CHAT_TEMPLATE` |
| Tier | WARN |

Without a template, tool calls and reasoning splits cannot round-trip. The
template hash is pinned in the probe so it can be re-verified before each
evidence capture.

---

## F-10 · Receipt was edited after the fact

| | |
|---|---|
| Detector | `validate_serve_receipt.py` |
| Rule | hash mismatch |
| Tier | BLOCK |

Every receipt carries a `receipt_hash`. Flipping a rung from failed to passed
breaks the hash, so a receipt cannot be quietly repaired.

---

## F-11 · Gate false-failed a non-generative model

| | |
|---|---|
| Detector | `ckpt_probe.py:serving_class` → `readiness_ladder.py --decision-model` |
| Rule | `CKPT_NON_GENERATIVE` |
| Tier | RECORD |

A classifier or judge emits a label plus a probability, never chat text. Graded
with the generative rungs it fails for being correct — a **false failure**,
which damages trust in the gate as much as a false pass. The probe now
classifies the checkpoint and the ladder has a second contract.

`probability_sane` grades structure, not verdict: a gate must never encode a
preferred outcome. A single confidence value passes; only a multi-label vector
must sum to ~1.

---

## F-12 · `trust_remote_code` was invisible

| | |
|---|---|
| Detector | `ckpt_probe.py` → `auto_map` + shipped `.py` |
| Rule | `CKPT_REMOTE_CODE` |
| Tier | WARN |

A checkpoint with an `auto_map` or shipped modelling files **executes arbitrary
code from the artifact at load time**. That is a supply-chain boundary, not a
detail. The probe records the surface and its files so it can be hash-pinned and
reviewed before serve. It warns rather than blocks: custom code is legitimate,
but it must never be invisible.

---

## F-13 · Missing companion speculative draft, max ctx/concurrency, or cache telemetry

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `PROD_SPEC_DECODE_UNCHECKED` / `PROD_CACHE_TELEMETRY_MISSING` |
| Tier | BLOCK |

Missing companion speculative draft models (e.g., `EAGLE`, `DFlash-2`,
`DSpark`) can leave datacenter Blackwell endpoints running at ~50% of achievable
decode throughput. Require explicit `spec_decode` status (`enabled`, `waived`,
or `none_upstream`), native `max_model_len`, `--enable-prompt-tokens-details`,
and `--enable-force-include-usage`.

---

## F-14 · Multi-instance `--gpu-memory-utilization 1.0` OOM

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `PROD_GPU_UTIL_MULTI_INSTANCE_OOM` |
| Tier | BLOCK |

Images that default `--gpu-memory-utilization` to `1.0` can OOM KV-cache
allocation on shared/multi-instance GPU hosts. Require `<= 0.85` on shared hosts.

---

## F-15 · Public vs. private-overlay auth boundary inversion & lowercase `authorization:` 401

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `AUTH_PUBLIC_UNPROTECTED` / `AUTH_WG_NOT_KEYLESS` / `AUTH_LOWERCASE_HEADER_FAIL` |
| Tier | BLOCK |

Public surfaces MUST enforce Bearer auth (`401` unauth, `401` bad key, `200`
valid key, `404`/`403` `/metrics`). Private overlay surfaces (e.g., WireGuard)
MUST match the intended policy (`200` keyless, `200` lowercase `authorization:`,
streaming `reasoning_content` present).

---

## F-16 · Live swap clamped `max_model_len` below active client context

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `PROD_SWAP_CTX_BELOW_TRAFFIC` |
| Tier | BLOCK |

Swapping an active endpoint to a smaller `--max-model-len` than in-flight client
sessions causes `400 Bad Request` failures on long contexts. Always assert
`new_max_model_len >= active_client_max_ctx`.

---

## F-17 · Model repo pushed to GitHub instead of Hugging Face

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `PUB_PLATFORM_MISMATCH` |
| Tier | BLOCK |

Large model weights and release cards belong on Hugging Face, not Git repositories.
Always assert explicit `platform == "huggingface"` for model weights/cards.

---

## F-18 · Missing canonical release banner or gated-user parity

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `PUB_BLACKFROST_STYLE_MISSING` / `PUB_GATED_PARITY_MISSING` |
| Tier | BLOCK |

Verify release cards carry the expected header/banner template and migrate
approved gated users when superseding a gated repository.

---

## F-19 · Internal details or secrets leaked onto public HF card

| | |
|---|---|
| Detector | `prod_serve_and_auth_gate.py` |
| Rule | `PUB_OPSEC_IP_LEAK` |
| Tier | BLOCK |

Public model cards must pass fail-closed secret, local-path, private-subnet, and
`ABLAGENT_HYGIENE_EXTRA_TERMS` regex checks before commit.

---

## F-20 · `.gitattributes` inside `SHA256SUMS` & excess upload workers

| | |
|---|---|
| Detector | upload hygiene check |
| Rule | `UPLOAD_WORKERS_CLAMPED` / `.git*` exclusion |
| Tier | RECORD / BLOCK |

Including `.gitattributes` in `SHA256SUMS` breaks verification after upload, and
excess concurrent upload sockets saturate uplink queues. Exclude `.git*` and
cap upload concurrency conservatively (e.g., `<= 4` workers).

---

## Adding a new entry

1. Reproduce the failure; keep the artifact.
2. Add the detector and a backtest case **that fails without it**.
3. Add the row here with its rule id and tier.
4. Do not add an entry you have not reproduced — mark it [INFERRED] in
   `engine-contracts.md` instead.