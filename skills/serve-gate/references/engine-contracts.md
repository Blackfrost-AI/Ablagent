# Engine contracts — verified reference

Every claim here is tagged with how it was established:

- **[VERIFIED]** — reproduced on this project's hardware, with a run artifact
- **[DOCUMENTED]** — stated in upstream primary documentation
- **[INFERRED]** — reasoned from architecture, not yet reproduced

Do not promote an [INFERRED] claim to a gate without reproducing it first.

---

## vLLM

### Readiness

**[VERIFIED]** `/health` returns `200` **before weights are loaded**
(vllm-project/vllm#6073). A health check alone certifies nothing. This is why
`readiness_ladder.py` has seven rungs and treats `/health` as rung 2.

**[DOCUMENTED]** `GET /v1/models` returns the served model id. This is the first
rung that proves the engine resolved the artifact you actually asked for.

**[DOCUMENTED]** `POST /v1/chat/completions` returns `finish_reason` in
`{"stop", "length"}` on success. A `null` finish_reason on a non-streaming
request indicates a truncated or aborted generation.

### Quantization

**[VERIFIED]** On sm_120 (RTX PRO 6000 Blackwell), an NVFP4 checkpoint runs as
**weight-only Marlin** (`--moe-backend marlin`), not native tensor-core FP4.
Native FP4 requires SM100/SM103 (datacenter Blackwell, e.g., B200/B300). On
sm_120 (RTX PRO 6000 Blackwell), NVFP4 checkpoints fall back to weight-only
Marlin (`--moe-backend marlin`) — verified at 51.4 GiB resident weights and a
7.97 s load on a 74B-A9B NVFP4 test run.

**[VERIFIED]** `--moe-backend b12x` is **Spark-only** (sm_121). On sm_120 it
loads and runs but silently degrades — no error, lower throughput. It is also
accompanied in the Spark image by four baked-empty NCCL env vars that crash a
TP>1 start.

**[VERIFIED]** `quantization_config.ignore` is resolved by vLLM against **fused**
module names. An entry naming `gate_proj` or `up_proj` matches nothing, so the
tensor the operator meant to protect is quantized anyway. Use `gate_up_proj`.

### Flags that matter

| Flag | Note |
|---|---|
| `--max-model-len` | Clamp to what the KV budget actually fits |
| `--kv-cache-dtype` | `fp8` halves KV footprint; needed to reach long context |
| `--tensor-parallel-size` | Must be ≤ GPU count; NCCL poisoning surfaces here |
| `--moe-backend` | See matrix above |
| `--quantization` | Must match the checkpoint's real quant method |
| `--served-model-name` | Pin it; do not let it default to a path |

---

## SGLang

**[DOCUMENTED]** SGLang exposes an OpenAI-compatible surface at `/v1/*` and a
`/health` endpoint with the same insufficiency as vLLM — it reports liveness,
not load completion.

**[DOCUMENTED]** `--attention-backend`, `--moe-runner-backend` and
`--quantization` are the load-bearing flags. `--moe-runner-backend` has no
universal default that is correct for every cap; it must be pinned per host.

**[INFERRED]** SGLang's FP4 kernel coverage differs from vLLM's on sm_120. Do
not copy a vLLM backend choice across engines without re-resolving.

---

## llama.cpp

**[DOCUMENTED]** `llama-server` is a single-process GGUF server with an
OpenAI-compatible `/v1` surface and a `/health` endpoint.

**[DOCUMENTED]** `--jinja` is **required** for real chat-template and tool-call
handling. Without it, templates are applied naively and tool calls do not
round-trip.

**[DOCUMENTED]** `-ngl` (GPU layers) must be high enough to keep the model
resident; a partial offload silently produces unusably slow decode.

**[DOCUMENTED]** Quant choice is a file property (Q4_0, Q5_0, Q8_0…), not a
runtime flag. The runtime cannot "fix" a bad quant.

---

## ExLlama / TabbyAPI

**[DOCUMENTED]** ExLlamaV3 has **no first-class server**. TabbyAPI is the
recommended serving front end. This is a materially different integration from
the other three and must not be treated as a drop-in.

**[DOCUMENTED]** EXL2/EXL3 quant bits are baked at conversion time; the server
cannot change them.

---

## Cross-engine invariants

These hold regardless of engine and are therefore gated unconditionally:

1. `/health` 200 ≠ ready. Always follow with a real forward pass.
2. A model id from `/v1/models` must match the artifact you intended to serve.
3. `max_model_len` reported by the server must match the resolved plan.
4. A deterministic arithmetic probe must produce the right answer. Fluency is
   not correctness.
5. If a reasoning parser is configured, `reasoning_content` must be non-empty
   when thinking is enabled — otherwise it is a silent no-op.
6. Pin the image by digest. A floating tag is an unreproducible run.