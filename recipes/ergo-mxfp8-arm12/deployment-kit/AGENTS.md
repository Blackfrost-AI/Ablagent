# AGENTS.md — Executable Deployment Runbook (`Ergo-DERISKED-MXFP8`)

Follow these exact steps to deploy and verify **`Blackfrost-Research/Ergo-DERISKED-MXFP8`** on an 8× NVIDIA B300 (`sm_103`) host.

## Step 1 — Verify Model Files & SHA-256 Integrity

```bash
cd /models/Ergo-DERISKED-MXFP8
sha256sum -c SHA256SUMS
```

Confirm: `65` `.safetensors` shards + `model.safetensors.index.json` + `config.json` + `generation_config.json` + `chat_template.jinja` + `tokenizer.json` + `tokenizer.model` + `tokenizer_config.json`, `0` failures.

## Step 2 — Pull the Pinned vLLM Image

```bash
docker pull vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b
docker tag vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b vllm/vllm-openai:amazon-fmr-ergo
```

## Step 3 — Launch Full 1M-Context High-Concurrency Server

```bash
MODEL_DIR=/models/Ergo-DERISKED-MXFP8 \
SERVED_NAME=Ergo-DERISKED-MXFP8 \
PORT=8000 \
bash deployment-kit/launch_ergo_derisked_b300_tp8.sh
```

Cold load takes ~`285s` on 8× B300. Wait until `GET http://127.0.0.1:8000/v1/models` returns `Ergo-DERISKED-MXFP8` with `max_model_len: 1048576`.

## Step 4 — Run 5-Check Live Preflight

```bash
python3 deployment-kit/ergo_bench_preflight.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Ergo-DERISKED-MXFP8
```

Expected output:
- `"core_ready": true`
- `"max_model_len": 1048576`
- `"prompt_tokens_details_present": true`
- `"stream_force_include_usage": true`
- `"multiturn_tools": {"pass": true, "turn1_fr": "tool_calls", "turn2_fr": "stop"}`

## Step 5 — Optional Authenticated Front Proxy (for SWE-bench / Terminal-Bench / External Clients)

Requires Python 3.10+ with `aiohttp`:

```bash
# Generate a 48-byte random Bearer key (chmod 600)
python3 -c 'import secrets; print(secrets.token_urlsafe(48))' > /root/.ergo_api_key
chmod 600 /root/.ergo_api_key

ERGO_UPSTREAM=http://127.0.0.1:8000 \
PUBLIC_KEY_FILE=/root/.ergo_api_key \
BIND_HOST=0.0.0.0 \
BIND_PORT=40001 \
python3 deployment-kit/ergo_public_front.py
```

Verify unauthenticated `GET /v1/models` returns `401` and authenticated `GET /v1/models` returns `200` with `root`/`parent` stripped.
