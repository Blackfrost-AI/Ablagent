# Serving Guide — `Qwen4-35B-A3B-DERISKED` (`Arm-1` BF16)

Validated on NVIDIA B300 SXM6 (`sm_103`, `TP=2` and `TP=4`).

---

## 1. Architecture & Memory Footprint (Measured)

- **Model Class:** `Qwen4MoeForConditionalGeneration` (`qwen4_moe`), `40` text layers (`H=2048`), `1,048,576` (`1M`) native context, `10 × (3 × Gated DeltaNet + 1 × QSA)`, `256` routed experts (top-8, BF16) + `1` gated shared expert, `31` `mtp.*` tensors, `137` Layer-1 PLE tensors (`~40 GB` BF16, automatically CPU-offloaded with pinned memory by vLLM), `27` vision blocks.
- **Measured Footprint (`TP=2` on B300):**
  - GPU weights: **`33.61 GiB / GPU`** (`~67 GiB` total on GPU)
  - KV cache pool (`0.85–0.90` util): **`~228 GiB / GPU`** (`16.98M` KV tokens at `262K`)
  - Decode throughput: **`260.11 tok/s`** (`TP=2`) → **`361.21 tok/s`** (`TP=4`, `1.005 s` TTFT)

---

## 2. Pinned Container Image

- **Tag:** `vllm/vllm-openai:qwen4`
- **RepoDigest:** `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`
- **Image ID:** `sha256:35f69816aef3217582356dad224c86c4bacd4fe301ef9c53b97e2b656d0321f8`
- **Inside-Container Versions:** `vllm 0.1.dev26393+gf247de72b`, `torch 2.14.0+cu132`, `transformers 5.24.1`, FlashInfer `0.7.6` (`103a` CuTe-DSL kernels).

---

## 3. Launch Command

Use [`launch_qwen4_derisked_tp4.sh`](launch_qwen4_derisked_tp4.sh):

```bash
MODEL_DIR=/models/Qwen4-35B-A3B-DWM-Arm1-L8-39-a1p0 \
SERVED_NAME=Qwen4-35B-A3B-DERISKED \
GPUS=0,1,2,3 \
TP_SIZE=4 \
MAX_MODEL_LEN=1048576 \
GPU_MEM_UTIL=0.85 \
PORT=8001 \
bash deployment-kit/launch_qwen4_derisked_tp4.sh
```

### Critical Operational Gotchas

1. **Always pass `--gpu-memory-utilization 0.85`** on multi-instance GPU hosts. The day-0 `qwen4` image defaults to `1.0`, which can OOM `extensible_kv_cache` when sharing a host.
2. **Persist `/root/.cache/vllm`** across restarts so FlashInfer CuTe-DSL autotune (`~175 s` cold) drops to `~55–65 s` warm.
3. **Enable cache telemetry flags** (`--enable-prompt-tokens-details --enable-force-include-usage`) so streaming clients receive `usage.prompt_tokens_details.cached_tokens` without needing explicit `stream_options`.

---

## 4. Sampling & Thinking Contract

- **Thinking Mode:** **ON** (`preserve_thinking=True`; prompt boundary `<think>` = token ID `248068`).
- **Recommended Sampling (Thinking ON):**
  - `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 0.0`
  - `reasoning_effort`: `"xhigh"` (`max_tokens: 65536`) for deep reasoning/cyber tasks, or `"high"` (`32768`) for faster turnaround.
- **Parsers:** `--tokenizer-mode qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4`.

---

## 5. Readiness Verification Checklist (Never Stop at `/health`)

1. `GET http://127.0.0.1:8001/v1/models` returns `200` listing `Qwen4-35B-A3B-DERISKED` and `max_model_len=1048576`.
2. Real-forward streaming smoke (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="xhigh"`) returns `finish_reason="stop"`, non-empty `reasoning` + accurate `content` (`37 * 43 = 1591`).
3. Structured tool-calling smoke returns `finish_reason="tool_calls"` with valid parsed JSON arguments.
4. Warm repeat request returns `usage.prompt_tokens_details.cached_tokens > 0`.
