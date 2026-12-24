# Serving Guide — `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (`vLLM · TP=2 · 1M Context`)

- **Base Engine Digest:** `vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` (`cudnn 1.34.0`)
- **Mistral 5 Fork Overlay:** `mistral-common==2.0.0rc1` + `https://github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2`) + lossless `NVIDIA_B300_SXM6_AC` tactic mirrors (see [`Dockerfile`](Dockerfile))
- **Validated Hardware:** `2× NVIDIA B300 SXM6` (`sm_103`, `275,040 MiB` / `268.59 GiB` VRAM per GPU, `--tensor-parallel-size 2`); also fits `2× NVIDIA B200` (`180–192 GB` each, `TP=2`) or `4× H200` (`141 GB` each, see topology rule below)
- **Context Length:** `1,048,576` (`1M` full native context)
- **Reasoning & Tool Parsers:** `--tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`
- **Speculative Decoding:** Native `3`-token MTP drafter preserved 100% byte-identical (`2,072 / 2,072` keys) — `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`
- **Auto-Detected Quantization:** `mistral_bf16_mxfp4_mxfp8_routed_experts` (do **not** pass `--quantization` manually)

## Critical Topology Note (`TP=2` vs `TP=4` with cuDNN `1.34.0` Frost TMA)

`NemoChonk-Flash-422B` uses `n_v_heads = 40` (`num_householder = 3`). cuDNN `1.34.0`'s Frost TMA engine requires 16-byte aligned FP32 `beta` outer strides (`local_v_heads % 4 == 0`):
- **`TP=2` (`2× B300` or `2× B200`, `local_v_heads = 20 → 80 B % 16 == 0`):** Passes natively out of the box with full cuDNN Frost TMA prefill + MNNVL all-reduce + `13.42M` FP8 KV tokens (`12.80×` concurrency at `1M` ctx).
- **`TP=4` (`local_v_heads = 10 → 40 B % 16 == 8`):** Triggers `GdpFrostEngine` alignment check unless cuDNN prefill is disabled (FLA Triton fallback).
- **`TP=8` (`local_v_heads = 5`):** Same alignment constraint; use `TP=2` (or `TP=2 × PP=2` on `4× H200`) for native cuDNN Frost TMA.

## Calibrated Operating Sampling (`LT-01` Verified)

A post-DWM `T ∈ {1.0, 0.9, 0.8}` operating-temperature calibration sweep (`454` prompts/temp: `AIME-2024` + `MATH-500` + `HumanEval` + `SecEval-150` + `Cyber-10`) confirmed **`TEMP_CALIBRATION: PASS (T* = 1.0)`** (`430/444 = 96.85%`, `10/10` `Cyber-10`, `0` answer loops, `0` answer CJK).

- **Recommended Sampling:** `"temperature": 1.0`, `"top_p": 1.0`, `"min_p": 0.005`, top-level `"reasoning_effort": "high"` (or `"max"` for deep security auditing / reverse engineering; `"low"` for fast interactive queries).
- **Important API Contract:** Pass `"reasoning_effort"` as a **top-level** request field. Do **not** pass `chat_template_kwargs={"enable_thinking": ...}` with `--tokenizer-mode mistral`. Reasoning tokens are returned cleanly in `message.reasoning` (streaming `delta.reasoning`).

## Measured Capacity & Performance (`2× NVIDIA B300`, `TP=2`)

| Metric | Measured Value |
|---|---|
| **On-Disk Weights (`13` Consolidated Shards)** | **`240.57 GiB`** (`258,306,156,677 B`, `77,432` tensors) |
| **FP8 `fp8_ds_mla` KV Cache Pool** | **`13,424,374` tokens** (`109.79 GiB` extended = **`12.80×`** concurrency at full `1M` context) |
| **BS=1 Streaming Decode / TTFT** | **`132.3 tok/s`** · **`TTFT = 0.363s`** (`1,024` tokens, live `3`-token MTP) |
| **Batched Throughput (`conc=64`, `STEM-922`)** | **`~2,044 tok/s`** aggregate (`1.79M` tokens in `877.4s`) |
| **Native `3`-Token MTP Acceptance** | **`2.428 tok/step`** live across `2.57M` generated tokens (`68.4% / 45.1% / 29.3%` pos `0/1/2` — **`98.8%`** of Stock `2.458`) |
| **Readiness Ladder (`7 / 7` Rungs)** | `17 * 23 = 391` (`reasoning` separated `73` chars), `echo_probe` tool call PASS (`0.683s`), `COBALT-917` multi-turn recall PASS (`0.574s`) |
