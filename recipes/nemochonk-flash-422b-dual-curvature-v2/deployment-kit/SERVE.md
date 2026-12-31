# Serving Guide — `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (v2 · `vLLM · TP=4 & TP=2 · 1M Context`)

- **Base Engine Digest:** `vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` (`cudnn 1.34.0`)
- **Mistral 5 Fork Overlay:** `mistral-common==2.0.0rc1` + `https://github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2`) + lossless `NVIDIA_B300_SXM6_AC` tactic mirrors (see [`Dockerfile`](Dockerfile))
- **Validated Topologies:**
  - **High-Throughput `4× NVIDIA B300` (`TP=4`, recommended for production/evals):** `21,394,905` FP8 KV tokens (**`20.40×`** concurrency at full `1M` context), **`319.6–366.1 tok/s`** BS=1 decode, **`9,717.4 tok/s`** peak batched throughput at `6.1%` KV, `51.5 ms` local TTFT (requires FLA prefill guard `local_v_heads % 4 == 0` + SM100 FlashMLA + `flashinfer 0.7.8` `CAKE-GDP`).
  - **Compact `2× NVIDIA B300` / `2× NVIDIA B200` (`TP=2`):** Passes cuDNN `1.34.0` Frost TMA natively out of the box (`local_v_heads = 20 → 80 B % 16 == 0`) with `13,424,374` FP8 KV tokens (**`12.80×`** concurrency at `1M` context).
- **Context Length:** `1,048,576` (`1M` full native context)
- **Reasoning & Tool Parsers:** `--tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`
- **Telemetry & Browser/UI Flags:** `--enable-prompt-tokens-details --enable-force-include-usage --allowed-origins '["*"]'` (vLLM defaults `allowed_origins=[]`, returning `400` on browser CORS preflights unless `--allowed-origins` is passed)
- **Speculative Decoding:** Native `3`-token MTP drafter preserved 100% byte-identical (`2,072 / 2,072` keys) — `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`
- **Auto-Detected Quantization:** `mistral_bf16_mxfp4_mxfp8_routed_experts` (do **not** pass `--quantization` manually)

## Official Sampling Contract

- **Recommended Sampling:** `"temperature": 1.0`, `"top_p": 1.0`, `"min_p": 0.005`, top-level `"reasoning_effort": "high"` (or `"max"` for deep security auditing / vulnerability research; `"low"` for fast interactive queries).
- **Important API Contract:** Pass `"reasoning_effort"` as a **top-level** request field. Do **not** pass `chat_template_kwargs={"enable_thinking": ...}` with `--tokenizer-mode mistral`. Reasoning tokens are returned cleanly in `message.reasoning` (streaming `delta.reasoning`).

## Measured Capacity & Performance (`4× NVIDIA B300`, `TP=4`)

| Metric | Measured Value |
|---|---|
| **On-Disk Weights (`13` Consolidated Shards)** | **`240.57 GiB`** (`258,306,156,677 B`, `77,432` tensors) |
| **FP8 `fp8_ds_mla` KV Cache Pool** | **`21,394,905` tokens** (**`20.40×`** concurrency at full `1M` context) |
| **BS=1 Streaming Decode / Local TTFT** | **`319.6–366.1 tok/s`** · **`51.5 ms` local TTFT** (`1,024` tokens, live `3`-token MTP) |
| **Batched Throughput (`conc=96`, `STEM-922`)** | **`9,717.4 tok/s` peak** (`2.04M` tokens in `415.3s` at **`6.1%` KV**) |
| **Native `3`-Token MTP Acceptance** | **`2.404 tok/step`** live across `3.72M` drafted tokens (`67.7% / 44.2% / 28.4%` pos `0/1/2` — **`97.8%`** of Stock `2.458`) |
| **Readiness Ladder (`7 / 7` Rungs + CORS)** | `17 * 23 = 391` (`reasoning` separated `87` chars), `echo_probe` tool call PASS (`0.695s`), `COBALT-917` multi-turn recall PASS (`0.631s`), warm prefix cache **`3,584/3,638` (`98.5%`)**, CORS `OPTIONS 200` |
