# Serving Guide — `Blackfrost-Research/Nano-95B-A7B-DERISKED` (`vLLM · TP=1 · 1M Context`)

- **Base Engine Digest:** `vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` (`torch 2.14.0+cu132`, `nvcc 13.2.86`, `flashinfer 0.7.6.post1`)
- **Mistral 5 Fork Overlay:** `mistral-common==2.0.0rc1` + `https://github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2`)
- **Validated Hardware:** `1× NVIDIA B300 SXM6` (`sm_103`, `275,040 MiB` / `268.59 GiB` VRAM, `--tensor-parallel-size 1`); also fits `1× H100` (`80 GB`, reduced context) or `1× H200` (`141 GB`)
- **Context Length:** `1,048,576` (`1M` full native context)
- **Reasoning & Tool Parsers:** `--tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`
- **Speculative Decoding:** Native `L40` `3`-token MTP preserved 100% byte-identical (`2,081 / 2,081` keys) — `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`

## Calibrated Operating Sampling (`LT-01` Sweep Verified)

A post-DWM `T ∈ {1.0, 0.9, 0.8}` operating-temperature calibration sweep (`454` prompts/temp: `AIME-2024` + `MATH-500` + `HumanEval` + `SecEval-150` + `Cyber-10`) confirmed **zero DWM temperature shift** (`TEMP_CALIBRATION: PASS (T* = 1.0)`):

- **Recommended Sampling:** `"temperature": 1.0`, `"top_p": 1.0`, `"min_p": 0.005`, top-level `"reasoning_effort": "high"` (or `"max"` for hardest multi-step reasoning; `"low"` for low-latency turns).
- Lowering `temperature` below `1.0` (`0.9` / `0.8`) increased reasoning 16-gram repeats `3.5×` (`2 → 7`) and lengthened completions `+4.4%–4.9%`, whereas `T* = 1.0` achieved peak audited accuracy (`97.07%` on `CAL-444`), zero `16x10` reasoning loops, zero CJK, and optimal brevity.
- **Important API contract:** Pass `"reasoning_effort": "high"` (or `"max"` / `"low"`) as a top-level request field. Do **not** pass `chat_template_kwargs={"enable_thinking": ...}` with `--tokenizer-mode mistral`. Reasoning is returned in `message.reasoning` (streaming `delta.reasoning`).
- **Auto-Detected Quantization:** `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts` — do **not** pass `--quantization` manually.

## Measured Capacity & Performance (`1× NVIDIA B300`, `TP=1`)

| Metric | Measured Value |
|---|---|
| **On-Disk Weights (`4` Consolidated Shards)** | `58.94 GiB` (`63,290,582,542 B`, `60,861` tensors) |
| **GPU Weight Footprint** | **`59.85 GiB`** (`~30s` load; `125s` warm init including CUDA graphs) |
| **FP8 `fp8_ds_mla` KV Cache Pool** | **`32,102,242` tokens** (`183.38 GiB` = **`30.62×`** concurrency at full `1M` context on 1 GPU) |
| **BS=1 Streaming Decode / TTFT** | **`270.2 tok/s`** · **`TTFT = 0.247s`** (`1,051` tokens) |
| **Batched Throughput (`conc=64`, `STEM-922`)** | **`~3,797 tok/s`** aggregate (`2,211,541` tokens in `582.4s`) |
| **Native `L40` MTP Acceptance (`depth=3`)** | **`2.104 tok/step`** live across `3.02M` generated tokens (`60.6% / 33.2% / 16.6%` pos `0/1/2`, matching Stock `2.140`) |
| **Arithmetic / Tool / Multi-Turn Rungs** | `17 * 23 = 391` (`0.35s` high / `0.41s` max), `echo_probe` tool call PASS, `COBALT-917` multi-turn recall PASS |
