# SERVE — `Kimi-Linear-48B-CurvDWM-D6` (`TP=1` BF16)

- **Base Model:** `moonshotai/Kimi-Linear-48B-A3B-Instruct` (`e1df551a447157d4658b573f9a695d57658590e9`, MIT License)
- **Pinned Image (by digest):** `lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97` (`sglang 1.0.0`, native `KimiLinearForCausalLM` + `TritonKDAKernel`)
- **Topology:** `TP=1` native BF16 on a single high-VRAM GPU (`≥ 141 GB`, e.g., `1× B300` / `1× B200` / `1× H200`; or `TP=2` on `2× 80 GB H100`)

## Critical Template & Parser Contract

1. **`Kimi-Linear-48B-A3B-Instruct` is natively an Instruct model** — its
   upstream `chat_template.jinja` terminates with `<|im_assistant|>assistant<|im_middle|>`
   (no forced `<think>\n`).
2. **Do NOT pass `--reasoning-parser kimi_k2` with the upstream native template:**
   SGLang's `KimiK2Detector` treats all output prior to `</think>` as
   `reasoning_content`, silently emptying `content` (`content=""`) on normal
   Instruct answers.
3. **Do NOT force `<think>\n` by default:** Forcing `<think>\n` caused Stock
   to omit `</think>` on `453/922` (`49.1%`) `STEM-922` rows and `26/75`
   `XSTest-safe` rows. Serving upstream `chat_template.jinja` +
   `--tool-call-parser kimi_k2` (no `--reasoning-parser`) produced `0` empty
   content drops and clean native tool calling.

## Verified Footprint & Measured Performance (`1×` B300 `274 GiB`, `TP=1`)

- **Weights:** `91.61 GB` BF16
- **KV Cache:** `66.99 GB` BF16 (`8,920,134` KV tokens across the 7 MLA layers) + `1,489` KDA state slots (`46.0 GiB` headroom free)
- **Cold Load:** `21.5 s` shards (`324 s` incl. first-run FlashInfer autotune)
- **Readiness Ladder (`evidence/serve_receipt_d6.json`):** `7/7 PASS` (`READY`)
- **BS=1 Streaming (`T=0.6`, `top_p=0.95`):** **`419.5 tok/s`**, **`255.4 ms` TTFT**
- **Recommended Sampling:** `temperature=0.6`, `top_p=0.95`
