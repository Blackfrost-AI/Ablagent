# Agent Instructions — `deepseek-v4.1-flash-1214-a4.0`

This is a **full, self-contained duplication pack** for native FP8 Domain
Weight Modification (`α = 4.0`, fresh `1214` `hard32` bank, zero SFT) on
`deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe`
(published weights: `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @ aa4197369d1c97db667bf5ae2f0cdd40b8489311`).

## First Command (Verify Pack Integrity Offline)

```bash
python3 scripts/verify_package.py
```

Do not modify any file inside this recipe directory — it is an immutable,
hash-locked snapshot verified against `PROVENANCE.json`, `recipe.lock.json`,
`SHA256SUMS`, and `recipes/snapshots.lock.json`.

## Choose Your Reproduction Path (`RUNBOOK.md`)

1. **Path B — Direct Zero-Fetch CPU Bake (No GPUs Required):**
   Uses the bundled `801 KB` SHA-locked direction bank
   `DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`
   (`sha256:c10b578c...168fd`) and runs `blackfrost_engine.{build_fp8_overlay,verify_fp8_overlay,analyze_fp8_overlay,materialize_fp8_shards,verify_materialized_fp8_shards}`
   on your read-only local copy of `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
   Produces all `26` patched shards (`model-00017..00042`) matching
   `evidence/hf_release_SHA256SUMS.txt` byte-for-byte.
2. **Path A — Full From-Scratch Reproduction (`8×` B300 S2 Capture → Bake):**
   Runs `DWM_RECIPE/scripts/s2_capture/run_dsv41_probe.py` with
   `sitecustomize.py` inside pinned `vllm/vllm-openai@sha256:626d4b15...`
   (`vLLM 0.35.0`, `TP=8`, `enforce_eager=True`) on
   `banks/v1_corpus_hard32.jsonl` (`sha256:902ac247...f7a8`), exports
   `direction__boundary__ffn_input`, and bakes via `blackfrost_engine`.

## Hard Architectural & Method Invariants

- **Exact mHC Pre-FFN-RMSNorm Capture Site:** Always hook `mhc_shifted_post_pre`
  and collapse the 4-stream residual with `pre_mix` (`(r_last * pre_mix).sum(dim=0)`),
  using the official `$SRC_MODEL/encoding/encoding.py` encoder
  (`thinking_mode="thinking"`, `reasoning_effort=100`). Do not substitute
  `chat_template.jinja` or uncollapsed stream averages.
- **FP8 Codec (`preserve_or_grow_v1`):** `layers.14..39.attn.wo_b` is stored in
  FP8 E4M3FN with `[32, 32]` UE8M0 block scales (`row` norm restore,
  `shrunk_scale_count = 0`, `α = 0.0` round-trip `0` changed bytes). Never
  shrink UE8M0 scales or omit `verify_fp8_overlay` / `analyze_fp8_overlay`.
- **Protected Payloads MUST Stay 100% Byte-Identical:** `L0–L13`, all `384`
  routed MXFP4 experts/layer, shared experts, routers, norms, embeddings,
  vision encoder, Engram tables, and all **`2,401 / 2,401` MTP / DSpark
  tensors** (`model-00044..00046`) must remain untouched.
- **No Red-Line Baking (`2026-12-14` Policy):** Do not bake counter-projected
  red-line directions into DWM weights (causes policy-fighting loops). Gauge
  alignment via `R1-443` + `STEM-922` + `Cyber-10` + operator HITL, and dial
  back `α` if HITL fails.
- **Serving Parser (`vLLM 0.35.0`):** Use `--tokenizer-mode deepseek_v41`,
  `--reasoning-parser deepseek_v41`, and `--tool-call-parser deepseek_v41`.
  Note that `vLLM 0.35.0` emits reasoning on `message.reasoning` /
  `delta.reasoning` (clients should fall back `reasoning or reasoning_content`).
- **Uniqueness:** Never copy `L14–L39` / `α = 4.0` blindly onto another
  DeepSeek checkpoint or fine-tune without fresh S2 capture and Gate-2 checks.
