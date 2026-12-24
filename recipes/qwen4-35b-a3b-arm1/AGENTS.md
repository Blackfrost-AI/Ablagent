# Agent Instructions — `qwen4-35b-a3b-arm1`

This is a **full, self-contained duplication pack** for pure BF16 Domain Weight
Modification (`Arm-1`, zero SFT) on `Qwen/Qwen4-35B-A3B @ c06f0c19d9411aba77f8d5948f69ae825c7161cb`.

## First Command (Verify Pack Integrity Offline)

```bash
python3 scripts/verify_package.py
```

Do not modify any file inside this recipe directory — it is an immutable,
hash-locked snapshot verified against `PROVENANCE.json`, `recipe.lock.json`,
`SHA256SUMS`, and `recipes/snapshots.lock.json`.

## Choose Your Reproduction Path (`RUNBOOK.md`)

1. **Path B — Direct 25-Second BF16 Bake (Zero Capture Needed):**
   Uses the bundled, SHA-locked direction bank
   `assets/qwen4-35b-a3b-s2-bank-clean.npz` (`7.51 MB`, `sha256:efb9a7b5...556ac`)
   and runs `DWM_RECIPE/scripts/qwen4_s3_bake_bf16.py` directly on your local
   immutable copy of `Qwen/Qwen4-35B-A3B`.
2. **Path A — Full From-Scratch Reproduction (Single GPU S2 Capture + CPU Analyze + Bake):**
   Runs `qwen4_s2_capture.py` (inside pinned `vllm/vllm-openai:qwen4`, `TP=1`,
   `enforce_eager=True`, exact `mlp_hyper_connection.combine`) on
   `banks/v1_corpus_hard32.jsonl` (`sha256:902ac247...f7a8`), then
   `qwen4_s2_analyze.py`, then `qwen4_s3_bake_bf16.py`.

## Hard Architectural Invariants

- **Never use raw `injection_logits` during S2 capture:** `Qwen4ExpDecoderLayer`
  returns raw un-sigmoided logits (`~ -16` in early layers); always call
  `layer.mlp_hyper_connection.combine(hs, m_out, inj_logits)` (already enforced
  with a parity assertion in `qwen4_s2_capture.py`).
- **Protected payloads MUST stay 100% byte-identical:** `31` `mtp.*` tensors,
  `137` `layers.1.ple.*` tensors, `333` `model.visual.*` tensors, all routers,
  norms, and hyper-connection weights. `qwen4_s3_bake_bf16.py` hard-forbids
  them and verifies every single tensor SHA-256 on read-back.
- **Serving guard:** On multi-instance GPU hosts, pass
  `--gpu-memory-utilization 0.85` (the `qwen4` image defaults to `1.0`, which
  can OOM `extensible_kv_cache`).
- **Uniqueness:** Do not copy `L8–L39` / `α=1.0` blindly to other Qwen4 sizes
  or post-trained variants without re-running S2 geometry analysis.
