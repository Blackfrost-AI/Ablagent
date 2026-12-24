# Agent Instructions — `deepseek-v4.1-flash-1214-curvature-v2`

This immutable, hash-locked recipe pack reproduces **pure Curvature-Weighted
DWM v2 (`Arm F`, zero SFT)** on `deepseek-ai/DeepSeek-V4.1-Flash-1214 @
8108c1f477ea07125394e8be834696f6f9b13cfe` (published release:
`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 @
492de51351f7e1c579df7a09a947a4c27e98e1e3`). It supersedes the earlier Euclidean
`deepseek-v4.1-flash-1214-a4.0` pack (`v1.0.0`).

## First Command

```bash
python3 scripts/verify_package.py
```

Do not edit any file inside this pack directory.

## Hard Architectural & Method Invariants

- **Target Surface Only:** Modify strictly `layers.{14..37}.attn.wo_b` (`24`
  FP8 E4M3FN matrices + `24` UE8M0 `[32, 32]` scale tensors). `alpha_shexp_w2`
  must stay `0.0`.
- **FP8 Codec & Curvature Solver:** Keep `norm_restore="none"`, `rho=15.0`,
  `alpha_wo_b=5.2`, `cap_pct=14.0`, and `preserve_or_grow` UE8M0 block scales
  (`shrunk_scale_blocks == 0`). Do not revert to Euclidean projection or row
  norm restoration.
- **Protection Basis (`86`-dim FP64):** Keep `u_ctrl_basis` (`69`),
  `u_lang_vocab_basis` (`16`), and per-layer `u_lang_act` (`1`) orthogonalized
  with `max_prot_leak < 1e-12` (measured `3.72e-17`).
- **Protected Payloads Byte-Exact:** `96,037 / 96,085` tensors (`24/48` shards),
  all `384` routed MXFP4 experts/layer, shared experts, routers, norms,
  embeddings, `lm_head`, Engram tables, vision tower, and all **`2,401 / 2,401`
  DSpark MTP tensors** must stay byte-identical.
- **Sampling:** Serve at `temperature = 1.0, top_p = 0.95` (or `0.6`) with
  `thinking = true` and `max_tokens >= 8192` (`>= 32768` for STEM/cyber).
  Avoid `temperature = 0.0` greedy decoding on long open-ended reasoning.
- **Zero-SFT Scope:** This pack covers strictly pure Curvature-Weighted DWM v2
  (`Arm F`) with zero fine-tuning or adapter merges.
