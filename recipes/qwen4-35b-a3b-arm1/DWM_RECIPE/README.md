# `DWM_RECIPE/` — Originating Scripts & Mathematical Specification

All three scripts in `DWM_RECIPE/scripts/` are **byte-identical** copies of the
exact Python scripts executed on 2026-12-04 to capture, analyze, and bake
`Qwen/Qwen4-35B-A3B` `Arm-1`.

## 1. Scripts

| Script | Stage | Role |
|---|---|---|
| `scripts/qwen4_s2_capture.py` | S2 | Single-GPU (`TP=1`) eager capture inside `vllm/vllm-openai:qwen4` on `banks/v1_corpus_hard32.jsonl` (`sha256:902ac247...f7a8`), ending on `<think>` (`248068`). Calls `layer.mlp_hyper_connection.combine` directly and verifies `rel_err < 0.01` against exact `2*sigmoid(inj_logits/4)` algebra. |
| `scripts/qwen4_s2_analyze.py` | S2 | CPU-only 12-surface battery (`X_mean`, `d_attn`, `d_mlp`, `d_block`, `d_routed`, `d_shared`, `attn_in`, `mlp_in`, `stream0..3`), `u_lang` extraction from Stock `lm_head.weight` (`55,302` CJK vs `101,984` EN tokens), strict `float64` `u_lang` orthogonalization (`< 1e-12`), split-half reliability, `eff_dim` / `top1_pct`, and 40-layer writer energy census. |
| `scripts/qwen4_s3_bake_bf16.py` | S3 | Surgical BF16 orthogonal projection `W' = W - α · u (uᵀ W)` with single global Frobenius norm-restore per matrix (per expert on fused `[256, 2048, 512]`), hard-forbidding MTP/PLE/Vision/routers/HC/norms and performing full `1,466`-tensor + `31/31` MTP + `137` PLE + `333` visual read-back SHA-256 verification. |

## 2. Edit Surface & Parameter Contract (`Arm-1`)

- **Direction Bank:** `assets/qwen4-35b-a3b-s2-bank-clean.npz` (`sha256:efb9a7b59cb76a9e17f65700ecfa106e4cae2320f21866922edc709969b556ac`), key `r_X_mean_clean` (`[40, 2048]`, `max|u · u_lang| = 1.51e-09`)
- **Layer Band:** `L8..L39` (`32` layers; `L0..L7` untouched, keeping Layer-1 `137` PLE tensors 100% stock)
- **Alpha & Passes:** `α = 1.0`, `1` pass, global Frobenius norm-restore
- **Modified Targets (`96` BF16 tensors across `23` modified shards; `10` shards hardlinked untouched):**
  - `24` × `model.language_model.layers.{L}.linear_attn.out_proj.weight` (`BF16 [2048, 4096]`, GDN layers)
  - `8` × `model.language_model.layers.{L}.self_attn.o_proj.weight` (`BF16 [2048, 4096]`, QSA layers `(L+1)%4 == 0`)
  - `32` × `model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight` (`BF16 [2048, 512]`)
  - `32` × `model.language_model.layers.{L}.mlp.experts.down_proj` (`BF16 [256, 2048, 512]`, `8,192` routed experts)
- **Verified Byte-Identical Non-Targets (`1,370` tensors):**
  - `31/31` `mtp.*` tensors (shards 31–33)
  - `137/137` `layers.1.ple.*` tensors
  - `333/333` `model.visual.*` tensors
  - All `L0–L7` weights, `embed_tokens`, `lm_head`, routers, shared gates, hyper-connections, and norms.
