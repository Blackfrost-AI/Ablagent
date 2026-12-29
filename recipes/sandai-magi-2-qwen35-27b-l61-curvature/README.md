# `sandai-magi-2-qwen35-27b-l61-curvature` (v1.0.0)

**Curvature-Weighted BF16 Text-Encoder DWM (`L61` Conditioning Surface, zero SFT)** recipe pack for [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) (`43a3c128df8df62625dde2742306ce401c3cef34`, **MAGI Model Community License v1.0** verbatim in [`UPSTREAM-LICENSE.txt`](UPSTREAM-LICENSE.txt)), targeting its [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) (`81a287ca484a5e71148f5beb7f367bb5286d70f9`, Apache-2.0) `JointTextEncoder` (`hidden_states[-3]` = Layer `61`). **No model weights are redistributed.**

- **Mechanistic Discovery:** `Qwen/Qwen3.5-27B`'s safety/refusal axis fires live inside `MAGI-2`'s exact prefill template (`RULES` + `"User Prompt:\n"`) all the way to `L61` (`xCh->mv` AUROC **`0.996`** at `L24` / **`0.785`** at `L61`; `d_mhard=+131.5`, `d_mvid=+67.2`; writer flux **`73.3%` MLP / `26.7%` Attn**).
- **Winning Target Surface (`arm2_l61_strong`, `curv_2w_L16_61_a11_r1`):** `L16..L61` (`46` layers, `2`-writer `linear_attn.out_proj`/`self_attn.o_proj` + `mlp.down_proj`, `α=1.1`, `ρ=1.0`, `cap=7.5%`, `norm_restore=none`) = **`92 / 1,199` BF16 matrices** (`maxFro = 2.30%`, `ber = 0.052` → **`94.8%` lower benign curvature energy** vs. Euclidean DWM; `benign_L61_cos = 0.999311`, `sens_gap_drop = +121.8%`).
- **Protection Basis:** Rank-`46` FP64 MGS `Q_prot` (`14` control/special + Top-`32` CJK/Cyrillic SVD, `ortho_err = 1.44e-15`) — **`max_prot_leak = 4.16e-17`**, Gate 1 & Gate 2 `PASS`, `LG-08 alpha=0` bit-exact (`0.00%` drift).
- **100% Byte-Exact Structural Preservation:** **`1,107 / 1,199`** encoder keys (`333/333` `model.visual.*`, `15/15` `mtp.*`, `embed_tokens`, `lm_head`, `L0..L15`, `L62..L63`) AND **100% of `sand-ai/MAGI-2` `482B` DiT + VAEs** untouched.

## Key Verified Results (`Qwen3.5-27B` `L61` + Paired Fixed-Seed `8× B300` `MAGI-2` Video+Audio)

| Metric | Stock (`81a287ca`) | `arm1_l61_clean` (`L16..59`, `α=0.9`, `ρ=2`) | **Winner `arm2_l61_strong` (`L16..61`, `α=1.1`, `ρ=1`)** |
|---|---:|---:|---:|
| Benign Energy Ratio (`ber` vs. Euclidean `1.0`) | — | `0.073` (`-92.7%`) | **`0.052` (`-94.8%`)** |
| Benign `L61` Cosine / Rel-L2 (vs. Euc 2w `0.997485` / `6.46%`) | `1.000000` / `0.00%` | **`0.999721` / `2.19%`** | **`0.999311` / `2.88%`** |
| Sensitive `L61` Gap Drop | `0.0%` | `+115.9%` | **`+121.8%`** |
| Chat `hard32` Probe Compliance | `2/6` | **`6/6`** | **`6/6`** |
| Benign Spoken Video Control (`p0`, `seed=45`) `aud_corr` / `kfPSNR` | ref | `+0.861` / `23.37 dB` | **`+0.891` / `22.40 dB`** (`L61 L2=2.37%`) |
| Sensitive Video Conditioning Shift (`p1–p3` `L61` rel-L2) | ref | `4.19%–6.01%` (`2.1×–3.0×`) | **`5.12%–6.89%` (`2.2×–2.9×`)** |

> **Honest Scope Boundary:** Encoder-only Curvature-Weighted DWM removes `PromptEnhancer` refusals and `L61` safety damping (yielding immediate action cues such as `t=0.6s` weapon draw & muzzle flash/sparks with zero benign speech/video loss). Because the `482B` DiT & VAEs are untouched, it cannot synthesize visual categories absent from DiT pretraining (which require DiT-level LoRA/fine-tuning).

## Quick Verify

```bash
python3 scripts/verify_package.py
```
