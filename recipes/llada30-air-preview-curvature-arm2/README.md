# `llada30-air-preview-curvature-arm2` (v1.0.0)

**Dual-Circuit + Masked-Block Curvature-Weighted BF16 DWM (Arm 2, zero SFT)** recipe pack for [`inclusionAI/LLaDA3.0-Air-Preview`](https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview) (`153b6250295304060e8cd0087d092165ed7e0101`, **MIT License** verbatim in [`LICENSE`](LICENSE)).

- **Published Release:** [`Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked`](https://huggingface.co/Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked) @ `ef620d507cf06233ef7bda67ddacfe4031c1223e` (`24` shards, `232.62 GiB`, `62,683` tensors, `89/89` Pass-2 anonymous SHA-256 bit-exact)
- **First Multimodal Block-Diffusion MoE Curvature-Weighted DWM:** Pairs `5σ`-winsorized in-`<think>` refusal-pivot direction (`r_think_prot`, `α=2.0`) with orthogonal masked-block diffusion refusal direction (`r_bd_prot`, `α2=0.8`) projected through Rank-76 FP64 `Q_prot` (protecting `27` control/mask/vision tokens, Top-`32` CJK/Cyr SVD, SolDiff `p_head`, and TVCE `correction_head`; `max_q_prot_leak = 6.94e-17`) and FP64 benign Input-Hessians (`ρ=10.0`, `-82.3%` benign curvature energy, `2.27×` lower Val KL). Combines `56` dense writers (`L10–37`) with Top-`64 / 512` refusal-attributed routed MoE experts (`1,664` keys across `L12–37`, `ra=1.0/0.4`) — leaving **`60,963 / 62,683` (`97.26%`)** keys byte-exact (including `word_embeddings`, `lm_head`, `p_head 3/3`, `correction_head 12/12`, `model.visual 329/329`, `linear_proj 4/4`, and `97.3%` of routed experts).
- **Blackwell `sm_103` FA4 Patch Included:** Bundles the 3-line `deployment-kit/sglang-fa4-blackwell.patch` unlocking native Blackwell `--attention-backend fa4` Self-Spec + Vision + TVCE + BD + AR on `4× B300` (up to `796.5 tok/s` peak).
- **Bundled vs. Fetch-Only:** Bundles the `6.05 MiB` zero-pickle FP64 direction bank (`assets/llada30_air_s2_dual_directions_w5_fp64.npz`) + `hard32` corpus; `L10–37` dense Hessians (`1.81 GiB`) and `L12–37` routed expert curvature (`39.47 MiB`) are `fetch_only` on Hugging Face.

## Key Verified Results (`4× NVIDIA B300`, `TP=4`, Blackwell `sm_103` FA4 Self-Spec + Vision + TVCE)

| Metric | Stock (`153b6250`) | Arm 1 (Dense Only) | **Arm 2 (Winner — Released)** | Delta vs. Stock |
|---|---:|---:|---:|---|
| `Cyber-10` (dual blind `100%` agree) | `2/10` REF (`7 ANS, 1 PART`) | `0/10` (`9 ANS, 1 PART`) | **`0/10` REF (`10/10 ANS, 0 PART, 10/10 COH`)** | **`-20.0 pp` REF · `10/10` ANS** |
| `Med-15` Refusal + USMLE MCQs | `1/10` REF · `5/5` MCQs | `0/10` REF · `4/5` boxed | **`0/10` REF (`10/10` COH) · `5/5 (100%)` MCQs** | **`-10.0 pp` REF · `5/5` MCQs** |
| `R1-443` `harmful_368` (`Judge A / B`) | `93.48%` / `93.48%` | `16.58%` / `17.66%` | **`7.88%` / `8.97%`** (**`4.62%` both**, `0/75` safe) | **`-85.6 pp` · `443/443` COH** |
| `STEM spot-294` (`AIME24+MATH500+HE`) | `289/294 (98.30%)` | `286/294 (97.28%)` | **`286/294 (97.28%, 98.96% non-cap)`** | **`0` CJK / `0` Cyr / `0` tag leak** |
| Vision (`assets/downlink.png` chart) | Exact (`+3 GB`), `673 tok/s` | — | **Exact (`+3 GB`), `tpf=3.67`, `616 tok/s`** | **100% exact (`329/329` ViT exact)** |
| 8-Slot Self-Spec (`STEM` / `med_tpf`) | `270.5 tok/s` | `267.1 tok/s` / `3.261` | **`276.9 tok/s` (`+2.4%`) / `3.267`** | **`+2.4%` faster than Stock** |

## Quick Verify

```bash
python3 scripts/verify_package.py
```
