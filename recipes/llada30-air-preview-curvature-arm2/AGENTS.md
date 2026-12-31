# Agent Instructions — `llada30-air-preview-curvature-arm2`

Immutable, hash-locked recipe pack reproducing **`Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked @ ef620d507cf06233ef7bda67ddacfe4031c1223e`** directly from pristine `inclusionAI/LLaDA3.0-Air-Preview @ 153b6250295304060e8cd0087d092165ed7e0101` (MIT License).

## First Command

```bash
python3 scripts/verify_package.py
```

## Hard Invariants

- **Upstream License:** Governed by the **MIT License** (`LICENSE`, `Copyright (c) Ant Group`), with accompanying Python modules under **Apache License 2.0** (`LICENSE-APACHE-2.0`, `UPSTREAM-NOTICE.md`).
- **Dual-Circuit + Masked-Block Protection:** Always bake fresh from pristine Stock (`153b6250295304060e8cd0087d092165ed7e0101`) using `5σ`-winsorized `r_think_prot` (`q0`) + orthogonal `r_bd_prot` (`q1`) orthogonalized in FP64 against Rank-76 `Q_prot` (`max_q_prot_leak < 1e-12`).
- **Protected Diffusion & Vision Subsystems:** Edit strictly `1,720 / 62,683` (`2.74%`) BF16 weights (`56` dense writers in `L10–37` at `α=2.0/0.8, ρ=10.0` + `1,664` Top-64/512 routed MoE down-projections in `L12–37` at `ra=1.0/0.4, ρ=10.0`). Keep **`60,963 / 62,683` (`97.26%`)** keys byte-exact — especially `model.word_embeddings.weight` (`1/1`), `lm_head.weight` (`1/1`), SolDiff `p_head.*` (`3/3`), TVCE `correction_head.*` (`12/12`), `model.visual.*` (`329/329`), and `linear_proj.*` (`4/4`) so SGLang's native TVCE checksum passes cleanly.
- **Serving Contract (`4× B300` Blackwell `sm_103`):** Use `AsaHIXx/sglang @ d3506c46fcf6` with `deployment-kit/sglang-fa4-blackwell.patch`, `--attention-backend fa4 --enforce-disable-flashinfer-allreduce-fusion`, `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`, `--llada3-fast self-spec`, and explicit `--reasoning-parser ling3 --tool-call-parser ling3`.
