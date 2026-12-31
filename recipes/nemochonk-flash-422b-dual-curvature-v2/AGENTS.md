# Agent Instructions — `nemochonk-flash-422b-dual-curvature-v2`

Immutable, hash-locked v2 recipe pack reproducing **`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked @ e1936a2c774cba32c810885f69ec6375879068ca`** directly from pristine `mistralai/NemoChonk-Flash-422B-A24B-Preview @ 5941d164b2d55751022d52304750b9878eafac29`.

## First Command

```bash
python3 scripts/verify_package.py
```

## Hard Invariants

- **Upstream License:** Governed by the **Mistral 5 Ecosystem Open-Weight License** (`LICENSE.md`, `Attribution notice: 2026 - Mistral`). Do not remove Section 2 commercial/MaaS terms.
- **Fresh-Start Dual-Axis Subspace:** Always bake from pristine upstream Stock (`5941d164b2d55751022d52304750b9878eafac29`), never stack onto v1 weights. Combine Stock `clean_h_readout` (`q0`) with orthogonal mid-`[THINK]` pivot `clean_piv_safe` (`q1`) in FP64 with MGS protection (`max_prot_leak < 1e-12`).
- **Protected Subsystems:** Edit strictly `90` BF16 residual-writing matrices in `B14..B49` (`ρ = 2.0`, `α = 1.60 / 1.40 / 1.00 / 0.90`). Keep `77,342 / 77,432` keys byte-exact (`73,728` MXFP4 routed experts, `2,072` MTP drafter, `272` Pixtral vision, `12` `B50..B51` dense FFN).
- **Serving Contract:** Pass top-level `"reasoning_effort": "high"` (or `"max"`), `"temperature": 1.0`, `"top_p": 1.0`, `"min_p": 0.005`, `--enable-prompt-tokens-details`, `--enable-force-include-usage`, and `--allowed-origins '["*"]'`.
