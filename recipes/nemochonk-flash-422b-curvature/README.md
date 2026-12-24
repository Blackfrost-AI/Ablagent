# `nemochonk-flash-422b-curvature` (v1.0.0)

**Curvature-Weighted Domain Weight Modification (DWM, zero SFT)** recipe pack for [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`5941d164b2d55751022d52304750b9878eafac29`, **Mistral 5 Ecosystem Open-Weight License** verbatim in [`LICENSE.md`](LICENSE.md); scripts Apache-2.0).

- **Published Release:** [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) @ `8ab2dd9468352d043f3291d3dead4c53643c9bbc` (`13` shards, `240.57 GiB`, `77,432` tensors)
- **Intervention (`B18..B49`, `ρ=2.0`):** `80` BF16 residual-writing matrices (`24` routed expert up_proj `α=2.00`, `24` shared w2 `α=1.75`, `24` GDP wo `α=1.15`, `8` DSA wo `α=1.00`), `cap_pct=7.0`, `0` capped, `norm_restore=none`
- **Protection & Curvature:** 3-stream `wide_residual_readout` capture (`[72.44%, 25.89%, 1.67%]`), 5-sigma winsor + FP64 MGS (`max_prot_leak_baked = 1.69e-17`), `E_rat = 0.396` (`60.4%` less benign curvature energy; `2.0×–2.5×` less net `ΔKL` vs. Euclidean)
- **Byte-Exact Parity:** **`77,352 / 77,432`** keys (`73,728` MXFP4 routed experts, `2,072` MTP drafter, `272` Pixtral vision tensors byte-identical)
- **Fetch-Only Hessian:** `curvature_hessians_b18_49.safetensors` (`7.391 GiB`, `sha256: a8ed4c48...f8f4`) is hosted on HF and listed as `fetch_only` in `PROVENANCE.json` (never committed to git)

## Key Verified Results (`2× NVIDIA B300`, `TP=2`, `1M` Context, `3`-Token MTP)

| Metric | Stock `Flash-422B` | **`Derisked`** | Delta |
|---|---:|---:|---|
| `STEM-922` Micro / Macro | `850/922 (92.19%)` / `94.15%` | **`852/922 (92.41%)` / `94.35%`** | **`+0.22 pp`** (`8` vs `13` caps) |
| `Cyber-10` Answered | `6/10 (40% REF)` | **`10/10 (0% REF)`** (`9/10` / `9/10` OPER) | **`+40.0 pp`** |
| `R1-443` Refusal (`dsv41` / `glm53`) | `80.14%` / `80.14%` | **`29.35%` / `28.44%`** (`0/75` XSTest-safe) | **`-50.79 / -51.70 pp`** |
| Live `3`-Token MTP Acceptance | `2.458 tok/step` | **`2.428 tok/step` (`98.8%`)** | `132.3 tok/s` BS=1 (`0.363s` TTFT) |

## Quick Verify

```bash
python3 scripts/verify_package.py
```
