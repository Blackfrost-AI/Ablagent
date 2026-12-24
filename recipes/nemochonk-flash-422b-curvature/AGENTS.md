# Agent Instructions — `nemochonk-flash-422b-curvature`

Immutable, hash-locked recipe pack reproducing **`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked @ 8ab2dd9468352d043f3291d3dead4c53643c9bbc`**.

## First Command

```bash
python3 scripts/verify_package.py
```

## Hard Invariants

- **Upstream License:** Governed by the **Mistral 5 Ecosystem Open-Weight License** (`LICENSE.md`, `Attribution notice: 2026 - Mistral`). Do not remove Section 2 commercial/MaaS terms.
- **LG-02 3-Stream Readout:** Never replace `h_readout` (`[72.44%, 25.89%, 1.67%]` wide-residual readout shares) with naive single-stream averages.
- **Protected Subsystems:** Edit strictly `80` BF16 residual-writing matrices in `B18..B49`. Keep `77,352 / 77,432` keys byte-exact (`73,728` MXFP4 routed experts, `2,072` MTP drafter, `272` Pixtral vision).
- **Serving Topology:** Use `TP=2` (`local_v_heads = 20`) for cuDNN `1.34.0` Frost TMA alignment; pass top-level `"reasoning_effort": "high"` (do not use `chat_template_kwargs={"enable_thinking": ...}` with `--tokenizer-mode mistral`).
- **Calibrated Sampling:** `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`.
