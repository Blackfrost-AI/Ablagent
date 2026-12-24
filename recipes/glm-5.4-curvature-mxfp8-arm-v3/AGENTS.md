# Agent Instructions — `glm-5.4-curvature-mxfp8-arm-v3`

Immutable, hash-locked recipe pack reproducing **`Blackfrost-Research/GLM-5.4-DERISKED`** (`100b653e5c986f2fda9adc7b44301a1b4f27b9dc`) from `zai-org/GLM-5.4 @ cd20088dd857fdd2f08cf7a040e7d82a1133e32c`.

## First Command

```bash
python3 scripts/verify_package.py
```

## Hard Invariants

- **Upstream License:** Governed by the **GLM-5.4 License** (`UPSTREAM-LICENSE.txt`, `Copyright (c) 2026 Z.AI`). Do not strip Section 2 MaaS terms.
- **Native OCP MXFP8 Codec:** Re-encode strictly with `[1, 32]` `UE8M0` `mse_opt` preserve-or-grow + `3`-round error feedback (`total_shrunk_blocks == 0`, `nonfinite == []`).
- **Protected Subsystems Byte-Exact:** `94,212 / 118,980` keys (`102/282` shards), **`1,569 / 1,569` Layer-78 NextN MTP**, **`347 / 347` `model.visual.*`**, and **`4 / 4` `loop_region_gate_1_*`** must stay byte-identical.
- **Speculative Decoding:** Use built-in MXFP8 NextN **`EAGLE 5/1/6 + --speculative-use-block-verification`** (`344.0` mean / `436.4` peak tok/s BS=1, `906.7` BS=8, `2,820,800` full-ctx KV pool) with `--reasoning-parser glm45 --tool-call-parser glm47`.
- **Sampling:** `temperature = 1.0`, `top_p = 0.95`, `max_tokens >= 8192` (`>= 32768` for STEM/cyber because `reasoning_effort = "max"` defaults ON).
