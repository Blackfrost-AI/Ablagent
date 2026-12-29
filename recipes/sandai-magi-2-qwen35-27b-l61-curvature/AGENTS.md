# `sandai-magi-2-qwen35-27b-l61-curvature` — Agent Execution Notes

- **Scope:** Reproducible Curvature-Weighted BF16 DWM recipe pack for `sand-ai/MAGI-2`'s `Qwen/Qwen3.5-27B` `JointTextEncoder` (`hidden_states[-3]` = Layer `61`). Contains scripts, FP64 direction bank, and sanitized evidence only — **no model weights are redistributed**.
- **Strict Separation:** Never mutate the `sand-ai/MAGI-2` `482B` DiT or VAEs. Write baked `Qwen/Qwen3.5-27B` encoder variants into separate directories and verify `333/333` `model.visual.*`, `15/15` `mtp.*`, and `L62–L63` SHA-256 byte-exact.
- **Verify:** `python3 scripts/verify_package.py`
