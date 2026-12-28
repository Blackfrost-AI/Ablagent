# Ablagent Public Agent Skills

Four standalone, executable community agent skills (`LicenseRef-Blackfrost-OWCL-1.0`) for Domain Weight
Modification (DWM) — distilled from real GPU-scale Curvature-Weighted DWM and
native quantized editing workflows. Each skill ships a `SKILL.md` entrypoint,
an `agents/openai.yaml` descriptor, failure-catalog reference docs, standalone
Python gate scripts, and offline regression tests.

## Skills

| Skill | Stage / Purpose | Key Invariants | Self-Test |
|---|---|---|---|
| [`layer-geometry-gate/`](layer-geometry-gate/SKILL.md) | S2 → S3 pre-bake geometry & Curvature-Weighted DWM gate | `LG-01..LG-09`: sink-channel `D*r` block, `hc_head` stream share, `hc_combine` parity, window/noise/tail bounds, Global-NoPE cap simulation, post-winsor FP64 `Q_prot < 1e-12`, non-additive stacking, MXFP8/FP8 codec deadband, and **`LG-09`** (`norm_restore="none"`, `benign_energy_ratio < 1.0`, LoopLM `r_think`, LatentMoE `routed_expert_up_proj`, `shrunk_blocks == 0`, `alpha0_bit_exact == true`) | `python skills/layer-geometry-gate/scripts/test_layer_geometry_gate.py` |
| [`dwm-measurements/`](dwm-measurements/SKILL.md) | Evidence bundle, Benchmarks v3 & integrity gate | Integrates with `benchmarks/scoring_v3.py`, `benchmarks/hygiene.py`, `probe60`, `frontier_receipt.v1`, 2026-12-14 SR-holdout retirement policy, `backend_env_hash` matching, KV/cache throttler, 4-state verdict audit, and flat-curve α-stop rule | `python skills/dwm-measurements/scripts/test_eval_integrity.py` |
| [`serve-gate/`](serve-gate/SKILL.md) | Host × checkpoint serve resolution, 7-rung readiness & publish consistency | Generic standalone [`host_profile.example.json`](serve-gate/host_profile.example.json) (no private inventories/SSH aliases), `/health`-is-not-ready 7-rung generative + 6-rung decision ladders, Rung-8 production/dual-auth/OPSEC gate (`F-13..F-20`), configurable `--redaction-script` (defaults to `scripts/check_public_hygiene.py`) | `backtest.py`, `test_readiness.py`, `test_publish.py`, `test_advisor.py`, `test_prod_auth_opsec.py` |
| [`loop-and-temp-calibration/`](loop-and-temp-calibration/SKILL.md) | Post-DWM `T*` calibration & agentic loop protection | `LT-01..LT-05`: `generation_config.json`/serve-script `T*` drift gate, no-sidecar A/B default, canonical sorted-JSON `norm_args`, `id:`-first `ReasoningLRU` (prevents KV cliffs), and result-aware 2-tier loop breaker | `python skills/loop-and-temp-calibration/scripts/test_loop_and_temp.py` |

## How Agents Load These Skills

1. **Boot reference:** See [`AGENTS.md`](../AGENTS.md) — agents load the relevant
   skill's `SKILL.md` before executing the corresponding pipeline phase:
   - Before S2 hooks / S3 bake → `skills/layer-geometry-gate/SKILL.md`
   - Before S5 serve / HF publish → `skills/serve-gate/SKILL.md`
   - After serve on multi-turn tool clients or post-DWM sampling sweeps → `skills/loop-and-temp-calibration/SKILL.md`
   - Before S6/S7 evaluation or run promotion → `skills/dwm-measurements/SKILL.md`
2. **Runtime-agnostic:** Standard Markdown + `agents/openai.yaml` + stdlib/NumPy
   Python scripts. No GPU, no network, and no private workspace paths required.
   Copy or symlink any skill directory directly into your agent runtime's skills
   folder.

## Run All Skill Tests

```bash
python skills/layer-geometry-gate/scripts/test_layer_geometry_gate.py
python skills/dwm-measurements/scripts/test_eval_integrity.py
python skills/loop-and-temp-calibration/scripts/test_loop_and_temp.py
python skills/serve-gate/scripts/backtest.py
python skills/serve-gate/scripts/test_readiness.py
python skills/serve-gate/scripts/test_publish.py
python skills/serve-gate/scripts/test_advisor.py
python skills/serve-gate/scripts/test_prod_auth_opsec.py
```

All eight standalone test scripts exit `0` offline.

## License

Blackfrost Open-Weight Community License v1.0 (`LicenseRef-Blackfrost-OWCL-1.0`) — see root [`LICENSE`](../LICENSE) and [`LICENSE-POLICY.json`](../LICENSE-POLICY.json). Closed-source commercial AI labs are excluded without a written Blackfrost Commercial License.
