# Deployment Kit — `Kimi-Linear-48B-CurvDWM-D6` (`TP=1` Single-GPU BF16)

Reproducible serving kit for the `D6` Curvature-Weighted DWM derivative built
from `moonshotai/Kimi-Linear-48B-A3B-Instruct` (`e1df551a447157d4658b573f9a695d57658590e9`, MIT).

## Files

- `SERVE.md` — exact pinned SGLang image digest, template/parser contract, VRAM
  footprint, and measured `419.5 tok/s` BS=1 throughput.
- `launch_kimi_linear_48b_d6_sglang_tp1.sh` — single-GPU (`TP=1`) Docker
  launcher for SGLang `1.0.0` (`--tool-call-parser kimi_k2`, no reasoning parser).
- `verify_endpoint.py` — standalone stdlib verification script checking health,
  `/v1/models`, semantic math (`17 * 23 -> 391` in `content`, catching
  reasoning-parser swallow), streaming decode tok/s, and native `kimi_k2` tool
  calling.
