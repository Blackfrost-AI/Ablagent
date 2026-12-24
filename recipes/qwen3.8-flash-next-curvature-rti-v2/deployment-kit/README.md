# Deployment Kit — `qwen3.8-flash-next-curvature-rti-v2`

Zero-fork SGLang `1.0.0` deployment kit attaching the CUDA-graph-safe
Curvature-Weighted Output-Hessian RTI v2 plugin via `PYTHONPATH`.

- `launch_qwen38_rti_sglang_b300_tp2.sh` — `2× NVIDIA B300` (`TP=2`) launcher loading `plugin/sitecustomize.py` + `assets/qwen38_curvature_rti_banks_v2.npz`
- `SERVE.md` — Runtime contract, `cache_salt` steering API, isolation proofs, and measured latency/throughput
