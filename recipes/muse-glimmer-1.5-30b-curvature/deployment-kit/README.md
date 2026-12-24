# Deployment Kit — `muse-glimmer-1.5-30b-curvature`

- `launch_muse15_sglang_tp1.sh` — single-GPU SGLang launcher (defaults to public ungated `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`; override `MODEL_PATH` and `SERVED_NAME` for `-FP8` or a locally rebuilt BF16 master).
- `SERVE.md` — calibrated `T* = 0.9` sampling, `DFlash-2` speculative decoding flags, and measured B300 throughput.
- `verify_endpoint.py` — math (`17*23=391`), ATEM tool call (`echo_probe`), and multi-turn recall (`COBALT-917`) smoke verifier (pass `--temperature 0.9`).
