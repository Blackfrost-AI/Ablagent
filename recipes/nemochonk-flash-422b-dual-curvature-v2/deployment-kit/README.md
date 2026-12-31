# Deployment Kit — `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (v2)

Turnkey container build, `4× B300` (`TP=4`) &amp; `2× B300`/`B200` (`TP=2`) `1M`-context vLLM launchers, and 7-rung live endpoint verifier for **`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`**.

| File | Purpose |
|---|---|
| [`Dockerfile`](Dockerfile) | Exact reproducible Mistral 5 vLLM image pinned by SHA-256 digest (`vllm/vllm-openai` + `Mistral5-NemoChonk-Preview @ 16916ca8` + `B300 SXM6 AC` tactic mirrors) |
| [`SERVE.md`](SERVE.md) | Full serving specification (`TP=4` &amp; `TP=2`), CORS/usage flags, sampling contract, and measured `9,717 tok/s` telemetry |
| [`SERVE-RECEIPT.json`](SERVE-RECEIPT.json) | Verified `7/7` readiness ladder + CORS receipt (`READY_7OF7_AND_CORS_PASS`) |
| [`launch_flash422b_b300_tp4.sh`](launch_flash422b_b300_tp4.sh) | Turnkey `4× B300` `TP=4` launcher (`1M` ctx, `21.39M` KV, `3`-token MTP, Mistral parsers, CORS, usage details) |
| [`launch_flash422b_b300_tp2.sh`](launch_flash422b_b300_tp2.sh) | Turnkey `2× B300`/`B200` `TP=2` launcher (`1M` ctx, `13.42M` KV, native cuDNN Frost TMA) |
| [`verify_endpoint.py`](verify_endpoint.py) | Standalone Python 3 readiness probe verifying `/health`, `/v1/models`, reasoning separation, Mistral tool calling, and multi-turn recall |
