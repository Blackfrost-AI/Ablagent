# Notice

- **Recipe Pack:** `qwen4-35b-a3b-arm1` (`v1.0.0`, Apache-2.0)
- **Author:** Blackfrost AI (`Ablagent` research archive)
- **Upstream Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) @ `c06f0c19d9411aba77f8d5948f69ae825c7161cb` (Apache-2.0, ungated)
- **What Is Included:** Originating S2 capture (`qwen4_s2_capture.py`), S2 analyzer & writer census (`qwen4_s2_analyze.py`), S3 native BF16 baker & full 1,466-tensor verifier (`qwen4_s3_bake_bf16.py`), canonical `hard32` contrast bank (`sha256:902ac247...f7a8`), promoted language-debiased S2 direction bank (`assets/qwen4-35b-a3b-s2-bank-clean.npz`, `7.51 MB`, `sha256:efb9a7b5...556ac`), deployment kit, and full S0/S1/S2/S3 receipts and aggregate evaluation summaries.
- **What Is Not Included:** Model weight shards (`113.65 GB` BF16 — download directly from `Qwen/Qwen4-35B-A3B`), raw harmful prompt completions, private SFT corpora, or internal host credentials/endpoints.
- **Red-Line Disclosure:** `SR_RELEASE_REDLINE` (`R1-REDLINE-HOLDOUT-9-v1`) was not executed on the standalone Arm-1 research checkpoint; downstream operators deploying a public product must run their own release red-line gate before production release.
