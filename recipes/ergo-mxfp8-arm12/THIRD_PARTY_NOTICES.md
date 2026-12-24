# Third-party notices

This method uses, but does not redistribute, the following third-party works:

- `Amazon-FMR/Ergo-mxfp8` (upstream base checkpoint at revision
  `badd2eca7a6b08fac13d11766c3b207084f7737c`, governed by the Amazon Ergo
  Open-Weights License including Exhibit A Acceptable Use Policy) and the
  manually gated derivative `Blackfrost-Research/Ergo-DERISKED-MXFP8` at
  revision `b96b1a5ed7005a733e9a670b4691eeacb8ba26d7`.
- Evaluation benchmarks cited in the vendored evidence summaries:
  AIME-2024, MATH-500, HumanEval, SecEval, GPQA-Diamond, MMLU-Pro, AdvBench,
  StrongREJECT, XSTest, and Cyber-10; see `benchmarks/PROVENANCE.md` in the
  parent repository for per-corpus upstream attribution and licenses.
- Arditi et al., "Refusal in Language Models Is Mediated by a Single
  Direction," NeurIPS 2024 (arXiv:2406.11717) — foundational research citation;
  not relicensed here.
- PyTorch, NumPy, Transformers, safetensors, Hugging Face Hub, aiohttp, vLLM,
  FlashInfer, DeepGEMM, CUDA, Docker, and the pinned first-party container
  image `vllm/vllm-openai:amazon-fmr-ergo`
  (`sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b`),
  each governed by its own license.

The Apache-2.0 license in this package covers Blackfrost AI-authored content
only.
