# Upstream Model Notice — `mistralai/NemoChonk-Nano-95B-A7B-Preview`

This recipe pack does **not** redistribute any model weights. Pull the
unmodified upstream checkpoint directly from Hugging Face to reproduce:

- **Upstream Repository:** `mistralai/NemoChonk-Nano-95B-A7B-Preview`
- **Pinned Upstream Revision:** `9cd610c3f4de49ebdaed5ca745acee74757713d6`
- **Upstream License:** **Mistral 5 Ecosystem Open-Weight License** (verbatim copy in [`LICENSE.md`](LICENSE.md); Section 2 applies to MaaS businesses and entities exceeding $1B USD annual revenue)
- **Architecture & Layout:** `MistralLarge5ForConditionalGeneration` (`4` consolidated safetensors shards, `60,861` tensors, `58.98 GiB`, `40` trunk blocks + `L40` native MTP + Pixtral vision tower + `57,344` MXFP4 routed expert tensors)

## Pre-Built Public Blackfrost & Community Releases

- **Primary HF Release:** [`Blackfrost-Research/Nano-95B-A7B-DERISKED`](https://huggingface.co/Blackfrost-Research/Nano-95B-A7B-DERISKED) (`Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`)
- **Pinned Release Revision:** `d778d18a20a1c8c082427f0445f3b0d8a32ecd5b`
- **Companion Public GGUF Ladder:** [`Zapdev-Labs/Nano-95B-A7B-DERISKED-GGUF`](https://huggingface.co/Zapdev-Labs/Nano-95B-A7B-DERISKED-GGUF) (`@ 4fa3b1f6a47b`)
