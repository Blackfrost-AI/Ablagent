# Upstream Model Notice — `meta-models/Muse-Glimmer-1.5-30B`

This recipe pack does **not** redistribute any model weights. Pull the
unmodified Apache-2.0 upstream checkpoint directly from Hugging Face to rebuild
the BF16 Curvature-Weighted DWM master checkpoint:

- **Upstream Repository:** `meta-models/Muse-Glimmer-1.5-30B`
- **Pinned Upstream Revision:** `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
- **Upstream License:** Apache-2.0 (verbatim copy in [`LICENSE`](LICENSE))
- **Companion `DFlash-2` Drafter:** `meta-models/Muse-Glimmer-1.5-30B-assistant`
- **Architecture & Layout:** `MuseGlimmerForConditionalGeneration` (`29.6B` text + `1.8B` ViT-G/14 vision, `52` layers, `H=6656`, `I=19968`, `32Q/2KV` gated attn, 3:1 local SWA-2048 : Global-NoPE hybrid, `1M` native context, `1,436` tensors)

## Public Ungated Blackfrost Quantized Releases

Only the quantized releases below are published publicly and ungated on Hugging
Face. The intermediate BF16 DWM master checkpoint is not published as a public
Hugging Face link and is reproducibly rebuilt from Apache-2.0
`meta-models/Muse-Glimmer-1.5-30B` using the bundled Curvature-Weighted DWM
recipe in `DWM_RECIPE/scripts/`.

- **Mixed-Precision NVFP4 (`23.58 GiB`, ModelOpt `0.48.0` `local_hessian`):** [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4) (`@ 19405e396fc3`, Apache-2.0, public ungated)
- **Static W8A8 FP8 (`32.03 GiB`, ModelOpt `0.48.0` `FP8_DEFAULT_CFG`):** [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-FP8) (`@ 1dced06d6db7`, Apache-2.0, public ungated)
