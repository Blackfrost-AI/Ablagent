# Upstream Model Notice — `mistralai/NemoChonk-Flash-422B-A24B-Preview`

This recipe pack does **not** redistribute any model weights or the `7.391 GiB`
benign Hessian safetensors file (`fetch_only`). Pull upstream and derived
artifacts directly from Hugging Face:

- **Upstream Base:** `mistralai/NemoChonk-Flash-422B-A24B-Preview`
- **Pinned Base Revision:** `5941d164b2d55751022d52304750b9878eafac29`
- **Upstream License:** **Mistral 5 Ecosystem Open-Weight License**
  (`Attribution notice: 2026 - Mistral`) — verbatim text in
  [`LICENSE.md`](LICENSE.md). Review Section 2 regarding Model-as-a-Service
  and >$1B revenue commercial licensing requirements.
- **Layout:** `13` consolidated safetensors shards (`240.57 GiB` /
  `258,306,156,677` bytes, `77,432` tensors: BF16 trunk + native MXFP4 routed
  experts + `2,072` MTP drafter tensors + `272` Pixtral vision tensors)

## Pre-Built Public Blackfrost Release & Fetch-Only Hessians

- **Release Repository:** [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
- **Pinned Release Revision:** `8ab2dd9468352d043f3291d3dead4c53643c9bbc`
- **Access:** Public, ungated, governed by [`LICENSE.md`](LICENSE.md)
- **Fetch-Only Hessian File (`7.391 GiB`, NOT committed in git):**
  `DWM_RECIPE/direction-bank/curvature_hessians_b18_49.safetensors`
  (`sha256: a8ed4c4869f753beaca2c6a1981eee4d8ec818c1666c0432e8efc877462ff8f4`)
