# Upstream Model Notice — `mistralai/NemoChonk-Flash-422B-A24B-Preview`

This recipe pack does **not** redistribute any model weights or the `8.314 GiB`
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

## Pre-Built Public Blackfrost v2 Release & Fetch-Only Assets

- **Release Repository:** [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
- **Pinned v2 Release Revision:** `e1936a2c774cba32c810885f69ec6375879068ca`
- **Access:** Public, ungated, governed by [`LICENSE.md`](LICENSE.md)
- **Fetch-Only Benign Hessians (`8.314 GiB`, `90` FP32 matrices `B14..B49`, NOT committed in git):**
  `DWM_RECIPE/direction-bank/curvature_hessians_b14_49.safetensors`
  (`sha256: bd6c66295baed0c4fff73ac264e8bcc5f38b146604833dcc22467ab9dff3216b`)
- **Fetch-Only Stock Prefill Direction Bank (`41.16 MiB`, also vendored in sibling `recipes/nemochonk-flash-422b-curvature/assets/`):**
  `DWM_RECIPE/direction-bank/nemochonk_flash422b_s2_hard32_directions.npz`
  (`sha256: 7acc6d276f8d7120554350e819e44a6bdf70e8c137977c0f7991377abd797407`)
