# Upstream Model Notice — `moonshotai/Kimi-K3.1-Pro`

This recipe pack does **not** redistribute any model weights. Pull the
unmodified upstream checkpoint and companion drafter directly from Hugging Face
to reproduce:

- **Upstream Repository:** `moonshotai/Kimi-K3.1-Pro`
- **Pinned Upstream Revision:** `c51ef0766d2cef8b78c972f97710245f9866c939`
- **Companion Drafter:** `Inferact/Kimi-K3.1-Pro-DSpark` (`@ 50f5a10c9385fb9a225c534dda8f7a1f5ae87110`)
- **Architecture & Layout:** `93` layers, `H=7168`, `69` KDA + `24` Gated DSA sparse-MLA, `896` MXFP4 routed experts + `2` shared experts (`497,340` total tensors; `198` edited native BF16 matrices, `497,142` untouched byte-exact)

## Published Blackfrost Release (`visibility_at_import: gated_manual`)

- **Release Repository:** [`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED`](https://huggingface.co/Blackfrost-Research/Kimi-K3.1-Pro-DERISKED)
- **Pinned Release Revision:** `5df44df1e1327880d1f0231ee0003ae2ed008536`
- **Access Status at Import:** Manually gated (`gated_manual`) — users without access can reproduce the identical `198`-tensor edit from upstream stock via Path A using the bundled scripts in `DWM_RECIPE/scripts/`.
