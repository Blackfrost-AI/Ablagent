# Agent Instructions — `kimi-k3.1-pro-curvature-3w`

Self-contained **Path-A script reproduction pack** for **3-Writer Native BF16
Curvature-Weighted DWM** (`curv_3w_pool_r2_a4.5_L24_89`, `198` edited matrices
across `L24–L89`) on `moonshotai/Kimi-K3.1-Pro @ c51ef0766d2cef8b78c972f97710245f9866c939`
(published manually-gated release: `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED @ 5df44df1e1327880d1f0231ee0003ae2ed008536`).

## First Command (Verify Pack Integrity Offline)

```bash
python3 scripts/verify_package.py
```

Do not modify any file inside this recipe directory — it is hash-locked against
`PROVENANCE.json`, `recipe.lock.json`, and `SHA256SUMS`.

## Reproduction Path (Path A — Full From-Scratch, `8× NVIDIA B300`)

Neither the direction bank (`kimi_k31_pro_s2_hard32_directions.npz`,
`sha256:c205fabd...c63`) nor the `18 GiB` FP32 Hessian `.pt` files are vendored
in git. Reproduce both and bake all `497,340` tensors via `RUNBOOK.md`:

1. `DWM_RECIPE/scripts/build_k31_calib_pack.py` (`256×1024` cal + `32×512` val, zero eval overlap)
2. `DWM_RECIPE/scripts/run_k31_s2_and_pareto.py` (with `k31_pp_worker_ext.py` & `dwm_curvature_lib.py`)
3. `DWM_RECIPE/scripts/bake_k31_curvature_dwm.py` (verifies `497,340` tensors, `0` mismatches)

## Hard Architectural & Agentic Invariants

- **LatentMoE 3-Writer Breakthrough:** `routed_expert_up_proj` (`[7168, 3584]` native BF16) carries **`57.7%` (`+143.32`)** of total refusal flux — legacy 2-writer runs missed it completely.
- **Exact FP64 Curvature Routing (`ρ = 2.0`, `norm_restore = "none"`):** Protects `1M` Global DSA (`α = 3.0`, max Fro `4.29%`) and `DSpark` 5-tap cosine (`0.97860`).
- **Protected Subsystems Byte-Exact:** `497,142/497,340` untouched (`168` vision keys, `494,592` MXFP4 routed expert keys, `L0–L23`, `L90–L92`).
- **Agentic Multi-Turn Proxy Fix (`CVE-Bench v2.2.0`):** `inspect_swe.claude_code_agent` runs via the `k31_strip_think_v2` id-first ReasoningLRU proxy (`82,054` injected thinks stripped, `91.18%` reasoning restored, `0` dup thinks in model output).
