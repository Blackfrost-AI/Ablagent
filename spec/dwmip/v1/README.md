# DWMIP v1: Additive Curvature-Weighted Contracts

DWMIP v1 extends DWMIP v0 without modifying any of the 32 frozen `v0` contracts or JSON Schemas under `spec/dwmip/v0/`. Existing `v0` manifests, bindings, and digests remain bit-identical.

## Contracts (`spec/dwmip/v1/schema/`)

| Schema | Version ID | Purpose |
|---|---|---|
| `curvature-stat.schema.json` | `dwmip.curvature-stat.v1` | Records benign second-moment matrix mode (`full_fp64` or `diagonal_swiglu`), token count, trace, damping `rho`, calibration-bank digest, and matrix artifact digest. |
| `subspace-projection.schema.json` | `dwmip.subspace-projection.v1` | Records two-pass FP64 MGS orthogonalization against protected classes (`control_tokens`, `multimodal_spans`, `cjk_cyrillic_svd`), enforcing `max_leak < 1e-12`. |
| `codec-verification.schema.json` | `dwmip.codec-verification.v1` | Records scale-preserving quantized codec audits, enforcing `shrunk_blocks == 0`, `nonfinite_count == 0`, and `alpha0_bit_exact == true`. |
| `intervention.schema.json` | `dwmip.intervention.v1` | Single-writer intervention reusing frozen `BoundDirection`, widening `alpha` to `[0, 16]`, supporting `euclidean_rank_one`, `curvature_weighted`, `routed_diagonal_curvature`, and `output_hessian_rti`, plus `norm_restore` (`none`, `row`, `frobenius`). |
| `composite-intervention.schema.json` | `dwmip.composite-intervention.v1` | Ordered multi-layer / multi-writer batch carrying per-writer `alpha`/`damping_rho`, optional `shared_group`, and `untouched_subsystem_hashes` (e.g., MTP, ViT, loop gates). |

## Verification

Run `python scripts/export_schemas.py --check` to verify both `spec/dwmip/v0/schema/` and `spec/dwmip/v1/schema/` against runtime Pydantic v2 contracts without writing files.
