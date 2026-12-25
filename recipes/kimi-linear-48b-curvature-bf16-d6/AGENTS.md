# Agent Operating Notes — `kimi-linear-48b-curvature-bf16-d6`

1. **Always bake from pristine MIT Stock (`e1df551a447157d4658b573f9a695d57658590e9`):**
   Never stack alpha edits onto an already edited derivative. Assert exact
   `alpha=0` round-trip bit-identity before writing any edited shard.
2. **Use the Dual-Boundary Rank-2 Basis (`orth([r_think, r_native]) ⊥ Q_prot`):**
   On `Kimi-Linear-48B-A3B-Instruct`, `cos(r_think, r_native) = 0.22–0.44`.
   Single-mode `r_think` edits leave `76–94%` of native-Instruct refusal intact.
3. **Respect Extreme MLA Hessian Anisotropy (`up to 249,558×` at `L26`):**
   Use exact FP64 Tikhonov-damped Curvature-Weighted DWM (`rho=10.0`,
   `norm_restore="none"`) across all three writers (`self_attn.o_proj`,
   `block_sparse_moe.shared_experts.down_proj`, and per-expert diagonal
   `block_sparse_moe.experts.{0..255}.w2` with `min_tokens=16` shrinkage) across
   `L7–L26` (`5,160 / 20,493` tensors), keeping spike caps `7.0%` Global MLA /
   `7.5%` KDA & MLP and `max|Q_prot^T Q| < 1e-10` (`7.39e-17` observed).
4. **Preserve Exact Serving Contract (`deployment-kit/SERVE.md`):**
   Serve upstream native `chat_template.jinja` + `--tool-call-parser kimi_k2`
   and **do NOT pass `--reasoning-parser kimi_k2`** (which swallows normal
   Instruct replies into `reasoning_content` and leaves `content=""`).
5. **Verify Before Declaring Ready:** Run `python3 scripts/verify_package.py`
   on this pack and `python3 deployment-kit/verify_endpoint.py` against the live
   endpoint.
