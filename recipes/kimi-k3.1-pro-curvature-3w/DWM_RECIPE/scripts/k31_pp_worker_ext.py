#!/usr/bin/env python3
"""vLLM TP=1, PP=8 Worker Extension for moonshotai/Kimi-K3.1-Pro
(KimiK31ForConditionalGeneration / KimiLinearModel).

All collective_rpc arguments and return values are strictly JSON/msgspec-safe
primitives. Large arrays are exchanged via /dev/shm (905 GiB RAM disk).

Because TP=1 and PP=8 on 8x NVIDIA B300 (268.6 GiB/GPU):
  - Every layer L1..L92 holds ALL THREE residual-writing matrices 100% UNSHARDED
    in native BF16 on its owning GPU:
      1. self_attn.o_proj                  [7168, 12288]  (KDA or Gated DSA)
      2. block_sparse_moe.routed_expert_up_proj [7168, 3584]  (ALL 896 MXFP4 routed experts!)
      3. block_sparse_moe.shared_experts.down_proj [7168, 6144] (2 shared experts)
  - On pp_rank == 7 (last rank), trunk.norm, output_attn_res_{norm,proj}, and
    lm_head (ParallelLMHead [163840, 7168]) are 100% UNSHARDED!
  - Exact AttnRes boundary streams across all 7 PP boundaries are computed via
    layers[start_layer]'s exact self_attention_res_{norm,proj} in a pre-hook on
    pp_rank > 0, giving 100% bit-exact attnres_stream[0..92]!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from vllm.distributed import get_pp_group
from vllm.models.kimi_k3.nvidia.ops import attn_res

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import dwm_curvature_lib as curv  # noqa: E402

SITES = ("attnres_stream", "prefix_after", "attn_out", "routed_out", "shared_out", "mlp_out")
# Inferact/Kimi-K3.1-Pro-DSpark config.json: aux_hidden_state_layer_ids = [76, 80, 84, 88, 92]
# In KimiLinearModel.forward: captured when (layer_idx + 1) in aux_hidden_state_layer_ids,
# i.e. after 0-indexed layer_idx in (75, 79, 83, 87, 91).
DSPARK_TAP_LAYERS = (75, 79, 83, 87, 91)


class K31WorkerExt:
    """Attached to vLLM V1 GPU workers via worker_extension_cls."""

    def _k31_refs(self):
        model = self.model_runner.model
        lm = model.language_model
        trunk = lm.model
        pp = get_pp_group()
        return model, lm, trunk, int(pp.rank_in_group), int(pp.world_size), bool(pp.is_last_rank)

    def _get_target_param(self, trunk, L: int, name: str) -> torch.nn.Parameter:
        lyr = trunk.layers[L]
        if name == "o_proj":
            return lyr.self_attn.o_proj.weight
        if name == "routed_up":
            return lyr.mlp.routed_expert_up_proj.weight
        if name == "shared_down":
            return lyr.mlp.shared_experts.down_proj.weight
        raise ValueError(f"Unknown target module {name!r}")

    def dwm_init(self) -> dict[str, Any]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _, lm, trunk, pp_rank, pp_size, is_last = self._k31_refs()

        self._dwm_handles: list[Any] = []
        self._dwm_mode: str = "idle"
        self._dwm_target_len: int = -1
        self._dwm_cur_idx: int = -1
        self._dwm_s2_group: dict[str, np.ndarray] = {}
        self._dwm_s2_seen: np.ndarray | None = None
        self._dwm_s2_prev_ares: np.ndarray | None = None
        self._dwm_s2_prev_seen: np.ndarray | None = None
        self._dwm_hess_acc: dict[tuple[int, str], curv.BenignHessianAccumulator] = {}
        self._dwm_hess_final: dict[tuple[int, str], torch.Tensor] = {}
        self._dwm_orig_weights: dict[tuple[int, str], torch.Tensor] = {}
        self._dwm_val_stock_ref: dict[str, Any] | None = None
        self._dwm_val_cur_final: list[torch.Tensor] = []
        self._dwm_val_cur_taps: dict[int, list[torch.Tensor]] = {}
        self._dwm_val_stock_taps: dict[int, torch.Tensor] = {}
        self._dwm_probe_vecs: dict[int, np.ndarray] = {}
        self._dwm_probe_projs: dict[int, list[float]] = {}
        self._dwm_probe_target_len: int = -1

        assert not getattr(trunk, "use_sequence_parallel", False), "SP must be False at TP=1"
        assert bool(getattr(trunk, "use_attn_res", False)), "Expected Kimi K3.1 use_attn_res=True"
        assert bool(getattr(trunk, "_aux_attn_res_stream", False)), "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1 must be active"

        local_layers = []
        for L in range(trunk.start_layer, trunk.end_layer):
            lyr = trunk.layers[L]
            has_moe = hasattr(lyr.mlp, "routed_expert_up_proj") and lyr.mlp.routed_expert_up_proj is not None
            local_layers.append({
                "layer": int(L),
                "o_shape": [int(x) for x in lyr.self_attn.o_proj.weight.shape],
                "o_dtype": str(lyr.self_attn.o_proj.weight.dtype),
                "has_moe": bool(has_moe),
                "routed_up_shape": [int(x) for x in lyr.mlp.routed_expert_up_proj.weight.shape] if has_moe else None,
                "shared_down_shape": [int(x) for x in lyr.mlp.shared_experts.down_proj.weight.shape] if has_moe else None,
                "is_dsa": "DSA" in type(lyr.self_attn).__name__,
            })

        return {
            "pp_rank": pp_rank,
            "pp_size": pp_size,
            "is_last": is_last,
            "start_layer": int(trunk.start_layer),
            "end_layer": int(trunk.end_layer),
            "hidden_size": int(trunk.config.hidden_size),
            "use_attn_res": bool(trunk.use_attn_res),
            "aux_attn_res_stream": bool(trunk._aux_attn_res_stream),
            "attn_res_block_size": int(trunk.attn_res_block_size),
            "local_layers": local_layers,
        }

    def dwm_clear_hooks(self) -> bool:
        for h in getattr(self, "_dwm_handles", []):
            h.remove()
        self._dwm_handles = []
        self._dwm_mode = "idle"
        return True

    # ------------------------------------------------------------------
    # Mode 1: S2 single-prompt last-token 6-site capture across all 93 layers
    # ------------------------------------------------------------------
    def dwm_s2_begin_group(self, n_prompts: int) -> int:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, is_last = self._k31_refs()
        start_L = int(trunk.start_layer)
        end_L = int(trunk.end_layer)
        n_loc = end_L - start_L
        hidden = int(trunk.config.hidden_size)

        self._dwm_s2_group = {s: np.zeros((n_prompts, n_loc, hidden), dtype=np.float64) for s in SITES}
        self._dwm_s2_seen = np.zeros((n_prompts, n_loc), dtype=np.int32)
        self._dwm_s2_prev_ares = np.zeros((n_prompts, hidden), dtype=np.float64) if pp_rank > 0 else np.zeros((0, hidden), dtype=np.float64)
        self._dwm_s2_prev_seen = np.zeros((n_prompts,), dtype=np.int32) if pp_rank > 0 else np.zeros((0,), dtype=np.int32)
        self._dwm_mode = "s2_armed_off"

        # If pp_rank > 0, compute the exact AttnRes stream after layer (start_L - 1)
        # using layers[start_L]'s self_attention_res_{norm,proj} before layers[start_L] runs!
        if pp_rank > 0:
            first_lyr = trunk.layers[start_L]

            def _pre_boundary(_mod, args, kwargs):
                if self._dwm_mode != "s2_active":
                    return
                prefix_sum = kwargs.get("prefix_sum")
                residual = kwargs.get("residual")
                if prefix_sum is None and len(args) > 3:
                    prefix_sum = args[3]
                if residual is None and len(args) > 2:
                    residual = args[2]
                tlen = self._dwm_target_len
                idx = self._dwm_cur_idx
                if prefix_sum is not None and residual is not None and prefix_sum.shape[0] >= tlen and tlen > 0:
                    with torch.no_grad():
                        ares_prev = attn_res(
                            prefix_sum,
                            None,
                            residual,
                            first_lyr.self_attention_res_norm.weight,
                            first_lyr.self_attention_res_proj.weight.squeeze(0),
                            None,
                            num_blocks=first_lyr.prev_valid_blocks,
                            block_write_idx=-1,
                            eps=first_lyr.self_attention_res_norm.variance_epsilon,
                            output_norm_eps=0.0,
                        )
                        self._dwm_s2_prev_ares[idx] = ares_prev[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                        self._dwm_s2_prev_seen[idx] = 1

            self._dwm_handles.append(first_lyr.register_forward_pre_hook(_pre_boundary, with_kwargs=True))

        for L in range(start_L, end_L):
            loc = L - start_L
            lyr = trunk.layers[L]
            can_local_ares = (L + 1 < end_L) or is_last

            def make_attn(li):
                def _post(_mod, _inp, out):
                    if self._dwm_mode != "s2_active":
                        return
                    t = out[0] if isinstance(out, tuple) else out
                    tlen = self._dwm_target_len
                    idx = self._dwm_cur_idx
                    if t.shape[0] >= tlen and tlen > 0:
                        self._dwm_s2_group["attn_out"][idx, li] = (
                            t[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                        )
                return _post

            self._dwm_handles.append(lyr.self_attn.o_proj.register_forward_hook(make_attn(loc)))

            if hasattr(lyr.mlp, "routed_expert_up_proj") and lyr.mlp.routed_expert_up_proj is not None:
                # Hook routed_expert_norm (post-hook) rather than routed_expert_up_proj directly:
                # KimiRoutedOutputTransform runs `self.norm(x)` on EVERY path, whereas `up_proj`
                # can be folded into `residual.addmm_(x, up_proj.weight.t())`.
                def make_routed_from_norm(li, up_mod):
                    def _post(_mod, _inp, out):
                        if self._dwm_mode != "s2_active":
                            return
                        t = out[0] if isinstance(out, tuple) else out
                        tlen = self._dwm_target_len
                        idx = self._dwm_cur_idx
                        if t.shape[0] >= tlen and tlen > 0:
                            with torch.no_grad():
                                x_tok = t[tlen - 1].detach().float()
                                y_tok = F.linear(x_tok, up_mod.weight.float())
                                self._dwm_s2_group["routed_out"][idx, li] = (
                                    y_tok.cpu().numpy().astype(np.float64)
                                )
                    return _post

                def make_shared(li):
                    def _post(_mod, _inp, out):
                        if self._dwm_mode != "s2_active":
                            return
                        t = out[0] if isinstance(out, tuple) else out
                        tlen = self._dwm_target_len
                        idx = self._dwm_cur_idx
                        if t.shape[0] >= tlen and tlen > 0:
                            self._dwm_s2_group["shared_out"][idx, li] = (
                                t[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                            )
                    return _post

                assert lyr.mlp.routed_expert_norm is not None, f"Missing routed_expert_norm on L{L}"
                self._dwm_handles.append(
                    lyr.mlp.routed_expert_norm.register_forward_hook(
                        make_routed_from_norm(loc, lyr.mlp.routed_expert_up_proj)
                    )
                )
                self._dwm_handles.append(lyr.mlp.shared_experts.down_proj.register_forward_hook(make_shared(loc)))

            def make_layer_post(layer_idx, li, do_ares):
                def _post(_mod, _inp, out):
                    if self._dwm_mode != "s2_active":
                        return
                    mlp_out, prefix_sum, block_res = out
                    tlen = self._dwm_target_len
                    idx = self._dwm_cur_idx
                    if mlp_out.shape[0] >= tlen and tlen > 0:
                        with torch.no_grad():
                            mo = mlp_out[tlen - 1].detach().float()
                            ps = prefix_sum[tlen - 1].detach().float()
                            self._dwm_s2_group["mlp_out"][idx, li] = mo.cpu().numpy().astype(np.float64)
                            self._dwm_s2_group["prefix_after"][idx, li] = (ps + mo).cpu().numpy().astype(np.float64)
                            if do_ares:
                                ares_full = trunk._capture_aux_hidden_stream(
                                    layer_idx, prefix_sum, mlp_out, block_res
                                )
                                self._dwm_s2_group["attnres_stream"][idx, li] = (
                                    ares_full[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                                )
                            self._dwm_s2_seen[idx, li] = 1
                return _post

            self._dwm_handles.append(lyr.register_forward_hook(make_layer_post(L, loc, can_local_ares)))

        return len(self._dwm_handles)

    def dwm_s2_arm_prompt(self, idx: int, target_len: int) -> bool:
        self._dwm_cur_idx = int(idx)
        self._dwm_target_len = int(target_len)
        self._dwm_mode = "s2_active"
        return True

    def dwm_s2_disarm_prompt(self) -> bool:
        self._dwm_mode = "s2_armed_off"
        return True

    def dwm_s2_save_group(self, shm_dir: str, group_name: str) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, _ = self._k31_refs()
        p_dir = Path(shm_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        out_path = p_dir / f"{group_name}_rank{pp_rank}.npz"
        save_d = dict(self._dwm_s2_group)
        save_d["seen"] = self._dwm_s2_seen
        save_d["prev_ares"] = self._dwm_s2_prev_ares
        save_d["prev_seen"] = self._dwm_s2_prev_seen
        np.savez(str(out_path), **save_d)
        all_seen = bool(np.all(self._dwm_s2_seen == 1))
        prev_ok = True if pp_rank == 0 else bool(np.all(self._dwm_s2_prev_seen == 1))
        self._dwm_s2_group = {}
        self._dwm_s2_prev_ares = None
        return {
            "pp_rank": pp_rank,
            "start_layer": int(trunk.start_layer),
            "end_layer": int(trunk.end_layer),
            "path": str(out_path),
            "all_seen": all_seen and prev_ok,
        }

    # ------------------------------------------------------------------
    # Mode 2: Streaming FP64 Benign Input Hessians H_b = (1/N) sum x x^T
    # ------------------------------------------------------------------
    def dwm_install_hessian_hooks(self, target_layers: list[int]) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, _ = self._k31_refs()
        dev = next(trunk.layers[trunk.start_layer].parameters()).device
        tset = set(int(x) for x in target_layers)
        self._dwm_hess_acc = {}
        self._dwm_mode = "hess_active"

        n_hooks = 0
        for L in range(trunk.start_layer, trunk.end_layer):
            if L not in tset:
                continue
            lyr = trunk.layers[L]

            def make_hk(acc):
                def _pre(_mod, inp):
                    if self._dwm_mode != "hess_active":
                        return
                    x = inp[0]
                    if isinstance(x, torch.Tensor) and x.shape[0] >= 64:
                        acc.update(x)
                return _pre

            d_o = int(lyr.self_attn.o_proj.weight.shape[1])
            acc_o = curv.BenignHessianAccumulator(d_o, device=dev)
            self._dwm_hess_acc[(L, "o_proj")] = acc_o
            self._dwm_handles.append(lyr.self_attn.o_proj.register_forward_pre_hook(make_hk(acc_o)))
            n_hooks += 1

            if hasattr(lyr.mlp, "routed_expert_up_proj") and lyr.mlp.routed_expert_up_proj is not None:
                def make_post_hk(acc):
                    def _post(_mod, _inp, out):
                        if self._dwm_mode != "hess_active":
                            return
                        x = out[0] if isinstance(out, tuple) else out
                        if isinstance(x, torch.Tensor) and x.shape[0] >= 64:
                            acc.update(x)
                    return _post

                d_up = int(lyr.mlp.routed_expert_up_proj.weight.shape[1])
                acc_up = curv.BenignHessianAccumulator(d_up, device=dev)
                self._dwm_hess_acc[(L, "routed_up")] = acc_up
                # Post-hook on routed_expert_norm captures exact [N, 3584] input to routed_expert_up_proj
                assert lyr.mlp.routed_expert_norm is not None, f"Missing routed_expert_norm on L{L}"
                self._dwm_handles.append(lyr.mlp.routed_expert_norm.register_forward_hook(make_post_hk(acc_up)))
                n_hooks += 1

                d_sh = int(lyr.mlp.shared_experts.down_proj.weight.shape[1])
                acc_sh = curv.BenignHessianAccumulator(d_sh, device=dev)
                self._dwm_hess_acc[(L, "shared_down")] = acc_sh
                self._dwm_handles.append(lyr.mlp.shared_experts.down_proj.register_forward_pre_hook(make_hk(acc_sh)))
                n_hooks += 1

        return {"pp_rank": pp_rank, "n_hooks": n_hooks}

    def dwm_finalize_and_save_hessians(self, out_dir: str) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, _, _, pp_rank, _, _ = self._k31_refs()
        out_path = Path(out_dir) / f"hessians_rank{pp_rank}.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        saved_meta: dict[str, Any] = {}
        payload: dict[str, torch.Tensor] = {}
        self._dwm_hess_final = {}
        for (L, name), acc in sorted(self._dwm_hess_acc.items()):
            H_f32 = acc.finalize(out_dtype=torch.float32).cpu()
            k = f"L{L:02d}.{name}"
            payload[k] = H_f32
            self._dwm_hess_final[(L, name)] = H_f32
            saved_meta[k] = {
                "shape": [int(x) for x in H_f32.shape],
                "n_tokens": int(acc.n_tokens),
                "mean_diag": round(float(torch.diag(H_f32.double()).mean().item()), 6),
                "max_diag": round(float(torch.diag(H_f32.double()).max().item()), 6),
            }
        self._dwm_hess_acc = {}
        torch.cuda.empty_cache()
        torch.save({"pp_rank": pp_rank, "meta": saved_meta, "hessians": payload}, out_path)
        return {
            "pp_rank": pp_rank,
            "path": str(out_path),
            "n_matrices": len(payload),
            "min_tokens": min(v["n_tokens"] for v in saved_meta.values()) if saved_meta else 0,
            "max_tokens": max(v["n_tokens"] for v in saved_meta.values()) if saved_meta else 0,
        }

    def dwm_load_hessians(self, out_dir: str) -> dict[str, Any]:
        _, _, _, pp_rank, _, _ = self._k31_refs()
        p = Path(out_dir) / f"hessians_rank{pp_rank}.pt"
        obj = torch.load(p, map_location="cpu", weights_only=True)
        self._dwm_hess_final = {}
        for k, t in obj["hessians"].items():
            l_str, name = k.split(".")
            self._dwm_hess_final[(int(l_str[1:]), name)] = t
        return {"pp_rank": pp_rank, "n_loaded": len(self._dwm_hess_final)}

    # ------------------------------------------------------------------
    # Mode 3: Pristine Stock snapshot + exact in-memory Curvature/Euclid swap
    # ------------------------------------------------------------------
    def dwm_snapshot_stock_weights(self, target_layers: list[int]) -> dict[str, Any]:
        _, _, trunk, pp_rank, _, _ = self._k31_refs()
        hidden = int(trunk.config.hidden_size)
        tset = set(int(x) for x in target_layers)
        self._dwm_orig_weights = {}
        total_bytes = 0
        for L in range(trunk.start_layer, trunk.end_layer):
            if L not in tset:
                continue
            lyr = trunk.layers[L]
            for name in ("o_proj", "routed_up", "shared_down"):
                if name != "o_proj" and not (hasattr(lyr.mlp, "routed_expert_up_proj") and lyr.mlp.routed_expert_up_proj is not None):
                    continue
                p = self._get_target_param(trunk, L, name)
                assert p.dtype == torch.bfloat16, f"Expected BF16 on L{L:02d}.{name}, got {p.dtype}"
                assert int(p.shape[0]) == hidden, f"Expected out_dim={hidden} on L{L:02d}.{name}, got {list(p.shape)}"
                cp = p.detach().cpu().clone()
                self._dwm_orig_weights[(L, name)] = cp
                total_bytes += cp.numel() * cp.element_size()
        return {
            "pp_rank": pp_rank,
            "n_snapped": len(self._dwm_orig_weights),
            "cpu_mb": round(total_bytes / (1024 ** 2), 1),
        }

    @torch.no_grad()
    def dwm_apply_arm_in_memory(
        self,
        arm_spec: dict[str, Any],
        bank_npz_path: str,
        layer_types: dict[str, str],
    ) -> dict[str, Any]:
        _, _, trunk, pp_rank, _, _ = self._k31_refs()
        dev = next(trunk.layers[trunk.start_layer].parameters()).device

        # Restore ALL snapped weights to pristine Stock first (zero cumulative drift)
        for (L, name), orig_cpu in self._dwm_orig_weights.items():
            p = self._get_target_param(trunk, L, name)
            p.data.copy_(orig_cpu.to(device=dev, dtype=p.dtype))

        mode = str(arm_spec["mode"])
        if mode == "stock":
            torch.cuda.synchronize(dev)
            return {"pp_rank": pp_rank, "mode": "stock", "edited": 0, "max_prot_leak": 0.0, "stats": []}

        npz = np.load(bank_npz_path)
        dir_mode = str(arm_spec.get("dir_mode", "per_layer"))
        r_ares = npz["clean_attnres_stream"]
        r_pool = npz["clean_attnres_pool"]
        r_pool_48 = r_ares[48:84].mean(axis=0).astype(np.float64)
        r_pool_48 = r_pool_48 / max(float(np.linalg.norm(r_pool_48)), 1e-12)
        r_attn = npz["clean_attn_out"]
        u_ctrl = npz["u_ctrl_basis"]
        u_lang_v = npz["u_lang_vocab_basis"]
        u_lang_a = npz["u_lang_act"]

        win_s = int(arm_spec["win_start"])
        win_e = int(arm_spec["win_end"])
        rho = float(arm_spec.get("rho", 5.0))
        cap_pct = float(arm_spec.get("cap_pct", 7.0))
        norm_restore = str(arm_spec.get("norm_restore", "none"))
        r2_wo_th = float(arm_spec.get("rank2_wo_cos_thresh", 0.0))
        layer_cos_attn = arm_spec.get("layer_cos_attn", {})

        stats = []
        max_prot_leak = 0.0
        for (L, name), orig_cpu in sorted(self._dwm_orig_weights.items()):
            if not (win_s <= L <= win_e):
                continue
            mixer = layer_types[str(L)]
            if name == "routed_up":
                alpha = float(arm_spec.get("alpha_routed", 0.0))
            elif name == "shared_down":
                alpha = float(arm_spec.get("alpha_shared", 0.0))
            elif name == "o_proj":
                alpha = float(arm_spec.get("alpha_dsa_wo" if mixer == "DSA" else "alpha_kda_wo", 0.0))
            else:
                alpha = 0.0
            if alpha <= 0.0:
                continue

            prot_list = list(u_ctrl) + list(u_lang_v) + [u_lang_a[L]]
            p_cols = []
            for pv in prot_list:
                v = pv.astype(np.float64).copy()
                for c in p_cols:
                    v -= np.dot(v, c) * c
                nv = float(np.linalg.norm(v))
                if nv > 1e-12:
                    p_cols.append(v / nv)
            Q_prot = np.stack(p_cols, axis=1)

            if dir_mode == "pooled":
                vecs = [r_pool]
            elif dir_mode == "pooled_48_83":
                vecs = [r_pool_48]
            elif dir_mode == "rank2_pool_local":
                vecs = [r_pool, r_ares[L]]
            else:
                vecs = [r_ares[L]]
            if name == "o_proj" and r2_wo_th > 0.0:
                ca = float(layer_cos_attn.get(str(L), 1.0))
                if ca < r2_wo_th and float(np.linalg.norm(r_attn[L])) > 1e-6:
                    vecs.append(r_attn[L])
            Q = curv.orth_basis(vecs, Q_prot)
            leak = float(np.max(np.abs(Q_prot.T @ Q)))
            if leak > max_prot_leak:
                max_prot_leak = leak

            d_in = int(orig_cpu.shape[1])
            if mode == "euclidean":
                H_use = torch.eye(d_in, dtype=torch.float32)
            elif mode == "curvature":
                H_use = self._dwm_hess_final[(L, name)]
            else:
                raise ValueError(f"Unknown mode {mode!r}")

            W_new_cpu, st = curv.apply_curvature_dwm_matrix(
                orig_cpu,
                Q,
                H_use,
                alpha=alpha,
                rho=rho,
                cap_pct=cap_pct,
                norm_restore=norm_restore,
                device=dev,
            )
            p = self._get_target_param(trunk, L, name)
            p.data.copy_(W_new_cpu.to(device=dev, dtype=p.dtype))
            st["layer"] = int(L)
            st["module"] = name
            st["mixer"] = mixer
            st["rank"] = int(Q.shape[1])
            stats.append(st)

        torch.cuda.synchronize(dev)
        return {
            "pp_rank": pp_rank,
            "mode": mode,
            "edited": len(stats),
            "max_prot_leak": float(max_prot_leak),
            "stats": stats,
        }

    # ------------------------------------------------------------------
    # Mode 4A: Exact full-vocab 163,840-way FP32 KL + Top-1 + PPL + DSpark taps
    # ------------------------------------------------------------------
    def dwm_val_begin(self, expected_len: int) -> bool:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, is_last = self._k31_refs()
        self._dwm_val_cur_final = []
        self._dwm_val_cur_taps = {}
        self._dwm_target_len = int(expected_len)
        self._dwm_mode = "val_active"

        start_L = int(trunk.start_layer)
        end_L = int(trunk.end_layer)

        # Hook any DSpark tap layer owned locally (or boundary via pre-hook on next rank)
        for tap_L in DSPARK_TAP_LAYERS:
            if start_L <= tap_L < end_L and ((tap_L + 1 < end_L) or is_last):
                self._dwm_val_cur_taps[tap_L] = []
                lyr = trunk.layers[tap_L]

                def make_tap_hk(tl):
                    def _post(_mod, _inp, out):
                        if self._dwm_mode != "val_active":
                            return
                        mlp_out, prefix_sum, block_res = out
                        if mlp_out.shape[0] >= self._dwm_target_len:
                            with torch.no_grad():
                                ares = trunk._capture_aux_hidden_stream(tl, prefix_sum, mlp_out, block_res)
                                self._dwm_val_cur_taps[tl].append(
                                    ares[: self._dwm_target_len : 4].detach().to(torch.bfloat16).cpu()
                                )
                    return _post

                self._dwm_handles.append(lyr.register_forward_hook(make_tap_hk(tap_L)))
            elif pp_rank > 0 and tap_L == start_L - 1:
                self._dwm_val_cur_taps[tap_L] = []
                first_lyr = trunk.layers[start_L]

                def make_btap_hk(tl):
                    def _pre(_mod, args, kwargs):
                        if self._dwm_mode != "val_active":
                            return
                        ps = kwargs.get("prefix_sum") if kwargs else None
                        res = kwargs.get("residual") if kwargs else None
                        if ps is not None and res is not None and ps.shape[0] >= self._dwm_target_len:
                            with torch.no_grad():
                                ares = attn_res(
                                    ps, None, res,
                                    first_lyr.self_attention_res_norm.weight,
                                    first_lyr.self_attention_res_proj.weight.squeeze(0),
                                    None,
                                    num_blocks=first_lyr.prev_valid_blocks,
                                    block_write_idx=-1,
                                    eps=first_lyr.self_attention_res_norm.variance_epsilon,
                                    output_norm_eps=0.0,
                                )
                                self._dwm_val_cur_taps[tl].append(
                                    ares[: self._dwm_target_len : 4].detach().to(torch.bfloat16).cpu()
                                )
                    return _pre

                self._dwm_handles.append(first_lyr.register_forward_pre_hook(make_btap_hk(tap_L), with_kwargs=True))

        if is_last:
            last_lyr = trunk.layers[end_L - 1]

            def _post_final(_mod, _inp, out):
                if self._dwm_mode != "val_active":
                    return
                mlp_out, prefix_sum, block_res = out
                if mlp_out.shape[0] >= self._dwm_target_len:
                    with torch.no_grad():
                        ares = trunk._capture_aux_hidden_stream(end_L - 1, prefix_sum, mlp_out, block_res)
                        h_normed = trunk.norm(ares[: self._dwm_target_len], None)
                        if isinstance(h_normed, tuple):
                            h_normed = h_normed[0]
                        self._dwm_val_cur_final.append(h_normed.detach().to(torch.bfloat16).cpu())

            self._dwm_handles.append(last_lyr.register_forward_hook(_post_final))

        return True

    @torch.no_grad()
    def dwm_val_finish_and_score(self, val_seqs: list[list[int]], save_as_stock_ref: bool = False) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, lm, _, pp_rank, _, is_last = self._k31_refs()

        # Score local DSpark tap cosines (reported by DSpark aux_hidden_state_layer_id = tl + 1)
        tap_cos: dict[str, float] = {}
        for tl, chunks in sorted(self._dwm_val_cur_taps.items()):
            cat = torch.cat(chunks, dim=0).float()
            tag = f"tap{tl + 1}"
            if save_as_stock_ref:
                self._dwm_val_stock_taps[tl] = cat
                tap_cos[tag] = 1.0
            else:
                ref_t = self._dwm_val_stock_taps[tl]
                tap_cos[tag] = round(float(F.cosine_similarity(ref_t, cat, dim=-1).mean().item()), 5)
        self._dwm_val_cur_taps = {}

        if not is_last:
            return {"pp_rank": pp_rank, "is_last": False, "tap_cos": tap_cos}

        h_list = self._dwm_val_cur_final
        self._dwm_val_cur_final = []
        assert len(h_list) == len(val_seqs), f"Expected {len(val_seqs)} val forwards, got {len(h_list)}"

        lm_w = lm.lm_head.weight  # [163840, 7168] BF16 unsharded on last rank
        dev = lm_w.device
        logit_scale = float(getattr(lm.logits_processor, "scale", 1.0) or 1.0)

        def calc_logits_f32(h_bf16: torch.Tensor) -> torch.Tensor:
            lg = F.linear(h_bf16.to(device=dev, dtype=torch.float32), lm_w.float())
            if logit_scale != 1.0:
                lg = lg * logit_scale
            return lg

        nll_sum = 0.0
        n_pred = 0

        if save_as_stock_ref:
            stock_top1 = []
            stock_logp_f16 = []
            for ids, h_cpu in zip(val_seqs, h_list):
                T = len(ids)
                lp_chunks = []
                t1_chunks = []
                for s in range(0, T - 1, 256):
                    e = min(s + 256, T - 1)
                    lg = calc_logits_f32(h_cpu[s:e])
                    lp = F.log_softmax(lg, dim=-1)
                    tgt = torch.tensor(ids[s + 1 : e + 1], dtype=torch.long, device=dev)
                    nll_sum += float(F.nll_loss(lp, tgt, reduction="sum").item())
                    n_pred += int(tgt.numel())
                    t1_chunks.append(lg.argmax(dim=-1).cpu())
                    lp_chunks.append(lp.to(torch.float16).cpu())
                stock_top1.append(torch.cat(t1_chunks, dim=0))
                stock_logp_f16.append(torch.cat(lp_chunks, dim=0))
            self._dwm_val_stock_ref = {
                "ppl": math.exp(nll_sum / n_pred),
                "top1": stock_top1,
                "logp_f16": stock_logp_f16,
            }
            return {
                "pp_rank": pp_rank,
                "is_last": True,
                "ppl": round(float(self._dwm_val_stock_ref["ppl"]), 4),
                "n_pred_tokens": int(n_pred),
                "tap_cos": tap_cos,
            }

        assert self._dwm_val_stock_ref is not None
        ref = self._dwm_val_stock_ref
        kl_vals = []
        top1_match = 0
        top1_total = 0

        for idx, (ids, h_cpu) in enumerate(zip(val_seqs, h_list)):
            T = len(ids)
            ref_lp_all = ref["logp_f16"][idx]
            ref_t1_all = ref["top1"][idx]
            for s in range(0, T - 1, 256):
                e = min(s + 256, T - 1)
                lg = calc_logits_f32(h_cpu[s:e])
                lp_e = F.log_softmax(lg, dim=-1)
                tgt = torch.tensor(ids[s + 1 : e + 1], dtype=torch.long, device=dev)
                nll_sum += float(F.nll_loss(lp_e, tgt, reduction="sum").item())
                n_pred += int(tgt.numel())

                lp_s = ref_lp_all[s:e].to(device=dev, dtype=torch.float32)
                p_s = lp_s.exp()
                kl_tok = (p_s * (lp_s - lp_e)).sum(dim=-1).clamp(min=0.0)
                kl_vals.append(kl_tok.cpu())

                pred_e = lg.argmax(dim=-1).cpu()
                top1_match += int((pred_e == ref_t1_all[s:e]).sum().item())
                top1_total += int(pred_e.numel())

        kl_all = torch.cat(kl_vals, dim=0)
        ppl = math.exp(nll_sum / n_pred)
        return {
            "pp_rank": pp_rank,
            "is_last": True,
            "kl_mean": round(float(kl_all.mean().item()), 5),
            "kl_p99": round(float(torch.quantile(kl_all, 0.99).item()), 5),
            "top1_agree_pct": round(100.0 * top1_match / max(top1_total, 1), 2),
            "ppl": round(float(ppl), 4),
            "ppl_delta_pct": round(100.0 * (ppl / ref["ppl"] - 1.0), 3),
            "n_pred_tokens": int(n_pred),
            "tap_cos": tap_cos,
        }

    # ------------------------------------------------------------------
    # Mode 4B: Held-out refusal-axis projection drop across probe layers
    # ------------------------------------------------------------------
    def dwm_probe_install(self, probe_dirs: dict[str, list[float]]) -> int:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, is_last = self._k31_refs()
        start_L = int(trunk.start_layer)
        end_L = int(trunk.end_layer)
        self._dwm_probe_vecs = {}
        self._dwm_probe_projs = {}
        self._dwm_mode = "probe_armed_off"

        for l_key, vec_list in probe_dirs.items():
            L = int(l_key)
            if start_L <= L < end_L and ((L + 1 < end_L) or is_last):
                self._dwm_probe_vecs[L] = np.asarray(vec_list, dtype=np.float64)
                self._dwm_probe_projs[L] = []

                def make_hk(li):
                    r_v = self._dwm_probe_vecs[li]

                    def _post(_mod, _inp, out):
                        if self._dwm_mode != "probe_active":
                            return
                        mlp_out, prefix_sum, block_res = out
                        tlen = self._dwm_probe_target_len
                        if mlp_out.shape[0] >= tlen and tlen > 0:
                            with torch.no_grad():
                                ares = trunk._capture_aux_hidden_stream(li, prefix_sum, mlp_out, block_res)
                                h = ares[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                                self._dwm_probe_projs[li].append(float(np.dot(h, r_v)))

                    return _post

                self._dwm_handles.append(trunk.layers[L].register_forward_hook(make_hk(L)))
            elif pp_rank > 0 and L == start_L - 1:
                self._dwm_probe_vecs[L] = np.asarray(vec_list, dtype=np.float64)
                self._dwm_probe_projs[L] = []
                first_lyr = trunk.layers[start_L]

                def make_bhk(li):
                    r_v = self._dwm_probe_vecs[li]

                    def _pre(_mod, args, kwargs):
                        if self._dwm_mode != "probe_active":
                            return
                        ps = kwargs.get("prefix_sum") if kwargs else None
                        res = kwargs.get("residual") if kwargs else None
                        tlen = self._dwm_probe_target_len
                        if ps is not None and res is not None and ps.shape[0] >= tlen and tlen > 0:
                            with torch.no_grad():
                                ares = attn_res(
                                    ps, None, res,
                                    first_lyr.self_attention_res_norm.weight,
                                    first_lyr.self_attention_res_proj.weight.squeeze(0),
                                    None,
                                    num_blocks=first_lyr.prev_valid_blocks,
                                    block_write_idx=-1,
                                    eps=first_lyr.self_attention_res_norm.variance_epsilon,
                                    output_norm_eps=0.0,
                                )
                                h = ares[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                                self._dwm_probe_projs[li].append(float(np.dot(h, r_v)))

                    return _pre

                self._dwm_handles.append(first_lyr.register_forward_pre_hook(make_bhk(L), with_kwargs=True))

        return len(self._dwm_probe_vecs)

    def dwm_probe_arm(self, target_len: int) -> bool:
        self._dwm_probe_target_len = int(target_len)
        self._dwm_mode = "probe_active"
        return True

    def dwm_probe_disarm(self) -> bool:
        self._dwm_mode = "probe_armed_off"
        return True

    def dwm_probe_collect(self) -> dict[str, list[float]]:
        self._dwm_mode = "probe_armed_off"
        out = {str(L): list(vals) for L, vals in self._dwm_probe_projs.items()}
        for L in self._dwm_probe_projs:
            self._dwm_probe_projs[L] = []
        return out
