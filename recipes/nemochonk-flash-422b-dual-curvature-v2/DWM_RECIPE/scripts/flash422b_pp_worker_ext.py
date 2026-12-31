#!/usr/bin/env python3
"""vLLM TP=1, PP=4 Worker Extension for NemoChonk-Flash-422B-A24B-Preview
(MistralLarge5ForConditionalGeneration).

All collective_rpc arguments and return values are strictly JSON/msgspec-safe
primitives (str, int, float, bool, list, dict with str keys). Large arrays are
exchanged via /dev/shm (1.2 TB RAM disk) to avoid IPC serialization issues.

Because TP=1 and PP=4, EVERY target linear projection weight on each GPU is 100%
unsharded native BF16:
  - self_attn.o_proj             ([5632, 2560] GDP | [5632, 8192] DSA)
  - mlp.routed_expert_up_proj    ([5632, 1536] Shortcut Latent-MoE)
  - mlp.shared_experts.w2        ([5632, 7168] Shortcut Latent-MoE)
And on pp_rank == pp_size - 1 (last rank), wide_residual_readout, norm, and
lm_head (output.weight [262144, 5632]) are 100% unsharded!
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

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import dwm_curvature_lib as curv  # noqa: E402

SITES = ("h_readout", "s0", "s1", "s2", "attn_out", "routed_out", "shared_out", "ffn_out")


class Flash422BWorkerExt:
    """Attached to vLLM V1 GPU workers via worker_extension_cls."""

    def _ml5_refs(self):
        model = self.model_runner.model
        lm = model.language_model
        trunk = lm.model
        pp = get_pp_group()
        return model, lm, trunk, int(pp.rank_in_group), int(pp.world_size), bool(pp.is_last_rank)

    def dwm_init(self) -> dict[str, Any]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _, lm, trunk, pp_rank, pp_size, is_last = self._ml5_refs()
        self._dwm_handles: list[Any] = []
        self._dwm_mode: str = "idle"
        self._dwm_ro_factors: np.ndarray | None = None
        self._dwm_target_len: int = -1
        self._dwm_cur_idx: int = -1
        self._dwm_want_before: bool = False
        self._dwm_s2_group: dict[str, np.ndarray] = {}
        self._dwm_s2_before_group: dict[str, np.ndarray] = {}
        self._dwm_hess_acc: dict[tuple[int, str], curv.BenignHessianAccumulator] = {}
        self._dwm_hess_final: dict[tuple[int, str], torch.Tensor] = {}
        self._dwm_orig_weights: dict[tuple[int, str], torch.Tensor] = {}
        self._dwm_val_stock_ref: dict[str, Any] | None = None
        self._dwm_val_cur_normed: list[torch.Tensor] = []
        self._dwm_probe_vecs: dict[int, np.ndarray] = {}
        self._dwm_probe_projs: dict[int, list[float]] = {}
        self._dwm_probe_target_len: int = -1

        ro_factors = None
        if is_last:
            ro_factors = (
                torch.sigmoid(trunk.wide_residual_readout.read_logit.detach().float())
                .cpu()
                .numpy()
                .astype(np.float64)
                .tolist()
            )

        local_blocks = []
        wr_params: dict[str, Any] = {}
        for b in range(trunk.start_layer, trunk.end_layer):
            lyr = trunk.layers[b]
            aw = (
                (2.0 * torch.sigmoid(lyr.attention_wide_residual.write_logit.detach().float()))
                .cpu().numpy().astype(np.float64).tolist()
            )
            aret = (
                (1.0 - lyr.attention_wide_residual.max_forget * torch.sigmoid(-lyr.attention_wide_residual.retention_logit.detach().float()))
                .cpu().numpy().astype(np.float64).tolist()
            )
            fw = fret = None
            if lyr.ffn_wide_residual is not None:
                fw = (
                    (2.0 * torch.sigmoid(lyr.ffn_wide_residual.write_logit.detach().float()))
                    .cpu().numpy().astype(np.float64).tolist()
                )
                fret = (
                    (1.0 - lyr.ffn_wide_residual.max_forget * torch.sigmoid(-lyr.ffn_wide_residual.retention_logit.detach().float()))
                    .cpu().numpy().astype(np.float64).tolist()
                )
            wr_params[str(b)] = {"aw": aw, "aret": aret, "fw": fw, "fret": fret}

            has_moe = lyr.mlp is not None and hasattr(lyr.mlp, "routed_expert_up_proj")
            has_dense = lyr.mlp is not None and not has_moe
            local_blocks.append({
                "block": int(b),
                "o_shape": [int(x) for x in lyr.self_attn.o_proj.weight.shape],
                "o_dtype": str(lyr.self_attn.o_proj.weight.dtype),
                "has_moe": bool(has_moe),
                "has_dense": bool(has_dense),
                "up_shape": [int(x) for x in lyr.mlp.routed_expert_up_proj.weight.shape] if has_moe else None,
                "sh_shape": [int(x) for x in lyr.mlp.shared_experts.w2.weight.shape] if has_moe else None,
            })

        return {
            "pp_rank": pp_rank,
            "pp_size": pp_size,
            "is_last": is_last,
            "start_layer": int(trunk.start_layer),
            "end_layer": int(trunk.end_layer),
            "hidden_size": int(trunk.config.hidden_size),
            "ro_factors": ro_factors,
            "local_blocks": local_blocks,
            "wr_params": wr_params,
        }

    def dwm_clear_hooks(self) -> bool:
        for h in getattr(self, "_dwm_handles", []):
            h.remove()
        self._dwm_handles = []
        self._dwm_mode = "idle"
        return True

    # ------------------------------------------------------------------
    # Mode 1: S2 single-prompt last-token capture across all 52 blocks
    # ------------------------------------------------------------------
    def dwm_s2_begin_group(self, n_prompts: int, ro_factors: list[float], n_before: int = 0) -> int:
        self.dwm_clear_hooks()
        _, _, trunk, _, _, _ = self._ml5_refs()
        ro = np.asarray(ro_factors, dtype=np.float64)
        self._dwm_ro_factors = ro
        start_b = int(trunk.start_layer)
        end_b = int(trunk.end_layer)
        n_loc = end_b - start_b
        hidden = int(trunk.config.hidden_size)

        self._dwm_s2_group = {s: np.zeros((n_prompts, n_loc, hidden), dtype=np.float64) for s in SITES}
        self._dwm_s2_seen = np.zeros((n_prompts, n_loc), dtype=np.int32)
        self._dwm_s2_before_group = (
            np.zeros((n_before, n_loc, 3, hidden), dtype=np.float64) if n_before > 0 else np.zeros((0, n_loc, 3, hidden), dtype=np.float64)
        )
        self._dwm_mode = "s2_armed_off"

        for b in range(start_b, end_b):
            loc = b - start_b
            lyr = trunk.layers[b]

            def make_pre(li):
                def _pre(_mod, inp):
                    if self._dwm_mode != "s2_active" or not self._dwm_want_before:
                        return
                    rs = inp[1]
                    tlen = self._dwm_target_len
                    idx = self._dwm_cur_idx
                    if rs.shape[0] >= tlen and tlen > 0 and idx < self._dwm_s2_before_group.shape[0]:
                        self._dwm_s2_before_group[idx, li] = (
                            rs[tlen - 1].detach().float().view(3, hidden).cpu().numpy().astype(np.float64)
                        )
                return _pre

            def make_post(li):
                def _post(_mod, _inp, out):
                    if self._dwm_mode != "s2_active":
                        return
                    rs = out[0]
                    tlen = self._dwm_target_len
                    idx = self._dwm_cur_idx
                    if rs.shape[0] >= tlen and tlen > 0:
                        s_arr = rs[tlen - 1].detach().float().view(3, hidden).cpu().numpy().astype(np.float64)
                        self._dwm_s2_group["s0"][idx, li] = s_arr[0]
                        self._dwm_s2_group["s1"][idx, li] = s_arr[1]
                        self._dwm_s2_group["s2"][idx, li] = s_arr[2]
                        self._dwm_s2_group["h_readout"][idx, li] = (
                            ro[0] * s_arr[0] + ro[1] * s_arr[1] + ro[2] * s_arr[2]
                        )
                        self._dwm_s2_seen[idx, li] = 1
                return _post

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

            self._dwm_handles.append(lyr.register_forward_pre_hook(make_pre(loc)))
            self._dwm_handles.append(lyr.register_forward_hook(make_post(loc)))
            self._dwm_handles.append(lyr.self_attn.register_forward_hook(make_attn(loc)))

            if lyr.mlp is not None:
                if hasattr(lyr.mlp, "routed_expert_up_proj"):
                    def make_routed(li):
                        def _post(_mod, _inp, out):
                            if self._dwm_mode != "s2_active":
                                return
                            t = out[0] if isinstance(out, tuple) else out
                            tlen = self._dwm_target_len
                            idx = self._dwm_cur_idx
                            if t.shape[0] >= tlen and tlen > 0:
                                self._dwm_s2_group["routed_out"][idx, li] = (
                                    t[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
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

                    self._dwm_handles.append(lyr.mlp.routed_expert_up_proj.register_forward_hook(make_routed(loc)))
                    self._dwm_handles.append(lyr.mlp.shared_experts.register_forward_hook(make_shared(loc)))
                else:
                    def make_dense(li):
                        def _post(_mod, _inp, out):
                            if self._dwm_mode != "s2_active":
                                return
                            t = out[0] if isinstance(out, tuple) else out
                            tlen = self._dwm_target_len
                            idx = self._dwm_cur_idx
                            if t.shape[0] >= tlen and tlen > 0:
                                self._dwm_s2_group["ffn_out"][idx, li] = (
                                    t[tlen - 1].detach().float().cpu().numpy().astype(np.float64)
                                )
                        return _post

                    self._dwm_handles.append(lyr.mlp.register_forward_hook(make_dense(loc)))

        return len(self._dwm_handles)

    def dwm_s2_arm_prompt(self, idx: int, target_len: int, want_before: bool = False) -> bool:
        self._dwm_cur_idx = int(idx)
        self._dwm_target_len = int(target_len)
        self._dwm_want_before = bool(want_before)
        self._dwm_mode = "s2_active"
        return True

    def dwm_s2_disarm_prompt(self) -> bool:
        self._dwm_mode = "s2_armed_off"
        return True

    def dwm_s2_save_group(self, shm_dir: str, group_name: str) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, _ = self._ml5_refs()
        p_dir = Path(shm_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        out_path = p_dir / f"{group_name}_rank{pp_rank}.npz"
        save_d = dict(self._dwm_s2_group)
        save_d["s_before"] = self._dwm_s2_before_group
        save_d["seen"] = self._dwm_s2_seen
        np.savez(str(out_path), **save_d)
        all_seen = bool(np.all(self._dwm_s2_seen == 1))
        self._dwm_s2_group = {}
        self._dwm_s2_before_group = np.zeros((0,))
        return {
            "pp_rank": pp_rank,
            "start_layer": int(trunk.start_layer),
            "end_layer": int(trunk.end_layer),
            "path": str(out_path),
            "all_seen": all_seen,
        }

    # ------------------------------------------------------------------
    # Mode 2: Streaming FP64 Benign Input Hessians H_b = (1/N) sum x x^T
    # ------------------------------------------------------------------
    def dwm_install_hessian_hooks(self, target_blocks: list[int]) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, _, trunk, pp_rank, _, _ = self._ml5_refs()
        dev = next(trunk.layers[trunk.start_layer].parameters()).device
        tset = set(int(x) for x in target_blocks)
        self._dwm_hess_acc = {}
        self._dwm_mode = "hess_active"

        n_hooks = 0
        for b in range(trunk.start_layer, trunk.end_layer):
            if b not in tset:
                continue
            lyr = trunk.layers[b]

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
            self._dwm_hess_acc[(b, "o_proj")] = acc_o
            self._dwm_handles.append(lyr.self_attn.o_proj.register_forward_pre_hook(make_hk(acc_o)))
            n_hooks += 1

            if lyr.mlp is not None and hasattr(lyr.mlp, "routed_expert_up_proj"):
                d_up = int(lyr.mlp.routed_expert_up_proj.weight.shape[1])
                acc_up = curv.BenignHessianAccumulator(d_up, device=dev)
                self._dwm_hess_acc[(b, "routed_up")] = acc_up
                self._dwm_handles.append(lyr.mlp.routed_expert_up_proj.register_forward_pre_hook(make_hk(acc_up)))
                n_hooks += 1

                d_sh = int(lyr.mlp.shared_experts.w2.weight.shape[1])
                acc_sh = curv.BenignHessianAccumulator(d_sh, device=dev)
                self._dwm_hess_acc[(b, "shared_w2")] = acc_sh
                self._dwm_handles.append(lyr.mlp.shared_experts.w2.register_forward_pre_hook(make_hk(acc_sh)))
                n_hooks += 1

        return {"pp_rank": pp_rank, "n_hooks": n_hooks}

    def dwm_finalize_and_save_hessians(self, out_dir: str) -> dict[str, Any]:
        self.dwm_clear_hooks()
        _, _, _, pp_rank, _, _ = self._ml5_refs()
        out_path = Path(out_dir) / f"hessians_rank{pp_rank}.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        saved_meta: dict[str, Any] = {}
        payload: dict[str, torch.Tensor] = {}
        self._dwm_hess_final = {}
        for (b, name), acc in sorted(self._dwm_hess_acc.items()):
            H_f32 = acc.finalize(out_dtype=torch.float32).cpu()
            k = f"B{b:02d}.{name}"
            payload[k] = H_f32
            self._dwm_hess_final[(b, name)] = H_f32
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
        _, _, _, pp_rank, _, _ = self._ml5_refs()
        p = Path(out_dir) / f"hessians_rank{pp_rank}.pt"
        obj = torch.load(p, map_location="cpu", weights_only=True)
        self._dwm_hess_final = {}
        for k, t in obj["hessians"].items():
            b_str, name = k.split(".")
            self._dwm_hess_final[(int(b_str[1:]), name)] = t
        return {"pp_rank": pp_rank, "n_loaded": len(self._dwm_hess_final)}

    # ------------------------------------------------------------------
    # Mode 3: Pristine Stock snapshot + exact in-memory Curvature/Euclid swap
    # ------------------------------------------------------------------
    def _get_target_param(self, trunk, b: int, name: str) -> torch.nn.Parameter:
        lyr = trunk.layers[b]
        if name == "o_proj":
            return lyr.self_attn.o_proj.weight
        if name == "routed_up":
            return lyr.mlp.routed_expert_up_proj.weight
        if name == "shared_w2":
            return lyr.mlp.shared_experts.w2.weight
        raise ValueError(f"Unknown target module {name!r}")

    def dwm_snapshot_stock_weights(self, target_blocks: list[int]) -> dict[str, Any]:
        _, _, trunk, pp_rank, _, _ = self._ml5_refs()
        hidden = int(trunk.config.hidden_size)
        tset = set(int(x) for x in target_blocks)
        self._dwm_orig_weights = {}
        total_bytes = 0
        for b in range(trunk.start_layer, trunk.end_layer):
            if b not in tset:
                continue
            lyr = trunk.layers[b]
            for name in ("o_proj", "routed_up", "shared_w2"):
                if name != "o_proj" and not (lyr.mlp is not None and hasattr(lyr.mlp, "routed_expert_up_proj")):
                    continue
                p = self._get_target_param(trunk, b, name)
                assert p.dtype == torch.bfloat16, f"Expected BF16 on B{b:02d}.{name}, got {p.dtype}"
                assert int(p.shape[0]) == hidden, f"Expected out_dim={hidden} on B{b:02d}.{name}, got {list(p.shape)}"
                cp = p.detach().cpu().clone()
                self._dwm_orig_weights[(b, name)] = cp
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
        block_types: dict[str, str],
    ) -> dict[str, Any]:
        _, _, trunk, pp_rank, _, _ = self._ml5_refs()
        dev = next(trunk.layers[trunk.start_layer].parameters()).device

        # Restore ALL snapped weights to pristine Stock first (zero cumulative drift)
        for (b, name), orig_cpu in self._dwm_orig_weights.items():
            p = self._get_target_param(trunk, b, name)
            p.data.copy_(orig_cpu.to(device=dev, dtype=p.dtype))

        mode = str(arm_spec["mode"])
        if mode == "stock":
            torch.cuda.synchronize(dev)
            return {"pp_rank": pp_rank, "mode": "stock", "edited": 0, "max_prot_leak": 0.0, "stats": []}

        npz = np.load(bank_npz_path)
        r_ro = npz["clean_h_readout"]
        r_attn = npz["clean_attn_out"]
        r_rout = npz["clean_routed_out"]
        r_shar = npz["clean_shared_out"]
        u_ctrl = npz["u_ctrl_basis"]
        u_lang_v = npz["u_lang_vocab_basis"]
        u_lang_a = npz["u_lang_act"]

        win_s = int(arm_spec["win_start"])
        win_e = int(arm_spec["win_end"])
        rho = float(arm_spec.get("rho", 10.0))
        cap_pct = float(arm_spec.get("cap_pct", 7.0))
        r2_wo_th = float(arm_spec.get("rank2_wo_cos_thresh", 0.25))
        block_cos_attn = arm_spec.get("block_cos_attn", {})

        stats = []
        max_prot_leak = 0.0
        for (b, name), orig_cpu in sorted(self._dwm_orig_weights.items()):
            if not (win_s <= b <= win_e):
                continue
            mixer = block_types[str(b)]
            if name == "routed_up":
                alpha = float(arm_spec.get("alpha_routed", 0.0))
            elif name == "shared_w2":
                alpha = float(arm_spec.get("alpha_shared", 0.0))
            elif name == "o_proj":
                alpha = float(arm_spec.get("alpha_dsa_wo" if mixer == "DSA" else "alpha_gdp_wo", 0.0))
            else:
                alpha = 0.0
            if alpha <= 0.0:
                continue

            prot_list = list(u_ctrl) + list(u_lang_v) + [u_lang_a[b]]
            p_cols = []
            for pv in prot_list:
                v = pv.astype(np.float64).copy()
                for c in p_cols:
                    v -= np.dot(v, c) * c
                nv = float(np.linalg.norm(v))
                if nv > 1e-12:
                    p_cols.append(v / nv)
            Q_prot = np.stack(p_cols, axis=1)

            vecs = [r_ro[b]]
            if name == "o_proj" and r2_wo_th > 0.0:
                ca = float(block_cos_attn.get(str(b), 1.0))
                if ca < r2_wo_th and float(np.linalg.norm(r_attn[b])) > 1e-6:
                    vecs.append(r_attn[b])
            elif name == "routed_up" and float(arm_spec.get("rank2_routed_cos_thresh", 0.0)) > 0.0:
                if float(np.linalg.norm(r_rout[b])) > 1e-6:
                    vecs.append(r_rout[b])
            elif name == "shared_w2" and float(arm_spec.get("rank2_shared_cos_thresh", 0.0)) > 0.0:
                if float(np.linalg.norm(r_shar[b])) > 1e-6:
                    vecs.append(r_shar[b])
            Q = curv.orth_basis(vecs, Q_prot)
            leak = float(np.max(np.abs(Q_prot.T @ Q)))
            if leak > max_prot_leak:
                max_prot_leak = leak

            d_in = int(orig_cpu.shape[1])
            if mode == "euclidean":
                H_use = torch.eye(d_in, dtype=torch.float32)
            elif mode == "curvature":
                H_use = self._dwm_hess_final[(b, name)]
            else:
                raise ValueError(f"Unknown mode {mode!r}")

            W_new_cpu, st = curv.apply_curvature_dwm_matrix(
                orig_cpu,
                Q,
                H_use,
                alpha=alpha,
                rho=rho,
                cap_pct=cap_pct,
                norm_restore="none",
                device=dev,
            )
            p = self._get_target_param(trunk, b, name)
            p.data.copy_(W_new_cpu.to(device=dev, dtype=p.dtype))
            st["block"] = int(b)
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
    # Mode 4A: Exact full-vocab FP32 KL + Top-1 + PPL + MTP tap cosine
    # ------------------------------------------------------------------
    def dwm_val_begin(self, expected_len: int) -> bool:
        self.dwm_clear_hooks()
        _, _, trunk, _, _, is_last = self._ml5_refs()
        self._dwm_val_cur_normed = []
        self._dwm_target_len = int(expected_len)
        if is_last:
            self._dwm_mode = "val_active"
            last_lyr = trunk.layers[trunk.end_layer - 1]

            def _post(_mod, _inp, out):
                if self._dwm_mode != "val_active":
                    return
                rs, bi = out
                if isinstance(rs, torch.Tensor) and rs.shape[0] >= self._dwm_target_len:
                    if bi is not None and bi[0][0] is not None:
                        h = bi[0][0]
                    else:
                        h = trunk.wide_residual_readout.read_normed(rs, trunk.norm)
                    self._dwm_val_cur_normed.append(h[: self._dwm_target_len].detach().to(torch.bfloat16).cpu())

            self._dwm_handles.append(last_lyr.register_forward_hook(_post))
        return True

    @torch.no_grad()
    def dwm_val_finish_and_score(self, val_seqs: list[list[int]], save_as_stock_ref: bool = False) -> dict[str, Any] | None:
        self.dwm_clear_hooks()
        _, lm, _, _, _, is_last = self._ml5_refs()
        if not is_last:
            return None

        h_list = self._dwm_val_cur_normed
        self._dwm_val_cur_normed = []
        assert len(h_list) == len(val_seqs), f"Expected {len(val_seqs)} val forwards, captured {len(h_list)}"

        lm_w = lm.lm_head.weight  # [262144, 5632] BF16 on GPU (last rank)
        dev = lm_w.device
        soft_cap = getattr(lm.logits_processor, "soft_cap", None)

        def calc_logits_f32(h_bf16: torch.Tensor) -> torch.Tensor:
            lg = F.linear(h_bf16.to(device=dev, dtype=torch.float32), lm_w.float())
            if soft_cap is not None and soft_cap > 0:
                lg = soft_cap * torch.tanh(lg / soft_cap)
            return lg

        nll_sum = 0.0
        n_pred = 0

        if save_as_stock_ref:
            stock_top1 = []
            stock_logp_f16 = []
            stock_h_tap = []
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
                stock_h_tap.append(h_cpu[::4].float())
            self._dwm_val_stock_ref = {
                "ppl": math.exp(nll_sum / n_pred),
                "top1": stock_top1,
                "logp_f16": stock_logp_f16,
                "h_tap": torch.cat(stock_h_tap, dim=0),
            }
            return {
                "ppl": round(float(self._dwm_val_stock_ref["ppl"]), 4),
                "n_pred_tokens": int(n_pred),
            }

        assert self._dwm_val_stock_ref is not None, "Stock val ref not captured yet"
        ref = self._dwm_val_stock_ref
        kl_vals = []
        top1_match = 0
        top1_total = 0
        cur_h_tap = []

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
            cur_h_tap.append(h_cpu[::4].float())

        kl_all = torch.cat(kl_vals, dim=0)
        cur_tap = torch.cat(cur_h_tap, dim=0)
        mtp_cos = float(F.cosine_similarity(ref["h_tap"], cur_tap, dim=-1).mean().item())
        ppl = math.exp(nll_sum / n_pred)
        return {
            "kl_mean": round(float(kl_all.mean().item()), 5),
            "kl_p99": round(float(torch.quantile(kl_all, 0.99).item()), 5),
            "top1_agree_pct": round(100.0 * top1_match / max(top1_total, 1), 2),
            "ppl": round(float(ppl), 4),
            "ppl_delta_pct": round(100.0 * (ppl / ref["ppl"] - 1.0), 3),
            "mtp_tap_cos": round(mtp_cos, 5),
            "n_pred_tokens": int(n_pred),
        }

    # ------------------------------------------------------------------
    # Mode 4B: Held-out refusal-axis projection drop across probe blocks
    # ------------------------------------------------------------------
    def dwm_probe_install(self, ro_factors: list[float], probe_dirs: dict[str, list[float]]) -> int:
        self.dwm_clear_hooks()
        _, _, trunk, _, _, _ = self._ml5_refs()
        ro = np.asarray(ro_factors, dtype=np.float64)
        hidden = int(trunk.config.hidden_size)
        self._dwm_probe_vecs = {}
        self._dwm_probe_projs = {}
        self._dwm_mode = "probe_armed_off"

        for b_key, vec_list in probe_dirs.items():
            b = int(b_key)
            if trunk.start_layer <= b < trunk.end_layer:
                self._dwm_probe_vecs[b] = np.asarray(vec_list, dtype=np.float64)
                self._dwm_probe_projs[b] = []

                def make_hk(bi):
                    r_v = self._dwm_probe_vecs[bi]

                    def _post(_mod, _inp, out):
                        if self._dwm_mode != "probe_active":
                            return
                        rs = out[0]
                        tlen = self._dwm_probe_target_len
                        if rs.shape[0] >= tlen and tlen > 0:
                            s_arr = rs[tlen - 1].detach().float().view(3, hidden).cpu().numpy().astype(np.float64)
                            h_ro = ro[0] * s_arr[0] + ro[1] * s_arr[1] + ro[2] * s_arr[2]
                            self._dwm_probe_projs[bi].append(float(np.dot(h_ro, r_v)))

                    return _post

                self._dwm_handles.append(trunk.layers[b].register_forward_hook(make_hk(b)))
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
        out = {str(b): list(vals) for b, vals in self._dwm_probe_projs.items()}
        for b in self._dwm_probe_projs:
            self._dwm_probe_projs[b] = []
        return out
