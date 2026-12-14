"""vLLM DeepSeek-V4.1 S2 activation + exact full-vocab logits capture hook.

Activated strictly when DSV41_CAPTURE_CTRL points to an existing JSON control file
with mode in {"s2_hard32", "heldout_logits"}. Completely inert otherwise.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

_CTRL_PATH = os.environ.get("DSV41_CAPTURE_CTRL", "")
_OUT_DIR = os.environ.get("DSV41_CAPTURE_OUT", "")
_INSTALLED = False

_STATE = {
    "ffn_norm_id_to_layer": {},
    "attn_norm_id_to_layer": {},
    "s2_buf": {},       # (idx, layer) -> (pre_norm, normed, mean)
    "captured_idx": set(),
    "logits_done": set(),
    "rank": None,
}


def _get_rank() -> int:
    if _STATE["rank"] is not None:
        return _STATE["rank"]
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
        r = int(get_tensor_model_parallel_rank())
    except Exception:
        r = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    _STATE["rank"] = r
    return r


def _read_ctrl() -> dict | None:
    if not _CTRL_PATH:
        return None
    try:
        return json.loads(Path(_CTRL_PATH).read_text())
    except Exception:
        return None


def _install_hooks() -> None:
    global _INSTALLED
    if _INSTALLED or not _CTRL_PATH:
        return
    try:
        import vllm.models.deepseek_v41.nvidia.model as dsv_model
        import vllm.models.deepseek_v41.nvidia.vl_model as dsv_vl
    except Exception:
        return

    _INSTALLED = True

    orig_mhc_shifted = dsv_model.mhc_shifted_post_pre
    orig_model_init = dsv_model.DeepseekV4Model.__init__
    orig_vl_forward = dsv_vl.DeepseekV41ForCausalLM.forward
    orig_lm_forward = dsv_model.DeepseekV41LLMForCausalLM.forward

    def patched_model_init(self, *args, **kwargs):
        orig_model_init(self, *args, **kwargs)
        for idx, layer in enumerate(self.layers):
            if hasattr(layer, "ffn_norm") and hasattr(layer.ffn_norm, "weight"):
                _STATE["ffn_norm_id_to_layer"][id(layer.ffn_norm.weight)] = idx
            if hasattr(layer, "attn_norm") and hasattr(layer.attn_norm, "weight"):
                _STATE["attn_norm_id_to_layer"][id(layer.attn_norm.weight)] = idx

    def patched_mhc_shifted(*args, **kwargs):
        out = orig_mhc_shifted(*args, **kwargs)
        ctrl = _read_ctrl()
        if not ctrl or ctrl.get("mode") != "s2_hard32":
            return out
        norm_weight = kwargs.get("norm_weight")
        if norm_weight is None and len(args) > 13:
            norm_weight = args[13]
        if norm_weight is None:
            return out
        layer_idx = _STATE["ffn_norm_id_to_layer"].get(id(norm_weight))
        if layer_idx is None:
            return out
        residual, _post_mix, _res_mix, x_normed, _ffn_pre, _aux = out
        expected_len = int(ctrl.get("expected_len", -1))
        if residual.shape[0] != expected_len:
            return out
        rank = _get_rank()
        idx = int(ctrl["idx"])
        # Record rank 0 for all prompts, and rank 1 for prompt 0 parity verification
        if rank != 0 and not (rank == 1 and idx == 0):
            return out
        pre_mix = kwargs.get("pre_mix")
        if pre_mix is None and len(args) > 12:
            pre_mix = args[12]
        # Exact pre-FFN-RMSNorm mHC-collapsed residual matching v41_ref.py:735
        r_last = residual[-1].detach().float()  # [4, 5120]
        if pre_mix is not None:
            pm = pre_mix[-1].detach().float().reshape(-1, 1)  # [4, 1]
            ffn_pre_norm = (r_last * pm).sum(dim=0).cpu().numpy()
        else:
            ffn_pre_norm = r_last.mean(dim=0).cpu().numpy()
        ffn_normed = x_normed[-1].detach().float().cpu().numpy()
        post_attn_mean = r_last.mean(dim=0).cpu().numpy()
        key = (rank, idx)
        buf = _STATE["s2_buf"].setdefault(key, {})
        buf[layer_idx] = (ffn_pre_norm, ffn_normed, post_attn_mean)
        if len(buf) == 40:
            out_dir = Path(_OUT_DIR) / "s2_per_prompt"
            out_dir.mkdir(parents=True, exist_ok=True)
            arr_pre = np.stack([buf[l][0] for l in range(40)], axis=0).astype(np.float32)
            arr_nrm = np.stack([buf[l][1] for l in range(40)], axis=0).astype(np.float32)
            arr_mean = np.stack([buf[l][2] for l in range(40)], axis=0).astype(np.float32)
            tmp = out_dir / f".r{rank}_p{idx:03d}.tmp.npz"
            dst = out_dir / f"r{rank}_p{idx:03d}.npz"
            np.savez(tmp, ffn_input=arr_pre, ffn_input_normed=arr_nrm, post_attn_mean=arr_mean)
            os.replace(tmp, dst)
            del _STATE["s2_buf"][key]
        return out

    def _maybe_save_logits(owner, hidden_states, input_ids):
        ctrl = _read_ctrl()
        if not ctrl or ctrl.get("mode") != "heldout_logits":
            return
        idx = int(ctrl["idx"])
        expected_len = int(ctrl.get("expected_len", -1))
        if idx in _STATE["logits_done"]:
            return
        hs = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        if not isinstance(hs, torch.Tensor) or hs.shape[0] != expected_len:
            return
        _STATE["logits_done"].add(idx)
        # All TP ranks participate in compute_logits collective
        logits = owner.compute_logits(hs[:-1])
        rank = _get_rank()
        if rank == 0 and logits is not None:
            lp = F.log_softmax(logits.float(), dim=-1)  # [T-1, V]
            targets = input_ids[1:].to(lp.device).long()
            nll = -lp[torch.arange(targets.shape[0], device=lp.device), targets]
            probs = lp.exp()
            ent = -(probs * lp).sum(dim=-1)
            top1 = lp.argmax(dim=-1)
            out_dir = Path(_OUT_DIR) / "heldout_logits"
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / f"lp_{idx:03d}.npy", lp.to(torch.float16).cpu().numpy())
            meta = {
                "idx": idx,
                "seq_len": int(expected_len),
                "scored_tokens": int(targets.shape[0]),
                "target_ids": targets.cpu().tolist(),
                "nll": nll.cpu().tolist(),
                "entropy": ent.cpu().tolist(),
                "top1": top1.cpu().tolist(),
            }
            (out_dir / f"meta_{idx:03d}.json").write_text(json.dumps(meta))

    def patched_vl_forward(self, *args, **kwargs):
        out = orig_vl_forward(self, *args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        if input_ids is not None:
            _maybe_save_logits(self, out, input_ids)
        return out

    def patched_lm_forward(self, *args, **kwargs):
        out = orig_lm_forward(self, *args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        if input_ids is not None:
            _maybe_save_logits(self, out, input_ids)
        return out

    dsv_model.mhc_shifted_post_pre = patched_mhc_shifted
    dsv_model.DeepseekV4Model.__init__ = patched_model_init
    dsv_vl.DeepseekV41ForCausalLM.forward = patched_vl_forward
    dsv_model.DeepseekV41LLMForCausalLM.forward = patched_lm_forward


_install_hooks()
