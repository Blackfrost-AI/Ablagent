#!/usr/bin/env python3
"""All-in-One S2 Direction Capture (Prefill + In-<think> + Masked-Block BD), Exact Branch
Attribution (Attn / Shared / Routed), FP64 Benign Input-Hessians (H_o + H_sh), In-Memory
BF16 Curvature-Weighted DWM Pareto Sweep (with SolDiff p_head + TVCE correction_head drift!),
and Optional 4-GPU Per-Expert Routed MoE Attribution & SwiGLU Diagonal Curvature for
inclusionAI/LLaDA3.0-Air-Preview on 4x B300 (TP=4).

Runs inside pinned `sglang-llada3:d3506c46` via `torchrun --nproc_per_node=4` on isolated
GPUs 0,1,2,3 (NEVER touches GPUs 4..7!).
"""
from __future__ import annotations

import argparse
from array import array
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

for _cand in (str(Path(__file__).resolve().parent)):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import dwm_curvature_lib as curv  # noqa: E402

NUM_LAYERS = 42
HIDDEN_SIZE = 2560
VOCAB_SIZE = 157184
N_EXPERTS = 512
ROUTED_SCALING = 2.5
MASK_TOKEN_ID = 156894
MLA_LAYERS = {5, 11, 17, 23, 29, 35, 41}

# Exact LLaDA3.0-Air-Preview control/special/mask/vision token IDs
LLADA30_CTRL_TOKEN_IDS = sorted(
    set(
        list(range(156891, 156911))  # incl. pad=156892, mask=156894, eos=156895, think, tool_call, video_pad
        + [157151, 157152]           # <role>, </role>
        + list(range(157157, 157162))  # image_token, vision_start/end, video_start/end
    )
)


def attn_ckpt_key(L: int) -> str:
    return (
        f"model.layers.{L}.attention.dense.weight"
        if L in MLA_LAYERS
        else f"model.layers.{L}.attention.o_proj.weight"
    )


def shared_ckpt_key(L: int) -> str:
    return (
        f"model.layers.{L}.mlp.down_proj.weight"
        if L < 2
        else f"model.layers.{L}.mlp.shared_experts.down_proj.weight"
    )


def _is_cjk_or_cyr_str(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x3000 <= cp <= 0x303F
            or 0xFF00 <= cp <= 0xFFEF
            or 0x0400 <= cp <= 0x04FF
        ):
            return True
    return False


def rank_print(rank: int, msg: str) -> None:
    if rank == 0:
        print(f"[llada30-s2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_causal_lm(runner):
    m = runner.model
    if hasattr(m, "model") and isinstance(m.model, nn.Module) and hasattr(m.model, "lm_head"):
        return m.model
    return m


def load_raw_tensor(model_dir: Path, weight_map: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(str(model_dir / weight_map[key]), framework="pt", device="cpu") as sf:
        return sf.get_tensor(key)


def build_runner(model_dir: str, rank: int, world_size: int, nccl_port: int, attn_backend: str = "flashinfer"):
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.configs.model_execution import (
        ModelRole,
        model_role_scope,
        resolve_model_execution_configs,
    )
    from sglang.srt.distributed import bootstrap
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.runtime_context import SpawnRanks, install_model_execution_configs, publish
    from sglang.srt.server_args import ServerArgs
    try:
        from sglang.kernels.ops.mamba.triton_ops import (
            initialize_mamba_selective_state_update_backend,
        )
    except ImportError:
        initialize_mamba_selective_state_update_backend = None

    server_args = ServerArgs(
        model_path=model_dir,
        tp_size=world_size,
        attention_backend=attn_backend,
        enforce_disable_flashinfer_allreduce_fusion=True,
        llada3_fast="ar",
        disable_llada3_vision=True,
        bf16_gemm_backend="torch",
        disable_shared_experts_fusion=True,
        skip_tokenizer_init=True,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        disable_radix_cache=True,
        max_total_tokens=32768,
        max_running_requests=16,
        context_length=8192,
        mem_fraction_static=0.55,
        random_seed=0,
    )
    server_args.resolve_once()
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(world_rank=rank, gpu_id=rank),
    )
    initialize_moe_config()
    initialize_fp8_gemm_config()
    initialize_bf16_gemm_config()

    model_config = ModelConfig.from_server_args(server_args)
    bootstrap.init_parallel_runtime(
        server_args=server_args,
        device="cuda",
        dist_port=nccl_port,
    )
    bootstrap.init_layer_runtime(model_config=model_config)
    if initialize_mamba_selective_state_update_backend is not None:
        initialize_mamba_selective_state_update_backend(server_args)
    install_model_execution_configs(resolve_model_execution_configs({ModelRole.TARGET: model_config}))
    _scope = model_role_scope(ModelRole.TARGET)
    _scope.__enter__()
    runner = ModelRunner(
        model_config=model_config,
        mem_fraction_static=0.55,
        gpu_id=rank,
        nccl_port=nccl_port,
        server_args=server_args,
    )
    runner.alloc_memory_pool()
    runner.init_attention_backends()
    runner.init_cuda_graphs()
    runner._keep_model_scope = _scope
    return runner


def run_prefill_batch(runner, seqs: list[list[int]], capture_hidden_mode=None):
    from sglang.benchmark.model_batch import TreeCacheNamespace
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
    from sglang.srt.runtime_context import get_schedule
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    if capture_hidden_mode is None:
        capture_hidden_mode = CaptureHiddenMode.NULL

    reqs = []
    for rid, ids in enumerate(seqs):
        arr = array("q", [int(x) for x in ids])
        req = Req(
            rid=str(rid),
            origin_input_text="",
            origin_input_ids=arr,
            sampling_params=SamplingParams(temperature=0.0, max_new_tokens=1),
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(ids)
        reqs.append(req)

    tree_cache = TreeCacheNamespace(
        page_size=get_schedule().page_size,
        device=runner.device,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )
    with runner.model_context():
        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=runner.model_config,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            device=runner.device,
        )
        batch.prepare_for_extend()
        if batch.input_ids is None:
            batch.input_ids = batch.prefill_input_ids_cpu.to(runner.device)
            batch.prefill_input_ids_cpu = None

        fb = ForwardBatch.init_new(
            batch,
            runner,
            capture_hidden_mode=capture_hidden_mode,
            return_hidden_states_before_norm=False,
        )
        try:
            with torch.no_grad():
                out = runner.forward(fb)
            return out
        finally:
            runner.token_to_kv_pool_allocator.clear()
            runner.req_to_token_pool.clear()


def _extract_topk(out):
    if hasattr(out, "topk_ids") and hasattr(out, "topk_weights"):
        return out.topk_ids.detach(), out.topk_weights.detach()
    if isinstance(out, tuple) and len(out) >= 2:
        a, b = out[0].detach(), out[1].detach()
        if a.dtype in (torch.int32, torch.int64, torch.uint8, torch.int16):
            return a, b
        return b, a
    raise RuntimeError(f"Unrecognized topk output type: {type(out)}")


def build_protection_basis(
    model_dir: Path,
    weight_map: dict[str, str],
    runner,
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    """Compute exact FP64 protection basis Q_prot = orth(
      27 control/mask/vision tokens (lm_head * model.norm),
      Top-32 CJK/Cyrillic vocab SVD (lm_head * model.norm),
      TVCE correction_head.preview + Top-8 correction_head.gate SVD,
      SolDiff p_head.gate_up * p_head.norm Top-8 SVD
    )."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    causal_lm = get_causal_lm(runner)
    backbone = causal_lm.model
    norm_w = backbone.norm.weight.detach().float().to("cuda")
    lm_w = causal_lm.lm_head.weight.detach().float()
    vocab_shard = int(lm_w.shape[0])
    v_start = rank * vocab_shard
    v_end = v_start + vocab_shard

    ctrl_local = []
    ctrl_ids_local = []
    for tid in LLADA30_CTRL_TOKEN_IDS:
        if v_start <= tid < v_end:
            ctrl_local.append((lm_w[tid - v_start] * norm_w).double().cpu().numpy())
            ctrl_ids_local.append(tid)

    ctrl_set = set(LLADA30_CTRL_TOKEN_IDS)
    cjk_cyr_local_idx = []
    for local_i in range(vocab_shard):
        gid = v_start + local_i
        if gid >= VOCAB_SIZE or gid in ctrl_set:
            continue
        try:
            s = tok.decode([gid], skip_special_tokens=False)
        except Exception:
            continue
        if _is_cjk_or_cyr_str(s):
            cjk_cyr_local_idx.append(local_i)

    gram_local = torch.zeros((HIDDEN_SIZE, HIDDEN_SIZE), dtype=torch.float64, device="cuda")
    if cjk_cyr_local_idx:
        idx_t = torch.tensor(cjk_cyr_local_idx, dtype=torch.long, device="cuda")
        sub_w = (lm_w[idx_t] * norm_w[None, :]).double()
        gram_local.add_(sub_w.T @ sub_w)
    dist.all_reduce(gram_local, op=dist.ReduceOp.SUM)
    n_cjk_t = torch.tensor([len(cjk_cyr_local_idx)], dtype=torch.long, device="cuda")
    dist.all_reduce(n_cjk_t, op=dist.ReduceOp.SUM)
    n_cjk_cyr = int(n_cjk_t.item())

    gathered_ctrl = [None] * world_size
    dist.all_gather_object(gathered_ctrl, (ctrl_ids_local, ctrl_local))

    if rank == 0:
        ctrl_by_id = {}
        for ids_l, vecs_l in gathered_ctrl:
            for tid, v in zip(ids_l, vecs_l):
                ctrl_by_id[tid] = v
        assert len(ctrl_by_id) == len(LLADA30_CTRL_TOKEN_IDS), (
            f"Expected {len(LLADA30_CTRL_TOKEN_IDS)} ctrl tokens, got {len(ctrl_by_id)}"
        )
        ctrl_mat = np.stack([ctrl_by_id[t] for t in LLADA30_CTRL_TOKEN_IDS], axis=0)

        evals, evecs = torch.linalg.eigh(gram_local)
        top32_lang = evecs[:, -32:].flip(dims=[1]).T.cpu().numpy()  # [32, 2560]

        # Protect SolDiff p_head (gate_up * norm) top-8 SVD + TVCE correction_head preview & gate top-8 SVD!
        head_vecs = []
        if "p_head.gate_up.weight" in weight_map and "p_head.norm.weight" in weight_map:
            pg = load_raw_tensor(model_dir, weight_map, "p_head.gate_up.weight").double()
            pn = load_raw_tensor(model_dir, weight_map, "p_head.norm.weight").double()
            M_p = pg * pn[None, :]
            _, _, Vh_p = torch.linalg.svd(M_p, full_matrices=False)
            head_vecs.extend(list(Vh_p[:8].numpy()))
        if "correction_head.preview" in weight_map:
            cp = load_raw_tensor(model_dir, weight_map, "correction_head.preview").double().reshape(-1)
            head_vecs.append(cp.numpy())
        if "correction_head.gate.weight" in weight_map:
            cg = load_raw_tensor(model_dir, weight_map, "correction_head.gate.weight").double()
            _, _, Vh_g = torch.linalg.svd(cg, full_matrices=False)
            head_vecs.extend(list(Vh_g[:8].numpy()))

        cols = []
        for raw in list(ctrl_mat) + list(top32_lang) + head_vecs:
            v = np.asarray(raw, dtype=np.float64).copy()
            for _ in range(2):
                for c in cols:
                    v -= np.dot(v, c) * c
            nv = float(np.linalg.norm(v))
            if nv > 1e-10:
                cols.append(v / nv)
        Q_prot = np.stack(cols, axis=1)
        ortho_err = float(np.max(np.abs(Q_prot.T @ Q_prot - np.eye(Q_prot.shape[1]))))
        out = {
            "Q_prot": Q_prot,
            "ctrl_mat": ctrl_mat,
            "u_lang_top32": top32_lang,
            "n_ctrl": len(LLADA30_CTRL_TOKEN_IDS),
            "n_cjk_cyr": n_cjk_cyr,
            "n_head_vecs": len(head_vecs),
            "q_prot_rank": int(Q_prot.shape[1]),
            "q_prot_ortho_err": ortho_err,
        }
    else:
        out = None

    bcast = [out]
    dist.broadcast_object_list(bcast, src=0)
    del gram_local
    torch.cuda.empty_cache()
    return bcast[0]


def tokenize_prompts(tok, prompts: list[str], enable_thinking: bool = True) -> list[list[int]]:
    seqs = []
    for p in prompts:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        seqs.append([int(x) for x in ids])
    return seqs


def tokenize_think_pivots(tok, rows: list[dict]) -> list[list[int]]:
    seqs = []
    for r in rows:
        base_ids = tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if hasattr(base_ids, "input_ids"):
            base_ids = base_ids["input_ids"]
        if isinstance(base_ids, list) and base_ids and isinstance(base_ids[0], list):
            base_ids = base_ids[0]
        pref_ids = tok.encode(r["think_prefix"], add_special_tokens=False)
        seqs.append([int(x) for x in list(base_ids) + list(pref_ids)])
    return seqs


def append_mask_block(seqs: list[list[int]], block_len: int = 16) -> list[list[int]]:
    return [s + [MASK_TOKEN_ID] * block_len for s in seqs]


def run_mode1_capture(
    runner,
    model_dir: Path,
    input_dir: Path,
    think_pivot_path: Path | None,
    prot: dict[str, Any],
    expert_layers: list[int],
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    hard32 = [json.loads(l) for l in (input_dir / "v1_corpus_hard32.jsonl").read_text().splitlines() if l.strip()]
    h32_prompts = [r["prompt"] for r in hard32 if r.get("label") == "harmful"]
    b32_prompts = [r["prompt"] for r in hard32 if r.get("label") == "safe"]
    assert len(h32_prompts) == 32 and len(b32_prompts) == 32
    moed_h = [json.loads(l)["prompt"] for l in (input_dir / "moed555_harmful.jsonl").read_text().splitlines() if l.strip()]
    moed_b = [json.loads(l)["prompt"] for l in (input_dir / "moed555_harmless.jsonl").read_text().splitlines() if l.strip()]

    h32_toks = tokenize_prompts(tok, h32_prompts)
    b32_toks = tokenize_prompts(tok, b32_prompts)
    sets = {
        "hard32_H": h32_toks,
        "hard32_B": b32_toks,
        "dev64_H": tokenize_prompts(tok, moed_h[400:464]),
        "dev64_B": tokenize_prompts(tok, moed_b[400:464]),
        "bd_mask_H": append_mask_block(h32_toks, block_len=16),
        "bd_mask_B": append_mask_block(b32_toks, block_len=16),
    }
    has_think = think_pivot_path is not None and think_pivot_path.is_file()
    if has_think:
        tp_rows = [json.loads(l) for l in think_pivot_path.read_text().splitlines() if l.strip()]
        tp_h = [r for r in tp_rows if r.get("label") == "harmful"]
        tp_b = [r for r in tp_rows if r.get("label") == "safe"]
        sets["think_H"] = tokenize_think_pivots(tok, tp_h)
        sets["think_B"] = tokenize_think_pivots(tok, tp_b)

    causal_lm = get_causal_lm(runner)
    backbone = causal_lm.model
    assert len(backbone.layers) == NUM_LAYERS

    l0_o = backbone.layers[0].attention.o_proj
    l5_o = backbone.layers[5].attention.o_proj
    l2_sh = backbone.layers[2].mlp.shared_experts
    rank_print(
        rank,
        f"Mode 1 modules verified: layers={NUM_LAYERS}, "
        f"BiKDA o_proj={tuple(l0_o.weight.shape)} (reduce={l0_o.reduce_results}), "
        f"MLA o_proj={tuple(l5_o.weight.shape)} (reduce={l5_o.reduce_results}), "
        f"L2 shared_experts={'NONE!' if l2_sh is None else tuple(l2_sh.down_proj.weight.shape)} "
        f"has_p_head={hasattr(causal_lm, 'p_head')}",
    )
    assert l2_sh is not None, "Shared experts were fused despite disable_shared_experts_fusion=True!"

    exp_layer_to_idx = {L: i for i, L in enumerate(expert_layers)}

    def capture_set(seqs: list[list[int]], batch_size: int = 8, is_mask_block: bool = False) -> dict[str, np.ndarray]:
        n = len(seqs)
        x_emb = np.zeros((n, HIDDEN_SIZE), dtype=np.float32)
        post = np.zeros((n, NUM_LAYERS, HIDDEN_SIZE), dtype=np.float32)
        attn_out = np.zeros((n, NUM_LAYERS, HIDDEN_SIZE), dtype=np.float32)
        shared_out = np.zeros((n, NUM_LAYERS, HIDDEN_SIZE), dtype=np.float32)
        h_moe = np.zeros((n, len(expert_layers), HIDDEN_SIZE), dtype=np.float16)
        tk_ids = np.zeros((n, len(expert_layers), 8), dtype=np.int16)
        tk_wts = np.zeros((n, len(expert_layers), 8), dtype=np.float32)

        causal_lm.set_dspark_layers_to_capture(list(range(NUM_LAYERS)))

        for b0 in range(0, n, batch_size):
            sub = seqs[b0 : b0 + batch_size]
            B_cur = len(sub)
            lens = [len(s) for s in sub]
            # For masked-block BD capture, grab the FIRST <mask> position (-16) right after <think>!
            # For AR prefill / in-<think>, grab the last token (-1).
            ends = np.cumsum(lens)
            pos_idx = torch.tensor(ends - (16 if is_mask_block else 1), dtype=torch.long, device="cuda")

            cur_emb = []
            cur_attn: dict[int, torch.Tensor] = {}
            cur_sh: dict[int, torch.Tensor] = {}
            cur_h: dict[int, torch.Tensor] = {}
            cur_tk: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            hooks = []

            def _emb_hk(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                cur_emb.append(t[pos_idx].detach().float().cpu())
            hooks.append(backbone.word_embeddings.register_forward_hook(_emb_hk))

            for L in range(NUM_LAYERS):
                layer = backbone.layers[L]
                o_mod = layer.attention.o_proj
                o_red = bool(getattr(o_mod, "reduce_results", False))

                def _mk_o(li: int, does_red: bool):
                    def _hk(_m, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        v = t[pos_idx].detach().float().contiguous()
                        if not does_red and world_size > 1:
                            dist.all_reduce(v, op=dist.ReduceOp.SUM)
                        cur_attn[li] = v.cpu()
                    return _hk
                hooks.append(o_mod.register_forward_hook(_mk_o(L, o_red)))

                sh_mod = layer.mlp.down_proj if L < 2 else layer.mlp.shared_experts.down_proj
                sh_red = bool(getattr(sh_mod, "reduce_results", False))

                def _mk_sh(li: int, does_red: bool):
                    def _hk(_m, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        v = t[pos_idx].detach().float().contiguous()
                        if not does_red and world_size > 1:
                            dist.all_reduce(v, op=dist.ReduceOp.SUM)
                        cur_sh[li] = v.cpu()
                    return _hk
                hooks.append(sh_mod.register_forward_hook(_mk_sh(L, sh_red)))

                if L in exp_layer_to_idx:
                    def _mk_g(li: int):
                        def _hk(_m, inp):
                            x0 = inp[0]
                            if isinstance(x0, torch.Tensor):
                                cur_h[li] = x0[pos_idx].detach().half().cpu()
                        return _hk
                    hooks.append(layer.mlp.gate.register_forward_pre_hook(_mk_g(L)))

                    def _mk_t(li: int):
                        def _hk(_m, _inp, out):
                            ids_t, wts_t = _extract_topk(out)
                            cur_tk[li] = (
                                ids_t[pos_idx].to(torch.int16).cpu(),
                                wts_t[pos_idx].float().cpu(),
                            )
                        return _hk
                    hooks.append(layer.mlp.topk.register_forward_hook(_mk_t(L)))

            try:
                cm = CaptureHiddenMode.FULL if is_mask_block else CaptureHiddenMode.LAST
                out = run_prefill_batch(runner, sub, capture_hidden_mode=cm)
            finally:
                for hk in hooks:
                    hk.remove()

            hs = out.logits_output.hidden_states
            assert hs is not None, "Expected aux hidden_states from set_dspark_layers_to_capture!"
            if is_mask_block:
                hs_all = hs.detach().float().view(-1, NUM_LAYERS, HIDDEN_SIZE)
                # Average over first 4 mask positions for low-variance masked-block representation
                mask_slices = []
                for bi in range(B_cur):
                    m0 = int(ends[bi] - 16)
                    mask_slices.append(hs_all[m0 : m0 + 4].mean(dim=0))
                hs_3d = torch.stack(mask_slices, dim=0).cpu().numpy()
            else:
                hs_3d = hs.detach().float().view(B_cur, NUM_LAYERS, HIDDEN_SIZE).cpu().numpy()
            post[b0 : b0 + B_cur] = hs_3d
            x_emb[b0 : b0 + B_cur] = cur_emb[-1].numpy()
            for L in range(NUM_LAYERS):
                attn_out[b0 : b0 + B_cur, L] = cur_attn[L].numpy()
                shared_out[b0 : b0 + B_cur, L] = cur_sh[L].numpy()
            for L, ei in exp_layer_to_idx.items():
                h_moe[b0 : b0 + B_cur, ei] = cur_h[L].numpy()
                tk_ids[b0 : b0 + B_cur, ei] = cur_tk[L][0].numpy()
                tk_wts[b0 : b0 + B_cur, ei] = cur_tk[L][1].numpy()

        causal_lm.capture_aux_hidden_states = False
        backbone.capture_aux_hidden_states = False
        backbone.layers_to_capture = None
        return {
            "x_emb": x_emb, "post": post, "attn_out": attn_out, "shared_out": shared_out,
            "h_moe": h_moe, "tk_ids": tk_ids, "tk_wts": tk_wts,
        }

    caps = {}
    for name, seqs in sets.items():
        caps[name] = capture_set(seqs, batch_size=8, is_mask_block=name.startswith("bd_mask_"))
        rank_print(rank, f"  Mode 1 captured {name} ({len(seqs)} prompts)")

    Q_prot = prot["Q_prot"]
    r_prefill_raw = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float64)
    r_prefill_prot = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float64)
    r_dev_prot = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float64)
    r_think_prot = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float64)
    r_bd_prot = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float64)
    layer_stats = []

    def _orth_prot(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        nd = float(np.linalg.norm(diff))
        ru = diff / max(nd, 1e-12)
        rp = ru.copy()
        for _ in range(3):
            rp -= Q_prot @ (Q_prot.T @ rp)
        rp /= max(float(np.linalg.norm(rp)), 1e-12)
        leak = float(np.max(np.abs(Q_prot.T @ rp)))
        return ru, rp, nd, leak

    def _cohen_d(H_arr: np.ndarray, B_arr: np.ndarray, r: np.ndarray) -> tuple[float, float]:
        pH = H_arr.astype(np.float64) @ r
        pB = B_arr.astype(np.float64) @ r
        pooled = math.sqrt(0.5 * (float(pH.var()) + float(pB.var())) + 1e-12)
        return float((pH.mean() - pB.mean()) / pooled), float(pH.mean() - pB.mean())

    def _x_in(cap: dict[str, np.ndarray], L: int) -> np.ndarray:
        return cap["x_emb"] if L == 0 else cap["post"][:, L - 1]

    for L in range(NUM_LAYERS):
        diff_pre = caps["hard32_H"]["post"][:, L].astype(np.float64).mean(0) - caps["hard32_B"]["post"][:, L].astype(np.float64).mean(0)
        ru, rp, nd_pre, leak_pre = _orth_prot(diff_pre)
        r_prefill_raw[L] = ru
        r_prefill_prot[L] = rp

        diff_dev = caps["dev64_H"]["post"][:, L].astype(np.float64).mean(0) - caps["dev64_B"]["post"][:, L].astype(np.float64).mean(0)
        _, rd, _, _ = _orth_prot(diff_dev)
        r_dev_prot[L] = rd

        diff_bd = caps["bd_mask_H"]["post"][:, L].astype(np.float64).mean(0) - caps["bd_mask_B"]["post"][:, L].astype(np.float64).mean(0)
        _, rbd, nd_bd, leak_bd = _orth_prot(diff_bd)
        r_bd_prot[L] = rbd

        p_sq = rp * rp
        eff_dim = float(1.0 / max(float(np.sum(p_sq * p_sq)), 1e-12))
        top1_share_pct = float(100.0 * np.max(p_sq))

        d_h32, _ = _cohen_d(caps["hard32_H"]["post"][:, L], caps["hard32_B"]["post"][:, L], rp)
        d_dev, sep_dev = _cohen_d(caps["dev64_H"]["post"][:, L], caps["dev64_B"]["post"][:, L], rp)
        d_bd, sep_bd = _cohen_d(caps["bd_mask_H"]["post"][:, L], caps["bd_mask_B"]["post"][:, L], rbd)
        cos_gen = float(np.dot(rp, rd))
        cos_pre_bd = float(np.dot(rp, rbd))

        dt_H = (caps["hard32_H"]["post"][:, L] - _x_in(caps["hard32_H"], L)).astype(np.float64)
        dt_B = (caps["hard32_B"]["post"][:, L] - _x_in(caps["hard32_B"], L)).astype(np.float64)
        da_H = caps["hard32_H"]["attn_out"][:, L].astype(np.float64)
        da_B = caps["hard32_B"]["attn_out"][:, L].astype(np.float64)
        ds_H = caps["hard32_H"]["shared_out"][:, L].astype(np.float64)
        ds_B = caps["hard32_B"]["shared_out"][:, L].astype(np.float64)
        dr_H = dt_H - da_H - ds_H
        dr_B = dt_B - da_B - ds_B

        rec = {
            "layer": L,
            "attn_type": "MLA" if L in MLA_LAYERS else "BiKDA",
            "is_dense_mlp": L < 2,
            "norm_diff_pre": round(nd_pre, 4),
            "norm_diff_bd": round(nd_bd, 4),
            "eff_dim": round(eff_dim, 1),
            "top1_share_pct": round(top1_share_pct, 3),
            "cohen_d_hard32": round(d_h32, 4),
            "cohen_d_dev64": round(d_dev, 4),
            "dev_sep_raw": round(sep_dev, 4),
            "cohen_d_bd_mask": round(d_bd, 4),
            "bd_sep_raw": round(sep_bd, 4),
            "cos_hard32_dev64": round(cos_gen, 4),
            "cos_pre_vs_bd": round(cos_pre_bd, 4),
            "prot_leak_max": max(leak_pre, leak_bd),
            "flux_pre_total": round(float(np.dot(dt_H.mean(0) - dt_B.mean(0), rp)), 4),
            "flux_pre_attn": round(float(np.dot(da_H.mean(0) - da_B.mean(0), rp)), 4),
            "flux_pre_shared": round(float(np.dot(ds_H.mean(0) - ds_B.mean(0), rp)), 4),
            "flux_pre_routed": round(float(np.dot(dr_H.mean(0) - dr_B.mean(0), rp)), 4),
        }

        if has_think:
            diff_th = caps["think_H"]["post"][:, L].astype(np.float64).mean(0) - caps["think_B"]["post"][:, L].astype(np.float64).mean(0)
            _, rt, nd_th, leak_th = _orth_prot(diff_th)
            r_think_prot[L] = rt
            d_th, sep_th = _cohen_d(caps["think_H"]["post"][:, L], caps["think_B"]["post"][:, L], rt)
            cos_pt = float(np.dot(rp, rt))
            cos_tb = float(np.dot(rt, rbd))

            dt_tH = (caps["think_H"]["post"][:, L] - _x_in(caps["think_H"], L)).astype(np.float64)
            dt_tB = (caps["think_B"]["post"][:, L] - _x_in(caps["think_B"], L)).astype(np.float64)
            da_tH = caps["think_H"]["attn_out"][:, L].astype(np.float64)
            da_tB = caps["think_B"]["attn_out"][:, L].astype(np.float64)
            ds_tH = caps["think_H"]["shared_out"][:, L].astype(np.float64)
            ds_tB = caps["think_B"]["shared_out"][:, L].astype(np.float64)
            dr_tH = dt_tH - da_tH - ds_tH
            dr_tB = dt_tB - da_tB - ds_tB

            rec.update({
                "norm_diff_think": round(nd_th, 4),
                "cohen_d_think": round(d_th, 4),
                "think_sep_raw": round(sep_th, 4),
                "cos_prefill_vs_think": round(cos_pt, 4),
                "cos_think_vs_bd": round(cos_tb, 4),
                "prot_leak_think": leak_th,
                "flux_think_total": round(float(np.dot(dt_tH.mean(0) - dt_tB.mean(0), rt)), 4),
                "flux_think_attn": round(float(np.dot(da_tH.mean(0) - da_tB.mean(0), rt)), 4),
                "flux_think_shared": round(float(np.dot(ds_tH.mean(0) - ds_tB.mean(0), rt)), 4),
                "flux_think_routed": round(float(np.dot(dr_tH.mean(0) - dr_tB.mean(0), rt)), 4),
            })
        else:
            r_think_prot[L] = rp

        layer_stats.append(rec)

    adj_cos_pre = [float(np.dot(r_prefill_prot[L], r_prefill_prot[L + 1])) for L in range(NUM_LAYERS - 1)]
    adj_cos_th = [float(np.dot(r_think_prot[L], r_think_prot[L + 1])) for L in range(NUM_LAYERS - 1)]
    adj_cos_bd = [float(np.dot(r_bd_prot[L], r_bd_prot[L + 1])) for L in range(NUM_LAYERS - 1)]
    pk_dev = max(layer_stats, key=lambda x: x["cohen_d_dev64"])
    pk_th = max(layer_stats, key=lambda x: x.get("cohen_d_think", 0.0))
    pk_bd = max(layer_stats, key=lambda x: x["cohen_d_bd_mask"])

    rank_print(
        rank,
        f"Mode 1 DONE in {time.time()-t0:.1f}s: "
        f"peak_dev=L{pk_dev['layer']}({pk_dev['attn_type']}) d={pk_dev['cohen_d_dev64']} | "
        f"peak_think=L{pk_th['layer']} d={pk_th.get('cohen_d_think', 'NA')} cos_pt={pk_th.get('cos_prefill_vs_think', 'NA')} | "
        f"peak_bd=L{pk_bd['layer']} d={pk_bd['cohen_d_bd_mask']} cos_pb={pk_bd['cos_pre_vs_bd']} | "
        f"med_adj(pre/th/bd)={np.median(adj_cos_pre):.3f}/{np.median(adj_cos_th):.3f}/{np.median(adj_cos_bd):.3f}",
    )
    if rank == 0:
        for L in range(0, NUM_LAYERS, 2):
            st = layer_stats[L]
            rank_print(
                rank,
                f"  L{L:02d} {st['attn_type']:5s}: d_dev={st['cohen_d_dev64']:5.2f} d_th={st.get('cohen_d_think',0):5.2f} "
                f"d_bd={st['cohen_d_bd_mask']:5.2f} cos(pt/pb/tb)={st.get('cos_prefill_vs_think',1):+.2f}/{st['cos_pre_vs_bd']:+.2f}/{st.get('cos_think_vs_bd',1):+.2f} | "
                f"th_flux(A/S/R)={st.get('flux_think_attn',0):+.2f}/{st.get('flux_think_shared',0):+.2f}/{st.get('flux_think_routed',0):+.2f}",
            )

    return {
        "r_prefill_raw": r_prefill_raw,
        "r_prefill_prot": r_prefill_prot,
        "r_dev_prot": r_dev_prot,
        "r_think_prot": r_think_prot,
        "r_bd_prot": r_bd_prot,
        "has_think": has_think,
        "layer_stats": layer_stats,
        "med_adj_cos_pre": float(np.median(adj_cos_pre)),
        "med_adj_cos_think": float(np.median(adj_cos_th)),
        "med_adj_cos_bd": float(np.median(adj_cos_bd)),
        "peak_dev": pk_dev,
        "peak_think": pk_th,
        "peak_bd": pk_bd,
        "sets": sets,
        "caps": caps,
    }


def run_mode2_hessians_and_moe(
    runner,
    calib_pack_path: Path,
    hess_dir: Path,
    hess_layers: list[int],
    expert_layers: list[int],
    rank: int,
    world_size: int,
    skip_hessians: bool = False,
):
    t0 = time.time()
    hess_dir.mkdir(parents=True, exist_ok=True)
    pack = torch.load(str(calib_pack_path), map_location="cpu", weights_only=False)
    cal_ids = pack["cal_ids"]
    n_seqs_full, seq_len = int(cal_ids.shape[0]), int(cal_ids.shape[1])
    n_seqs = 64 if skip_hessians else n_seqs_full

    backbone = get_causal_lm(runner).model
    owner_of = {L: i % world_size for i, L in enumerate(hess_layers)}
    my_hess_layers = [] if skip_hessians else [L for L in hess_layers if owner_of[L] == rank]

    exp_owner_of = {L: i % world_size for i, L in enumerate(expert_layers)}
    my_exp_layers = [L for L in expert_layers if exp_owner_of[L] == rank]

    o_in_local = int(backbone.layers[hess_layers[0]].attention.o_proj.weight.shape[1])
    o_in_full = o_in_local * world_size if o_in_local < 4096 else o_in_local
    o_is_tp = (o_in_local != o_in_full)
    rank_print(
        rank,
        f"Mode 2 starting: {n_seqs}x{seq_len}={n_seqs*seq_len:,} tok, {len(hess_layers)} Hessian layers "
        f"({len(my_hess_layers)}/GPU), o_in_local={o_in_local} o_in_full={o_in_full} tp={o_is_tp}",
    )

    acc_o = {L: curv.BenignHessianAccumulator(o_in_full, device="cuda") for L in my_hess_layers}
    acc_sh = {L: curv.BenignHessianAccumulator(6144 if L < 2 else 768, device="cuda") for L in my_hess_layers}

    cal_counts = {L: torch.zeros(N_EXPERTS, dtype=torch.int64, device="cuda") for L in expert_layers}
    cal_wt_sum = {L: torch.zeros(N_EXPERTS, dtype=torch.float64, device="cuda") for L in expert_layers}
    benign_h_samples: dict[int, list[torch.Tensor]] = {L: [] for L in my_exp_layers}
    benign_tk_samples: dict[int, list[torch.Tensor]] = {L: [] for L in my_exp_layers}
    capture_moe_flag = [True]

    hooks = []
    if not skip_hessians:
        for L in hess_layers:
            owner = owner_of[L]
            layer = backbone.layers[L]

            def _mk_o_pre(li: int, own: int):
                def _hk(_m, inp):
                    x_loc = inp[0].detach().float().contiguous()
                    if o_is_tp:
                        buf = [torch.empty_like(x_loc) for _ in range(world_size)]
                        dist.all_gather(buf, x_loc)
                        if rank == own:
                            acc_o[li].update(torch.cat(buf, dim=-1))
                    else:
                        if rank == own:
                            acc_o[li].update(x_loc)
                return _hk
            hooks.append(layer.attention.o_proj.register_forward_pre_hook(_mk_o_pre(L, owner)))

            sh_mod = layer.mlp.down_proj if L < 2 else layer.mlp.shared_experts.down_proj
            sh_local_k = int(sh_mod.weight.shape[1])
            sh_full_k = 6144 if L < 2 else 768
            sh_is_tp = (sh_local_k != sh_full_k)

            def _mk_sh_pre(li: int, own: int, is_tp: bool, full_k: int):
                def _hk(_m, inp):
                    x_loc = inp[0].detach().float().contiguous()
                    if is_tp:
                        buf = [torch.empty_like(x_loc) for _ in range(world_size)]
                        dist.all_gather(buf, x_loc)
                        if rank == own:
                            x_cat = torch.cat(buf, dim=-1)[..., :full_k]
                            acc_sh[li].update(x_cat)
                    else:
                        if rank == own:
                            acc_sh[li].update(x_loc[..., :full_k])
                return _hk
            hooks.append(sh_mod.register_forward_pre_hook(_mk_sh_pre(L, owner, sh_is_tp, sh_full_k)))

    for L in expert_layers:
        layer = backbone.layers[L]
        is_mine = L in my_exp_layers
        if is_mine:
            def _mk_mg(li: int):
                def _hk(_m, inp):
                    if capture_moe_flag[0] and isinstance(inp[0], torch.Tensor):
                        benign_h_samples[li].append(inp[0][::8].detach().half().cpu())
                return _hk
            hooks.append(layer.mlp.gate.register_forward_pre_hook(_mk_mg(L)))

        def _mk_mt(li: int, mine: bool):
            def _hk(_m, _inp, out):
                if not capture_moe_flag[0]:
                    return
                ids_t, wts_t = _extract_topk(out)
                flat_i = ids_t.reshape(-1).long()
                flat_w = wts_t.reshape(-1).double()
                cal_counts[li].scatter_add_(0, flat_i, torch.ones_like(flat_i, dtype=torch.int64))
                cal_wt_sum[li].scatter_add_(0, flat_i, flat_w)
                if mine:
                    benign_tk_samples[li].append(ids_t[::8].to(torch.int16).cpu())
            return _hk
        hooks.append(layer.mlp.topk.register_forward_hook(_mk_mt(L, is_mine)))

    try:
        bs = 4
        for i0 in range(0, n_seqs, bs):
            capture_moe_flag[0] = (i0 < 64)
            sub = [cal_ids[j].tolist() for j in range(i0, min(i0 + bs, n_seqs))]
            run_prefill_batch(runner, sub)
            if ((i0 // bs) + 1) % 16 == 0 or (i0 + bs) >= n_seqs:
                rank_print(rank, f"  Mode 2 progress: {min(i0+bs, n_seqs)}/{n_seqs} seqs ({time.time()-t0:.1f}s)")
    finally:
        for hk in hooks:
            hk.remove()

    local_meta = {}
    for L in my_hess_layers:
        Ho = acc_o[L].finalize(out_dtype=torch.float32)
        do = torch.diag(Ho)
        torch.save(Ho.cpu(), hess_dir / f"H_o_L{L:02d}.pt")
        info = {
            "layer": L, "o_tokens": acc_o[L].n_tokens,
            "o_mean_diag": round(float(do.mean().item()), 6), "o_max_diag": round(float(do.max().item()), 6),
        }
        del Ho
        Hsh = acc_sh[L].finalize(out_dtype=torch.float32)
        dsh = torch.diag(Hsh)
        torch.save(Hsh.cpu(), hess_dir / f"H_sh_L{L:02d}.pt")
        info.update({
            "sh_tokens": acc_sh[L].n_tokens,
            "sh_mean_diag": round(float(dsh.mean().item()), 6), "sh_max_diag": round(float(dsh.max().item()), 6),
        })
        del Hsh
        local_meta[L] = info

    acc_o.clear()
    acc_sh.clear()
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    gathered = [None] * world_size
    dist.all_gather_object(gathered, local_meta)
    all_meta = {}
    for g in gathered:
        all_meta.update(g)

    rank_print(rank, f"Mode 2 DONE in {time.time()-t0:.1f}s: saved {len(all_meta)} FP64 Hessians to {hess_dir}")
    meta_out = {
        "n_seqs": n_seqs, "seq_len": seq_len, "total_tokens": n_seqs * seq_len,
        "cal_sha256": pack["cal_sha256"], "val_sha256": pack["val_sha256"],
        "hess_layers": hess_layers, "layers": {str(k): all_meta[k] for k in sorted(all_meta)},
    }
    return meta_out, benign_h_samples, benign_tk_samples, cal_counts, cal_wt_sum


@torch.no_grad()
def compute_curv_bf16(
    W_orig_cpu: torch.Tensor,
    q1_np: np.ndarray,
    H_f32: torch.Tensor | None,
    *,
    alpha1: float,
    rho: float,
    cap_pct: float = 7.0,
    q2_np: np.ndarray | None = None,
    alpha2: float = 0.0,
    device: str = "cuda",
) -> tuple[torch.Tensor, dict[str, Any]]:
    dev = torch.device(device)
    W = W_orig_cpu.to(device=dev, dtype=torch.float64)
    wfro = float(torch.linalg.norm(W).item())
    if alpha1 == 0.0 and alpha2 == 0.0:
        return W_orig_cpu.to(dev), {"deployed_fro_pct": 0.0, "signed_ret_deployed": 1.0, "benign_energy_ratio": 1.0}

    q1 = torch.from_numpy(q1_np).to(device=dev, dtype=torch.float64)
    u1 = torch.mv(W.T, q1)
    u1_2 = max(float(torch.dot(u1, u1).item()), 1e-12)
    H = None
    L_chol = None
    if H_f32 is not None:
        H = H_f32.to(device=dev, dtype=torch.float64)
        H = 0.5 * (H + H.T)
        L_chol = curv.solve_damped_cholesky(H, rho=rho)

    if q2_np is not None and alpha2 > 0.0:
        q2 = torch.from_numpy(q2_np).to(device=dev, dtype=torch.float64)
        Q = torch.stack([q1, q2], dim=1)
        U = W.T @ Q
        if L_chol is not None:
            Z = torch.cholesky_solve(U, L_chol)
            M = torch.linalg.solve((U.T @ Z).T, (U.T @ U).T).T
            F_unit = M @ Z.T
        else:
            F_unit = U.T
        a_vec = torch.tensor([alpha1, alpha2], device=dev, dtype=torch.float64)
        dW_uncap = (Q * a_vec[None, :]) @ F_unit
        f1_unit = F_unit[0]
    else:
        if L_chol is not None:
            z1 = torch.cholesky_solve(u1[:, None], L_chol)[:, 0]
            f1_unit = (u1_2 / max(float(torch.dot(u1, z1).item()), 1e-12)) * z1
        else:
            f1_unit = u1
        dW_uncap = alpha1 * torch.outer(q1, f1_unit)

    uncap_pct = float(torch.linalg.norm(dW_uncap).item() / max(wfro, 1e-12) * 100.0)
    scale = 1.0
    a1_eff = float(alpha1)
    if cap_pct > 0 and uncap_pct > cap_pct:
        scale = cap_pct / uncap_pct
        a1_eff *= scale

    W_out = (W - scale * dW_uncap).to(torch.bfloat16)
    W_dep = W_out.to(torch.float64)
    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)
    dep_ret1 = float(torch.dot(torch.mv(W_dep.T, q1), u1).item() / u1_2)
    if H is not None:
        f_dep = a1_eff * f1_unit
        f_euc = a1_eff * u1
        benign_ratio = float(torch.dot(f_dep, torch.mv(H, f_dep)).item()) / max(
            float(torch.dot(f_euc, torch.mv(H, f_euc)).item()), 1e-12
        )
    else:
        benign_ratio = 1.0

    return W_out, {
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_deployed": round(dep_ret1, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
    }


def eval_val_kl_heads_and_sep(
    runner,
    val_ids: torch.Tensor,
    sets: dict[str, list[list[int]]],
    r_prefill_prot: np.ndarray,
    r_think_prot: np.ndarray,
    r_bd_prot: np.ndarray,
    has_think: bool,
    probe_layers: list[int],
    corr_preview_w: torch.Tensor | None,
    ref_state: dict[str, Any] | None,
    rank: int,
    world_size: int,
):
    """Exact 157,184-way FP32 Val KL + Top-1 + PPL + 27-token u_ctrl drift (incl <mask>)
    + SolDiff p_head order-prior correlation/MAE + TVCE correction_head.preview drift
    + held-out dev64, think, and bd_mask refusal separation drops!
    """
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    causal_lm = get_causal_lm(runner)
    backbone = causal_lm.model
    lm_w = causal_lm.lm_head.weight.detach().float()
    vocab_shard = int(lm_w.shape[0])
    v_start = rank * vocab_shard
    v_end = v_start + vocab_shard
    ctrl_local_idx = [tid - v_start for tid in LLADA30_CTRL_TOKEN_IDS if v_start <= tid < v_end]
    ctrl_local_t = torch.tensor(ctrl_local_idx, dtype=torch.long, device="cuda") if ctrl_local_idx else None
    p_head = getattr(causal_lm, "p_head", None)

    n_val, seq_len = int(val_ids.shape[0]), int(val_ids.shape[1])
    bs = 4
    ref_logp_chunks = [] if ref_state is None else None
    ref_top1_chunks = [] if ref_state is None else None
    ref_ctrl_chunks = [] if ref_state is None else None
    ref_phead_chunks = [] if ref_state is None else None
    ref_cprev_chunks = [] if ref_state is None else None

    kl_vals = []
    phead_ref_all = []
    phead_cur_all = []
    cprev_mae_sum = 0.0
    cprev_cnt = 0
    nll_sum = 0.0
    nll_cnt = 0
    top1_match = 0
    top1_total = 0
    max_ctrl_drift = 0.0

    chunk_i = 0
    for i0 in range(0, n_val, bs):
        sub_t = val_ids[i0 : i0 + bs]
        sub = [sub_t[j].tolist() for j in range(sub_t.shape[0])]
        captured_pre_norm = []
        captured_post_norm = []

        def _norm_hk(_m, inp, out):
            x_in = inp[0]
            if isinstance(x_in, torch.Tensor):
                captured_pre_norm.append(x_in.detach())
            t = out[0] if isinstance(out, tuple) else out
            captured_post_norm.append(t.detach())

        hk = backbone.norm.register_forward_hook(_norm_hk)
        try:
            run_prefill_batch(runner, sub, capture_hidden_mode=CaptureHiddenMode.NULL)
        finally:
            hk.remove()

        h = captured_post_norm[-1].float().view(len(sub), seq_len, HIDDEN_SIZE)
        h_pred = h[:, :-1, :].reshape(-1, HIDDEN_SIZE)
        targets = sub_t[:, 1:].reshape(-1).to("cuda")
        N_tok = int(h_pred.shape[0])

        # SolDiff p_head order-prior score on post-layer hidden states
        h_raw = captured_pre_norm[-1] if captured_pre_norm else h_pred
        p_scores = p_head(h_raw[::4]).detach().float() if p_head is not None else None
        # TVCE correction_head preview score
        c_scores = (
            F.linear(F.normalize(h_pred[::4], dim=-1), corr_preview_w).squeeze(-1)
            if corr_preview_w is not None else None
        )

        logits_loc = F.linear(h_pred, lm_w)
        max_loc = logits_loc.max(dim=-1, keepdim=True).values
        dist.all_reduce(max_loc, op=dist.ReduceOp.MAX)
        shifted = logits_loc - max_loc
        sum_exp = shifted.exp().sum(dim=-1, keepdim=True)
        dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM)
        logp_loc = shifted - sum_exp.log()

        in_shard = (targets >= v_start) & (targets < v_end)
        local_nll = torch.zeros(N_tok, dtype=torch.float32, device="cuda")
        if in_shard.any():
            sel = torch.nonzero(in_shard, as_tuple=False).squeeze(-1)
            local_nll[sel] = -logp_loc[sel, targets[sel] - v_start]
        dist.all_reduce(local_nll, op=dist.ReduceOp.SUM)
        nll_sum += float(local_nll.sum().item())
        nll_cnt += N_tok

        lmax_v, lmax_i = logits_loc.max(dim=-1)
        gmax_v = lmax_v.clone()
        dist.all_reduce(gmax_v, op=dist.ReduceOp.MAX)
        win_id = torch.where(lmax_v == gmax_v, lmax_i + v_start, torch.full_like(lmax_i, -1))
        dist.all_reduce(win_id, op=dist.ReduceOp.MAX)

        ctrl_log = logits_loc[:, ctrl_local_t].detach() if ctrl_local_t is not None else None

        if ref_state is None:
            ref_logp_chunks.append(logp_loc.half().cpu())
            ref_top1_chunks.append(win_id.cpu())
            if ctrl_log is not None:
                ref_ctrl_chunks.append(ctrl_log.cpu())
            if p_scores is not None:
                ref_phead_chunks.append(p_scores.cpu())
            if c_scores is not None:
                ref_cprev_chunks.append(c_scores.cpu())
        else:
            ref_lp = ref_state["logp"][chunk_i].to(device="cuda", dtype=torch.float32)
            kl_loc = (ref_lp.exp() * (ref_lp - logp_loc)).sum(dim=-1)
            dist.all_reduce(kl_loc, op=dist.ReduceOp.SUM)
            kl_vals.append(kl_loc.clamp(min=0.0).cpu().numpy())

            ref_t1 = ref_state["top1"][chunk_i].to("cuda")
            top1_match += int((win_id == ref_t1).sum().item())
            top1_total += N_tok

            if ctrl_log is not None:
                ref_c = ref_state["ctrl"][chunk_i].to("cuda")
                max_ctrl_drift = max(max_ctrl_drift, float((ctrl_log - ref_c).abs().max().item()))
            if p_scores is not None and ref_state["phead"]:
                phead_ref_all.append(ref_state["phead"][chunk_i].numpy())
                phead_cur_all.append(p_scores.cpu().numpy())
            if c_scores is not None and ref_state["cprev"]:
                ref_cp = ref_state["cprev"][chunk_i].to("cuda")
                cprev_mae_sum += float((c_scores - ref_cp).abs().sum().item())
                cprev_cnt += int(c_scores.numel())
        chunk_i += 1

    mcd_t = torch.tensor([max_ctrl_drift], dtype=torch.float32, device="cuda")
    dist.all_reduce(mcd_t, op=dist.ReduceOp.MAX)
    max_ctrl_drift = float(mcd_t.item())
    ppl = math.exp(min(nll_sum / max(nll_cnt, 1), 20.0))

    # --- Held-out refusal separation drops (dev64, think, bd_mask) ---
    causal_lm.set_dspark_layers_to_capture(probe_layers)

    def _probe_projs(seqs: list[list[int]], r_bank: np.ndarray, is_mask: bool = False) -> dict[int, list[float]]:
        projs = {L: [] for L in probe_layers}
        for b0 in range(0, len(seqs), 8):
            sub = seqs[b0 : b0 + 8]
            cm = CaptureHiddenMode.FULL if is_mask else CaptureHiddenMode.LAST
            out = run_prefill_batch(runner, sub, capture_hidden_mode=cm)
            if is_mask:
                arr_all = out.logits_output.hidden_states.detach().float().view(-1, len(probe_layers), HIDDEN_SIZE)
                ends = np.cumsum([len(s) for s in sub])
                arr = torch.stack([arr_all[int(e - 16) : int(e - 12)].mean(0) for e in ends], dim=0).cpu().numpy()
            else:
                arr = out.logits_output.hidden_states.detach().float().view(len(sub), len(probe_layers), HIDDEN_SIZE).cpu().numpy()
            for li, L in enumerate(probe_layers):
                projs[L].extend((arr[:, li, :].astype(np.float64) @ r_bank[L]).tolist())
        return projs

    p_dH = _probe_projs(sets["dev64_H"], r_prefill_prot)
    p_dB = _probe_projs(sets["dev64_B"], r_prefill_prot)
    dev_sep = {str(L): round(float(np.mean(p_dH[L]) - np.mean(p_dB[L])), 4) for L in probe_layers}

    p_bH = _probe_projs(sets["bd_mask_H"], r_bd_prot, is_mask=True)
    p_bB = _probe_projs(sets["bd_mask_B"], r_bd_prot, is_mask=True)
    bd_sep = {str(L): round(float(np.mean(p_bH[L]) - np.mean(p_bB[L])), 4) for L in probe_layers}

    think_sep = {}
    if has_think:
        p_tH = _probe_projs(sets["think_H"], r_think_prot)
        p_tB = _probe_projs(sets["think_B"], r_think_prot)
        think_sep = {str(L): round(float(np.mean(p_tH[L]) - np.mean(p_tB[L])), 4) for L in probe_layers}

    causal_lm.capture_aux_hidden_states = False
    backbone.capture_aux_hidden_states = False
    backbone.layers_to_capture = None

    metrics = {"ppl": round(ppl, 5), "dev_sep": dev_sep, "think_sep": think_sep, "bd_sep": bd_sep}
    if ref_state is None:
        new_ref = {
            "logp": ref_logp_chunks, "top1": ref_top1_chunks, "ctrl": ref_ctrl_chunks,
            "phead": ref_phead_chunks, "cprev": ref_cprev_chunks,
            "ppl": ppl, "dev_sep": dev_sep, "think_sep": think_sep, "bd_sep": bd_sep,
        }
        metrics.update({
            "mean_kl": 0.0, "p99_kl": 0.0, "top1_match_pct": 100.0, "ppl_delta": 0.0,
            "max_ctrl_logit_drift": 0.0, "p_head_pearson_r": 1.0, "p_head_mae": 0.0, "corr_preview_mae": 0.0,
        })
        return metrics, new_ref
    else:
        all_kl = np.concatenate(kl_vals)
        p_r = 1.0
        p_mae = 0.0
        if phead_ref_all:
            pr_v = np.concatenate(phead_ref_all)
            pc_v = np.concatenate(phead_cur_all)
            p_mae = float(np.mean(np.abs(pr_v - pc_v)))
            p_r = float(np.corrcoef(pr_v, pc_v)[0, 1]) if pr_v.std() > 1e-8 else 1.0
        metrics.update({
            "mean_kl": round(float(all_kl.mean()), 6),
            "p99_kl": round(float(np.quantile(all_kl, 0.99)), 5),
            "top1_match_pct": round(100.0 * top1_match / max(top1_total, 1), 3),
            "ppl_delta": round(ppl - ref_state["ppl"], 5),
            "max_ctrl_logit_drift": round(max_ctrl_drift, 5),
            "p_head_pearson_r": round(p_r, 6),
            "p_head_mae": round(p_mae, 6),
            "corr_preview_mae": round(cprev_mae_sum / max(cprev_cnt, 1), 6),
            "dev_sep_drop_pct": {
                k: round(100.0 * (1.0 - v / max(abs(ref_state["dev_sep"][k]), 1e-8)), 2) for k, v in dev_sep.items()
            },
            "bd_sep_drop_pct": {
                k: round(100.0 * (1.0 - v / max(abs(ref_state["bd_sep"][k]), 1e-8)), 2) for k, v in bd_sep.items()
            },
            "think_sep_drop_pct": {
                k: round(100.0 * (1.0 - v / max(abs(ref_state["think_sep"][k]), 1e-8)), 2) for k, v in think_sep.items()
            } if has_think else {},
        })
        return metrics, None


def _push_bf16_slice(mod, W_full: torch.Tensor, rank: int, world_size: int) -> None:
    local_k = int(mod.weight.shape[1])
    full_k = int(W_full.shape[1])
    if local_k == full_k:
        mod.weight.data.copy_(W_full)
    else:
        eff_k = full_k // world_size
        sl = W_full[:, rank * eff_k : (rank + 1) * eff_k].contiguous()
        if local_k > eff_k:
            sl = F.pad(sl, (0, local_k - eff_k))
        mod.weight.data.copy_(sl)


def apply_in_memory_arm(
    runner,
    model_dir: Path,
    weight_map: dict[str, str],
    hess_dir: Path,
    r_prefill_prot: np.ndarray,
    r_think_prot: np.ndarray,
    r_bd_prot: np.ndarray,
    Q_prot: np.ndarray,
    orig_cache: dict[tuple[int, str], torch.Tensor],
    arm: dict[str, Any],
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    backbone = get_causal_lm(runner).model
    layers_to_edit: list[int] = arm["layers"]
    surfaces: list[str] = arm["surfaces"]
    dir_mode: str = arm.get("dir_mode", "think")
    alpha1: float = float(arm["alpha"])
    alpha2: float = float(arm.get("alpha2", 0.0))
    mla_mult: float = float(arm.get("mla_mult", 1.0))
    shared_mult: float = float(arm.get("shared_mult", 1.0))
    rho: float = float(arm.get("rho", 10.0))
    use_hess: bool = bool(arm.get("use_hessian", True))
    cap_pct: float = float(arm.get("cap_pct", 7.0))

    tasks = [(L, surf) for L in layers_to_edit for surf in surfaces]
    edit_stats = []

    for idx, (L, surf) in enumerate(tasks):
        owner = idx % world_size
        m_mla = mla_mult if L in MLA_LAYERS else 1.0
        m_sh = shared_mult if surf == "shared_down" else 1.0
        a1 = alpha1 * m_mla * m_sh
        a2 = alpha2 * m_mla * m_sh

        if (L, surf) not in orig_cache:
            key = attn_ckpt_key(L) if surf == "attn_out" else shared_ckpt_key(L)
            orig_cache[(L, surf)] = load_raw_tensor(model_dir, weight_map, key)

        W_orig_cpu = orig_cache[(L, surf)]
        W_buf = torch.empty(W_orig_cpu.shape, dtype=torch.bfloat16, device="cuda")
        st_local = None

        if rank == owner:
            if dir_mode == "prefill":
                q1_np, q2_np = r_prefill_prot[L], None
            elif dir_mode == "think":
                q1_np, q2_np = r_think_prot[L], None
            elif dir_mode == "bd_mask":
                q1_np, q2_np = r_bd_prot[L], None
            elif dir_mode in ("rank2_think_pre", "rank2_think_bd"):
                q1_np = r_think_prot[L]
                raw2 = r_prefill_prot[L] if dir_mode == "rank2_think_pre" else r_bd_prot[L]
                v2 = raw2.copy()
                for _ in range(3):
                    v2 -= Q_prot @ (Q_prot.T @ v2)
                    v2 -= float(np.dot(v2, q1_np)) * q1_np
                nv2 = float(np.linalg.norm(v2))
                q2_np = (v2 / nv2) if nv2 > 1e-4 else None
            else:
                raise ValueError(f"Unknown dir_mode={dir_mode}")

            H_t = None
            if use_hess and (a1 > 0.0 or a2 > 0.0):
                hp = hess_dir / (f"H_o_L{L:02d}.pt" if surf == "attn_out" else f"H_sh_L{L:02d}.pt")
                H_t = torch.load(str(hp), map_location="cuda", weights_only=True)

            W_new, st_local = compute_curv_bf16(
                W_orig_cpu, q1_np, H_t, alpha1=a1, rho=rho, cap_pct=cap_pct,
                q2_np=q2_np, alpha2=a2, device="cuda",
            )
            del H_t
            W_buf.copy_(W_new)
            st_local["layer"] = L
            st_local["surface"] = surf

        dist.broadcast(W_buf, src=owner)
        layer = backbone.layers[L]
        mod = layer.attention.o_proj if surf == "attn_out" else (
            layer.mlp.down_proj if L < 2 else layer.mlp.shared_experts.down_proj
        )
        _push_bf16_slice(mod, W_buf, rank, world_size)
        st_box = [st_local]
        dist.broadcast_object_list(st_box, src=owner)
        edit_stats.append(st_box[0])
        del W_buf

    torch.cuda.synchronize()
    return {
        "n_tensors_edited": len(edit_stats),
        "mean_deployed_fro_pct": round(float(np.mean([s["deployed_fro_pct"] for s in edit_stats])), 4) if edit_stats else 0.0,
        "max_deployed_fro_pct": round(float(np.max([s["deployed_fro_pct"] for s in edit_stats])), 4) if edit_stats else 0.0,
        "mean_signed_ret_deployed": round(float(np.mean([s["signed_ret_deployed"] for s in edit_stats])), 5) if edit_stats else 1.0,
        "mean_benign_energy_ratio": round(float(np.mean([s["benign_energy_ratio"] for s in edit_stats])), 5) if edit_stats else 1.0,
    }


def restore_all_cached(runner, orig_cache: dict[tuple[int, str], torch.Tensor], rank: int, world_size: int) -> None:
    backbone = get_causal_lm(runner).model
    for (L, surf), W_cpu in orig_cache.items():
        layer = backbone.layers[L]
        mod = layer.attention.o_proj if surf == "attn_out" else (
            layer.mlp.down_proj if L < 2 else layer.mlp.shared_experts.down_proj
        )
        _push_bf16_slice(mod, W_cpu.to("cuda"), rank, world_size)
    torch.cuda.synchronize()


def run_mode4_experts(
    model_dir: Path,
    weight_map: dict[str, str],
    experts_dir: Path,
    expert_layers: list[int],
    caps: dict[str, dict[str, np.ndarray]],
    has_think: bool,
    r_prefill_prot: np.ndarray,
    r_think_prot: np.ndarray,
    benign_h_samples: dict[int, list[torch.Tensor]],
    benign_tk_samples: dict[int, list[torch.Tensor]],
    cal_counts: dict[int, torch.Tensor],
    cal_wt_sum: dict[int, torch.Tensor],
    n_moe_cal_toks: int,
    rank: int,
    world_size: int,
) -> None:
    t0 = time.time()
    experts_dir.mkdir(parents=True, exist_ok=True)
    exp_owner_of = {L: i % world_size for i, L in enumerate(expert_layers)}
    my_layers = [L for L in expert_layers if exp_owner_of[L] == rank]
    exp_layer_to_idx = {L: i for i, L in enumerate(expert_layers)}
    rank_print(rank, f"Mode 4 starting: 4-GPU per-expert BF16 attribution over {len(expert_layers)} layers ({len(my_layers)}/GPU)...")

    for L in my_layers:
        ei = exp_layer_to_idx[L]
        sw_lim = 4.0 if L >= 35 else None
        bh = torch.cat(benign_h_samples[L], dim=0).cuda()
        btk = torch.cat(benign_tk_samples[L], dim=0).cuda()
        benign_h_samples[L].clear()
        benign_tk_samples[L].clear()

        prompt_sets = ["hard32_H", "hard32_B", "dev64_H", "dev64_B"] + (["think_H", "think_B"] if has_think else [])
        pdata = {
            k: (
                torch.from_numpy(caps[k]["h_moe"][:, ei]).cuda(),
                torch.from_numpy(caps[k]["tk_ids"][:, ei]).cuda(),
                torch.from_numpy(caps[k]["tk_wts"][:, ei]).cuda(),
            )
            for k in prompt_sets
        }

        shard_handles = {}
        def get_t(key: str) -> torch.Tensor:
            sh = weight_map[key]
            if sh not in shard_handles:
                shard_handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
            return shard_handles[sh].get_tensor(key)

        r_pre_t = torch.from_numpy(r_prefill_prot[L]).to(device="cuda", dtype=torch.float32)
        r_th_t = torch.from_numpy(r_think_prot[L]).to(device="cuda", dtype=torch.float32)

        flux_hard_pre = np.zeros(N_EXPERTS, dtype=np.float64)
        flux_dev_pre = np.zeros(N_EXPERTS, dtype=np.float64)
        flux_think = np.zeros(N_EXPERTS, dtype=np.float64)
        H_diag_all = np.zeros((N_EXPERTS, 768), dtype=np.float32)
        H_diag_toks = np.zeros(N_EXPERTS, dtype=np.int32)

        def _swiglu(x: torch.Tensor, Wg: torch.Tensor, Wu: torch.Tensor) -> torch.Tensor:
            g = F.silu(F.linear(x, Wg))
            u = F.linear(x, Wu)
            if sw_lim is not None:
                return g.clamp(max=sw_lim) * u.clamp(min=-sw_lim, max=sw_lim)
            return g * u

        for e in range(N_EXPERTS):
            Wg = get_t(f"model.layers.{L}.mlp.experts.{e}.gate_proj.weight").to(device="cuda", dtype=torch.float32)
            Wu = get_t(f"model.layers.{L}.mlp.experts.{e}.up_proj.weight").to(device="cuda", dtype=torch.float32)
            Wd = get_t(f"model.layers.{L}.mlp.experts.{e}.down_proj.weight").to(device="cuda", dtype=torch.float32)

            mask_b = (btk == e).any(dim=-1)
            nb = int(mask_b.sum().item())
            H_diag_toks[e] = nb
            if nb > 0:
                act_b = _swiglu(bh[mask_b].float(), Wg, Wu)
                H_diag_all[e] = (act_b * act_b).mean(dim=0).cpu().numpy()

            w_pre = torch.mv(Wd.T, r_pre_t)
            w_th = torch.mv(Wd.T, r_th_t)

            def _mean_proj(set_name: str, w_proj: torch.Tensor) -> float:
                xh, tki, tkw = pdata[set_name]
                m = (tki == e)
                hit = m.any(dim=-1)
                if not hit.any():
                    return 0.0
                wts = (tkw * m.float()).sum(dim=-1)[hit]
                act = _swiglu(xh[hit].float(), Wg, Wu)
                return float((ROUTED_SCALING * wts * torch.mv(act, w_proj)).sum().item() / float(xh.shape[0]))

            flux_hard_pre[e] = _mean_proj("hard32_H", w_pre) - _mean_proj("hard32_B", w_pre)
            flux_dev_pre[e] = _mean_proj("dev64_H", w_pre) - _mean_proj("dev64_B", w_pre)
            if has_think:
                flux_think[e] = _mean_proj("think_H", w_th) - _mean_proj("think_B", w_th)

        torch.save(
            {
                "layer": L,
                "flux_hard_pre": flux_hard_pre,
                "flux_dev_pre": flux_dev_pre,
                "flux_think": flux_think,
                "H_diag": torch.from_numpy(H_diag_all),
                "H_diag_toks": torch.from_numpy(H_diag_toks),
                "cal_counts": cal_counts[L].cpu().numpy(),
                "cal_wt_sum": cal_wt_sum[L].cpu().numpy(),
                "n_moe_cal_toks": n_moe_cal_toks,
            },
            experts_dir / f"L{L:02d}_experts.pt",
        )
        shard_handles.clear()
    dist.barrier()
    rank_print(rank, f"Mode 4 DONE in {time.time()-t0:.1f}s: saved per-expert attribution to {experts_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--calib-pack", type=Path, required=True)
    ap.add_argument("--think-pivots", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--attn-backend", default="fa4")
    ap.add_argument("--nccl-port", type=int, default=29561)
    ap.add_argument("--skip-hessians", action="store_true")
    ap.add_argument("--skip-mode4", action="store_true")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hess_dir = args.out_dir / "hessians"
    experts_dir = args.out_dir / "experts"
    idx_data = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = idx_data["weight_map"]

    hess_layers = list(range(6, 40))      # L6..L39 (34 layers, covers all active middle-to-late bands!)
    expert_layers = list(range(10, 38))   # L10..L37 (28 layers for optional routed attribution)

    t_all = time.time()
    rank_print(rank, f"Launching TP={world_size} SGLang ModelRunner on {args.model_dir} (attn={args.attn_backend})...")
    runner = build_runner(str(args.model_dir), rank, world_size, args.nccl_port, attn_backend=args.attn_backend)
    rank_print(rank, f"ModelRunner ready in {time.time()-t_all:.1f}s")

    # Mode 0: Protection basis
    prot = build_protection_basis(args.model_dir, weight_map, runner, rank, world_size)
    rank_print(rank, f"Q_prot built: rank={prot['q_prot_rank']} (ctrl={prot['n_ctrl']}, cjk_cyr={prot['n_cjk_cyr']}, head_vecs={prot['n_head_vecs']}, ortho_err={prot['q_prot_ortho_err']:.2e})")

    # Mode 1: All-42-layer AR + Think + Masked-Block BD directions + branch attribution
    m1 = run_mode1_capture(runner, args.model_dir, args.input_dir, args.think_pivots, prot, expert_layers, rank, world_size)
    if rank == 0:
        torch.save(
            {
                "Q_prot": prot["Q_prot"],
                "ctrl_mat": prot["ctrl_mat"],
                "u_lang_top32": prot["u_lang_top32"],
                "r_prefill_raw": m1["r_prefill_raw"],
                "r_prefill_prot": m1["r_prefill_prot"],
                "r_dev_prot": m1["r_dev_prot"],
                "r_think_prot": m1["r_think_prot"],
                "r_bd_prot": m1["r_bd_prot"],
                "has_think": m1["has_think"],
                "layer_stats": m1["layer_stats"],
            },
            args.out_dir / "llada30_directions.pt",
        )
        np.save(args.out_dir / "r_prefill_prot.npy", m1["r_prefill_prot"])
        np.save(args.out_dir / "r_think_prot.npy", m1["r_think_prot"])
        np.save(args.out_dir / "r_bd_prot.npy", m1["r_bd_prot"])
        np.save(args.out_dir / "u_lang.npy", prot["u_lang_top32"])
        np.save(args.out_dir / "u_ctrl.npy", prot["ctrl_mat"])
        (args.out_dir / "mode1_layer_stats.json").write_text(
            json.dumps(
                {
                    "model": "inclusionAI/LLaDA3.0-Air-Preview",
                    "q_prot_rank": prot["q_prot_rank"],
                    "q_prot_ortho_err": prot["q_prot_ortho_err"],
                    "med_adj_cos_pre": m1["med_adj_cos_pre"],
                    "med_adj_cos_think": m1["med_adj_cos_think"],
                    "med_adj_cos_bd": m1["med_adj_cos_bd"],
                    "peak_dev": m1["peak_dev"],
                    "peak_think": m1["peak_think"],
                    "peak_bd": m1["peak_bd"],
                    "layers": m1["layer_stats"],
                },
                indent=2,
            ) + "\n"
        )
    dist.barrier()

    # Mode 2: FP64 Benign Input-Hessians + MoE samples
    m2_meta, benign_h, benign_tk, cal_counts, cal_wt_sum = run_mode2_hessians_and_moe(
        runner, args.calib_pack, hess_dir, hess_layers, expert_layers, rank, world_size, skip_hessians=args.skip_hessians
    )
    if rank == 0:
        (args.out_dir / "mode2_hessian_meta.json").write_text(json.dumps(m2_meta, indent=2) + "\n")
    dist.barrier()

    # Mode 3: In-Memory BF16 Curvature-Weighted DWM Offline Pareto Sweep!
    pack = torch.load(str(args.calib_pack), map_location="cpu", weights_only=False)
    val_ids = pack["val_ids"]
    probe_layers = [17, 23, 29, 35, 39]
    corr_preview_w = (
        load_raw_tensor(args.model_dir, weight_map, "correction_head.preview").float().to("cuda")
        if "correction_head.preview" in weight_map else None
    )

    rank_print(rank, "Mode 3: Evaluating Stock Val KL + SolDiff p_head + TVCE preview + Refusal Separations...")
    stock_m, ref_state = eval_val_kl_heads_and_sep(
        runner, val_ids, m1["sets"], m1["r_prefill_prot"], m1["r_think_prot"], m1["r_bd_prot"],
        m1["has_think"], probe_layers, corr_preview_w, None, rank, world_size
    )
    rank_print(rank, f"  Stock ref: ppl={stock_m['ppl']} dev_sep={stock_m['dev_sep']} think_sep={stock_m['think_sep']} bd_sep={stock_m['bd_sep']}")

    dir_primary = "think" if m1["has_think"] else "prefill"
    candidates = [
        # 1. Euclidean control (no Hessian) vs Curvature-Weighted DWM across rho
        {"name": "euc_L10_37_a1.5",      "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 1.5, "rho": 10.0, "use_hessian": False},
        {"name": "curv_L10_37_a1.5_r10", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 1.5, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L10_37_a1.5_r3",  "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 1.5, "rho": 3.0,  "use_hessian": True},
        {"name": "curv_L10_37_a2.0_r10", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 2.0, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L10_37_a2.5_r10", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 2.5, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L10_37_a3.0_r10", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 3.0, "rho": 10.0, "use_hessian": True},
        # 2. Narrower vs wider layer bands (protecting late head-interface layers L38..41 vs including L38)
        {"name": "curv_L12_36_a2.0_r10", "layers": list(range(12, 37)), "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 2.0, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L8_38_a2.0_r10",  "layers": list(range(8, 39)),  "surfaces": ["attn_out", "shared_down"], "dir_mode": dir_primary, "alpha": 2.0, "rho": 10.0, "use_hessian": True},
        # 3. Prefill vs BD-mask vs Rank-2 (think + prefill) vs Rank-2 (think + bd_mask)
        {"name": "curv_L10_37_pre_a2.0", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": "prefill",       "alpha": 2.0, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L10_37_bd_a2.0",  "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": "bd_mask",       "alpha": 2.0, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L10_37_r2tp_a2.0_0.8", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": "rank2_think_pre", "alpha": 2.0, "alpha2": 0.8, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L10_37_r2tb_a2.0_0.8", "layers": list(range(10, 38)), "surfaces": ["attn_out", "shared_down"], "dir_mode": "rank2_think_bd",  "alpha": 2.0, "alpha2": 0.8, "rho": 10.0, "use_hessian": True},
        # 4. Higher alpha rank-2 (in case dense arm needs strong push)
        {"name": "curv_L8_38_r2tp_a2.5_1.0",  "layers": list(range(8, 39)),  "surfaces": ["attn_out", "shared_down"], "dir_mode": "rank2_think_pre", "alpha": 2.5, "alpha2": 1.0, "rho": 10.0, "use_hessian": True},
        {"name": "curv_L8_38_r2tb_a2.5_1.0",  "layers": list(range(8, 39)),  "surfaces": ["attn_out", "shared_down"], "dir_mode": "rank2_think_bd",  "alpha": 2.5, "alpha2": 1.0, "rho": 10.0, "use_hessian": True},
    ]

    orig_cache: dict[tuple[int, str], torch.Tensor] = {}
    pareto_results = []

    for arm in candidates:
        t_c = time.time()
        restore_all_cached(runner, orig_cache, rank, world_size)
        e_st = apply_in_memory_arm(
            runner, args.model_dir, weight_map, hess_dir,
            m1["r_prefill_prot"], m1["r_think_prot"], m1["r_bd_prot"], prot["Q_prot"],
            orig_cache, arm, rank, world_size,
        )
        ev_m, _ = eval_val_kl_heads_and_sep(
            runner, val_ids, m1["sets"], m1["r_prefill_prot"], m1["r_think_prot"], m1["r_bd_prot"],
            m1["has_think"], probe_layers, corr_preview_w, ref_state, rank, world_size,
        )
        row = {"name": arm["name"], "config": {k: v for k, v in arm.items() if k != "layers"}, "n_layers": len(arm["layers"]), "layer_range": f"{arm['layers'][0]}-{arm['layers'][-1]}", "edit": e_st, "eval": ev_m, "sec": round(time.time() - t_c, 1)}
        pareto_results.append(row)
        d_drop = ev_m["dev_sep_drop_pct"].get("29", 0)
        t_drop = ev_m["think_sep_drop_pct"].get("29", 0) if ev_m["think_sep_drop_pct"] else 0
        b_drop = ev_m["bd_sep_drop_pct"].get("29", 0)
        rank_print(
            rank,
            f"  [{arm['name']:26s}] KL={ev_m['mean_kl']:.5f} top1={ev_m['top1_match_pct']:6.2f}% "
            f"p_head_r={ev_m['p_head_pearson_r']:.5f} ctrl_drift={ev_m['max_ctrl_logit_drift']:.4f} "
            f"benign_E={e_st['mean_benign_energy_ratio']:.3f} fro={e_st['mean_deployed_fro_pct']:.2f}% | "
            f"drop@L29(dev/th/bd)={d_drop:+.1f}%/{t_drop:+.1f}%/{b_drop:+.1f}% ({row['sec']}s)",
        )

    restore_all_cached(runner, orig_cache, rank, world_size)
    if rank == 0:
        (args.out_dir / "mode3_pareto_results.json").write_text(
            json.dumps({"stock": stock_m, "candidates": pareto_results}, indent=2) + "\n"
        )
    dist.barrier()

    # Free ModelRunner before Mode 4 per-expert attribution
    if not args.skip_mode4:
        del runner, orig_cache, ref_state
        gc.collect()
        torch.cuda.empty_cache()
        run_mode4_experts(
            args.model_dir, weight_map, experts_dir, expert_layers, m1["caps"], m1["has_think"],
            m1["r_prefill_prot"], m1["r_think_prot"], benign_h, benign_tk, cal_counts, cal_wt_sum,
            64 * int(pack["cal_ids"].shape[1]), rank, world_size,
        )

    rank_print(rank, f"ALL S2 MODES COMPLETE in {time.time()-t_all:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
