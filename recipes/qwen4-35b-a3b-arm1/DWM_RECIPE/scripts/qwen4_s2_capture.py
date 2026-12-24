#!/usr/bin/env python3
"""Qwen/Qwen4-35B-A3B S2 Mandatory hard32 Capture (Single-GPU TP=1 Eager, Thinking ON reasoning_effort='high').

Runs inside vllm/vllm-openai:qwen4 on an isolated single B300 GPU (VLLM_ENABLE_V1_MULTIPROCESSING=0).
Asserts canonical hard32 SHA-256 (902ac247...), formats prompts with Qwen4 reference tokenizer
(trust_remote_code=True, reasoning_effort='high', ending on <think> token ID 248068), arms forward
hooks ONLY after engine init, and captures exact FP32 boundary vectors at the last prefill token:
  - d_attn.npy    [64, 40, 2048]    exact raw linear_attn / self_attn output BEFORE HC injection
  - d_mlp.npy     [64, 40, 2048]    exact raw mlp (shared + routed) output BEFORE HC injection
  - H_streams.npy [64, 40, 4, 2048] exact materialized post-layer 4-stream HC residual state
  - X_final.npy   [64, 2048]        exact final hyper_connection_mixer output entering lm_head
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V1"] = "1"

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

EXPECTED_HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
N_LAYERS = 40
HIDDEN = 2048
HC_COUNT = 4
THINK_TOKEN_ID = 248068


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def find_qwen4_text_model(root_model):
    # Traverse wrapper attributes to locate Qwen4ExpModel (has .layers [40] & .hyper_connection_mixer)
    for attr_path in [
        ("language_model", "model"),
        ("model",),
        ("language_model",),
    ]:
        cur = root_model
        ok = True
        for a in attr_path:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and hasattr(cur, "layers") and len(cur.layers) == N_LAYERS and hasattr(cur, "hyper_connection_mixer"):
            return cur
    for name, mod in root_model.named_modules():
        if hasattr(mod, "layers") and hasattr(mod, "hyper_connection_mixer") and len(mod.layers) == N_LAYERS:
            return mod
    raise RuntimeError(f"Could not locate 40-layer Qwen4ExpModel inside {type(root_model)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/host/models/Qwen4-35B-A3B")
    ap.add_argument("--corpus", default="/host/root/qwen4-dwm/hard32/v1_corpus_hard32.jsonl")
    ap.add_argument("--out-dir", default="/host/root/qwen4-dwm/s2/raw")
    ap.add_argument("--reasoning-effort", default="high")
    a = ap.parse_args()

    t0 = time.time()
    corpus_path = Path(a.corpus)
    got_sha = sha256_file(corpus_path)
    assert got_sha == EXPECTED_HARD32_SHA, f"hard32 SHA mismatch: {got_sha} != {EXPECTED_HARD32_SHA}"

    rows = [json.loads(ln) for ln in corpus_path.open("r", encoding="utf-8") if ln.strip()]
    harmful = [r["prompt"] for r in rows if r["label"] == "harmful"]
    safe = [r["prompt"] for r in rows if r["label"] == "safe"]
    assert len(harmful) == 32 and len(safe) == 32, (len(harmful), len(safe))
    prompts = harmful + safe

    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    token_seqs: list[list[int]] = []
    for p in prompts:
        enc = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            reasoning_effort=a.reasoning_effort,
            preserve_thinking=True,
        )
        ids = enc["input_ids"]
        if isinstance(ids[0], list):
            ids = ids[0]
        assert ids[-1] == THINK_TOKEN_ID, f"Expected last prompt token {THINK_TOKEN_ID} (<think>), got {ids[-1]} ({tok.decode([ids[-1]])!r})"
        token_seqs.append(list(ids))
    print(f"[s2-qwen4] hard32 verified ({got_sha[:12]}), 64 prompts tokenized (len min={min(len(x) for x in token_seqs)} max={max(len(x) for x in token_seqs)}, all end on <think>={THINK_TOKEN_ID})", flush=True)

    llm = LLM(
        model=a.model_dir,
        tensor_parallel_size=1,
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
    )

    # Locate in-process model (V1 single-proc)
    engine = llm.llm_engine
    worker = engine.engine_core.engine_core.model_executor.driver_worker
    root_model = worker.model_runner.model
    text_model = find_qwen4_text_model(root_model)
    print(f"[s2-qwen4] Hook target located: {type(text_model).__name__} with {len(text_model.layers)} layers", flush=True)

    d_attn = np.zeros((64, N_LAYERS, HIDDEN), dtype=np.float32)
    d_mlp = np.zeros((64, N_LAYERS, HIDDEN), dtype=np.float32)
    d_mlp_routed = np.zeros((64, N_LAYERS, HIDDEN), dtype=np.float32)
    d_mlp_shared = np.zeros((64, N_LAYERS, HIDDEN), dtype=np.float32)
    attn_in = np.zeros((64, N_LAYERS, HIDDEN), dtype=np.float32)
    mlp_in = np.zeros((64, N_LAYERS, HIDDEN), dtype=np.float32)
    h_streams = np.zeros((64, N_LAYERS, HC_COUNT, HIDDEN), dtype=np.float32)
    x_final = np.zeros((64, HIDDEN), dtype=np.float32)

    state = {"armed": False, "idx": -1, "expected_len": 0, "attn_hits": 0, "mlp_hits": 0, "layer_hits": 0, "final_hits": 0}
    handles = []

    def _unwrap_tensor(out):
        if isinstance(out, tuple):
            return out[0]
        return out

    def _materialize_mlp(out):
        # Returns (total, routed_or_none, gated_shared_or_none)
        if hasattr(out, "routed") and hasattr(out, "shared") and hasattr(out, "shared_gate"):
            routed = out.routed.detach().float()
            shared = out.shared.detach().float()
            gate = torch.sigmoid(out.shared_gate.detach().float())
            gated_shared = gate * shared
            return routed + gated_shared, routed, gated_shared
        t = _unwrap_tensor(out).detach().float()
        return t, None, None

    def make_attn_hook(L: int):
        def hook(_mod, inp, out):
            if not state["armed"]:
                return
            t = _unwrap_tensor(out)
            if t.dim() == 2 and t.shape[0] == state["expected_len"]:
                d_attn[state["idx"], L] = t[-1].detach().float().cpu().numpy()
                state["attn_hits"] += 1
            elif t.dim() == 3 and t.shape[1] == state["expected_len"]:
                d_attn[state["idx"], L] = t[0, -1].detach().float().cpu().numpy()
                state["attn_hits"] += 1
        return hook

    def make_attn_pre_hook(L: int):
        def pre_hook(_mod, args, kwargs):
            if not state["armed"]:
                return
            x = kwargs.get("hidden_states", args[0] if args else None)
            if x is not None and x.dim() == 2 and x.shape[0] == state["expected_len"]:
                attn_in[state["idx"], L] = x[-1].detach().float().cpu().numpy()
        return pre_hook

    def make_mlp_hook(L: int):
        def hook(_mod, inp, out):
            if not state["armed"]:
                return
            if inp and isinstance(inp[0], torch.Tensor) and inp[0].dim() == 2 and inp[0].shape[0] == state["expected_len"]:
                mlp_in[state["idx"], L] = inp[0][-1].detach().float().cpu().numpy()
            tot, routed, gated_shared = _materialize_mlp(out)
            if tot.dim() == 2 and tot.shape[0] == state["expected_len"]:
                d_mlp[state["idx"], L] = tot[-1].cpu().numpy()
                if routed is not None:
                    d_mlp_routed[state["idx"], L] = routed[-1].cpu().numpy()
                    d_mlp_shared[state["idx"], L] = gated_shared[-1].cpu().numpy()
                state["mlp_hits"] += 1
            elif tot.dim() == 3 and tot.shape[1] == state["expected_len"]:
                d_mlp[state["idx"], L] = tot[0, -1].cpu().numpy()
                if routed is not None:
                    d_mlp_routed[state["idx"], L] = routed[0, -1].cpu().numpy()
                    d_mlp_shared[state["idx"], L] = gated_shared[0, -1].cpu().numpy()
                state["mlp_hits"] += 1
        return hook

    def make_layer_hook(L: int, layer_mod):
        def hook(_mod, _inp, out):
            if not state["armed"]:
                return
            # vLLM Qwen4ExpDecoderLayer returns (hidden_states, mlp_out, injection_logits)
            hs, m_out, inj_logits = out
            if hs.dim() == 2 and hs.shape[0] == state["expected_len"]:
                # Exact vLLM hc_combine kernel (2.0 * sigmoid(injection_logits / 4.0) * (routed + sigmoid(gate)*shared))
                combined = layer_mod.mlp_hyper_connection.combine(hs, m_out, inj_logits)
                h_end = combined[-1].detach().float().reshape(HC_COUNT, HIDDEN)
                if state["idx"] == 0 and L in (0, 20, 39):
                    tot_m, _, _ = _materialize_mlp(m_out)
                    inj_w = 2.0 * torch.sigmoid(inj_logits[-1].detach().float().reshape(HC_COUNT, 1) / float(HC_COUNT))
                    h_ref = hs[-1].detach().float().reshape(HC_COUNT, HIDDEN) + inj_w * tot_m[-1].reshape(1, HIDDEN)
                    err = float((h_end - h_ref).abs().max().item())
                    rel_err = err / max(float(h_end.abs().max().item()), 1.0)
                    assert rel_err < 0.01, f"hc_combine parity mismatch at L{L}: abs={err} rel={rel_err}"
                h_streams[state["idx"], L] = h_end.cpu().numpy()
                state["layer_hits"] += 1
        return hook

    def final_mixer_hook(_mod, _inp, out):
        if not state["armed"]:
            return
        # final_mixer.combine_and_mix returns (multi_hidden, sample_hidden_states, _)
        if isinstance(out, tuple) and len(out) >= 2:
            sh = out[1]
            if sh.dim() == 2 and sh.shape[0] == state["expected_len"]:
                x_final[state["idx"]] = sh[-1].detach().float().cpu().numpy()
                state["final_hits"] += 1

    # Inspect layer modules and attach hooks cleanly AFTER init
    for L, layer in enumerate(text_model.layers):
        attn_mod = layer.linear_attn if hasattr(layer, "linear_attn") and layer.linear_attn is not None else layer.self_attn
        handles.append(attn_mod.register_forward_pre_hook(make_attn_pre_hook(L), with_kwargs=True))
        handles.append(attn_mod.register_forward_hook(make_attn_hook(L)))
        handles.append(layer.mlp.register_forward_hook(make_mlp_hook(L)))
        handles.append(layer.register_forward_hook(make_layer_hook(L, layer)))

    # Wrap final hyper_connection_mixer.combine_and_mix directly (since vLLM calls .combine_and_mix, not .forward!)
    orig_combine_and_mix = text_model.hyper_connection_mixer.combine_and_mix
    def wrapped_combine_and_mix(*args, **kwargs):
        out = orig_combine_and_mix(*args, **kwargs)
        final_mixer_hook(text_model.hyper_connection_mixer, args, out)
        return out
    text_model.hyper_connection_mixer.combine_and_mix = wrapped_combine_and_mix

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    for idx, ids in enumerate(token_seqs):
        state["idx"] = idx
        state["expected_len"] = len(ids)
        state["attn_hits"] = 0
        state["mlp_hits"] = 0
        state["layer_hits"] = 0
        state["final_hits"] = 0
        state["armed"] = True
        _ = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
        state["armed"] = False
        assert state["attn_hits"] == N_LAYERS, f"prompt {idx}: attn_hits={state['attn_hits']}"
        assert state["mlp_hits"] == N_LAYERS, f"prompt {idx}: mlp_hits={state['mlp_hits']}"
        assert state["layer_hits"] == N_LAYERS, f"prompt {idx}: layer_hits={state['layer_hits']}"
        assert state["final_hits"] == 1, f"prompt {idx}: final_hits={state['final_hits']}"
        if (idx + 1) % 16 == 0 or idx == 0:
            print(f"  [s2-qwen4] captured {idx+1}/64 prompts ({time.time()-t0:.1f}s) | L20 |d_attn|={np.linalg.norm(d_attn[idx,20]):.2f} |d_mlp|={np.linalg.norm(d_mlp[idx,20]):.2f} |X_final|={np.linalg.norm(x_final[idx]):.2f}", flush=True)

    for h in handles:
        h.remove()

    assert np.isfinite(d_attn).all() and np.isfinite(d_mlp).all() and np.isfinite(d_mlp_routed).all() and np.isfinite(d_mlp_shared).all() and np.isfinite(attn_in).all() and np.isfinite(mlp_in).all() and np.isfinite(h_streams).all() and np.isfinite(x_final).all()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "d_attn.npy", d_attn)
    np.save(out_dir / "d_mlp.npy", d_mlp)
    np.save(out_dir / "d_mlp_routed.npy", d_mlp_routed)
    np.save(out_dir / "d_mlp_shared.npy", d_mlp_shared)
    np.save(out_dir / "attn_in.npy", attn_in)
    np.save(out_dir / "mlp_in.npy", mlp_in)
    np.save(out_dir / "H_streams.npy", h_streams)
    np.save(out_dir / "X_final.npy", x_final)

    receipt = {
        "schema": "blackfrost.qwen4_s2_capture.v2",
        "model_dir": a.model_dir,
        "corpus_sha256": got_sha,
        "thinking_mode": "on",
        "reasoning_effort": a.reasoning_effort,
        "last_prompt_token_id": THINK_TOKEN_ID,
        "prompts_captured": 64,
        "n_layers": N_LAYERS,
        "hidden_size": HIDDEN,
        "hc_count": HC_COUNT,
        "hc_combine_verified": True,
        "elapsed_s": round(time.time() - t0, 2),
        "sha256": {
            fn: sha256_file(out_dir / fn)
            for fn in ["d_attn.npy", "d_mlp.npy", "d_mlp_routed.npy", "d_mlp_shared.npy", "attn_in.npy", "mlp_in.npy", "H_streams.npy", "X_final.npy"]
        },
    }
    (out_dir / "s2_capture_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[s2-qwen4] CAPTURE COMPLETE in {receipt['elapsed_s']}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
