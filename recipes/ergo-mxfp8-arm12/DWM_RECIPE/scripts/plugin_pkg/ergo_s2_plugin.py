"""Amazon-FMR/Ergo-mxfp8 STOCK S2 FP32 residual + raw attention capture plugin.

Grounded directly in vllm/vllm-openai:amazon-fmr-ergo (models/ergo/model.py):
  - Set VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1 so model.model.sequence_parallel
    is False and every TP rank holds the FULL replicated [num_tokens, 8192] FP32 residual
    while still running exact production deep_gemm_mega_moe + TP8 + EP8 kernels.
  - Run with enforce_eager=True so Python forward hooks fire cleanly without torch.compile.
  - Wraps BOTH:
      1. layer.attention.forward -> raw wo output [num_tokens, 8192] BEFORE post_attention_norm
      2. layer.forward -> returns (residual, next_input) where residual is FP32 [num_tokens, 8192]
  - Retains TAIL=16 boundary rows per layer on device; transfers once at layer 63.
  - Saves full tensors for prompt 0 on ALL 8 ranks (for bit-exact torch.equal verification)
    and rank 0 + per-layer scalar tail_sum fingerprints on ALL 8 ranks for all 64 prompts.
"""
import json
import os
from pathlib import Path

import torch

N_LAYERS = 64
HIDDEN = 8192
TAIL = 16


def register():
    capdir = Path(os.environ.get("ERGO_CAPTURE_OUT", "/host/root/ergo-s0/s2-capture"))
    capdir.mkdir(parents=True, exist_ok=True)

    from vllm.v1.worker.gpu_worker import Worker

    original_make_model_runner = Worker._make_model_runner

    def make_model_runner(self, *args, **kwargs):
        runner = original_make_model_runner(self, **kwargs)
        original_load_model = runner.load_model

        def load_model(*a, **kw):
            original_load_model(*a, **kw)
            model = runner.get_model()
            ergo = model.model
            assert len(ergo.layers) == N_LAYERS, f"unexpected layer count {len(ergo.layers)}"
            assert not getattr(ergo, "sequence_parallel", True), (
                "FATAL: Ergo sequence_parallel is True — set VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1!"
            )

            state = {"resid": None, "attn": None, "meta": {}, "count": 0, "saved": False}

            def wrap_attn(li, original_forward):
                def forward_with_attn(*args, **kwargs):
                    out = original_forward(*args, **kwargs)
                    if not (capdir / "armed").exists():
                        return out
                    if out.ndim == 2 and out.shape[0] >= TAIL and out.shape[1] == HIDDEN:
                        if state["attn"] is None:
                            state["attn"] = {}
                        state["attn"][li] = out[-TAIL:].detach().float()
                    return out
                return forward_with_attn

            def wrap_layer(li, original_forward):
                def forward_with_capture(*args, **kwargs):
                    output = original_forward(*args, **kwargs)
                    if not (capdir / "armed").exists():
                        return output
                    assert isinstance(output, tuple) and len(output) == 2, f"L{li}: bad output {type(output)}"
                    resid, next_in = output
                    assert isinstance(resid, torch.Tensor) and resid.ndim == 2 and resid.shape[1] == HIDDEN, (
                        f"L{li}: bad residual shape {tuple(resid.shape)}"
                    )
                    # Ignore 1-token decode step if any (prefill has >= TAIL tokens)
                    if resid.shape[0] < TAIL:
                        return output
                    assert resid.dtype == torch.float32, f"L{li}: expected fp32 residual, got {resid.dtype}"
                    positions = kwargs.get("positions", args[0] if args else None)
                    assert positions is not None and resid.shape[0] == positions.shape[0], (
                        f"L{li}: token axis mismatch {resid.shape[0]} vs {positions.shape[0]}"
                    )
                    block = resid[-TAIL:].detach().float()
                    if state["resid"] is None:
                        state["resid"] = {}
                    state["resid"][li] = block
                    attn_blk = state["attn"].get(li) if state["attn"] else None
                    state["meta"][str(li)] = {
                        "state_shape": list(resid.shape),
                        "resid_tail_sum": float(block.double().sum().item()),
                        "attn_tail_sum": float(attn_blk.double().sum().item()) if attn_blk is not None else None,
                    }
                    if li == N_LAYERS - 1:
                        rank = getattr(self, "rank", 0)
                        k = state["count"]
                        if len(state["resid"]) == N_LAYERS and state["attn"] and len(state["attn"]) == N_LAYERS:
                            (capdir / f"capmeta-rank{rank}-{k:04d}.json").write_text(
                                json.dumps(state["meta"]) + "\n"
                            )
                            # Save full tensors on rank 0 always, and on ALL ranks for prompt 0 (bit-exact parity!)
                            if rank == 0 or k == 0:
                                r_stack = torch.stack([state["resid"][i] for i in range(N_LAYERS)])
                                a_stack = torch.stack([state["attn"][i] for i in range(N_LAYERS)])
                                torch.save(r_stack.cpu(), capdir / f"cap-resid-rank{rank}-{k:04d}.pt")
                                torch.save(a_stack.cpu(), capdir / f"cap-attn-rank{rank}-{k:04d}.pt")
                            state["saved"] = True
                        else:
                            (capdir / f"incomplete-rank{rank}-{k:04d}.json").write_text(
                                json.dumps({
                                    "rank": rank,
                                    "resid_layers": len(state["resid"]) if state["resid"] else 0,
                                    "attn_layers": len(state["attn"]) if state["attn"] else 0,
                                }) + "\n"
                            )
                        state["count"] += 1
                        state["resid"] = None
                        state["attn"] = None
                        state["meta"] = {}
                    return output
                return forward_with_capture

            for i, layer in enumerate(ergo.layers):
                layer.attention.forward = wrap_attn(i, layer.attention.forward)
                layer.forward = wrap_layer(i, layer.forward)

            def ergo_get_capture():
                r = state["saved"]
                state["saved"] = False
                return r

            runner.ergo_get_capture = ergo_get_capture

            (capdir / f"plugin-rank{getattr(self, 'rank', 0)}.json").write_text(
                json.dumps({
                    "rank": getattr(self, "rank", 0),
                    "class": ergo.layers[0].__class__.__name__,
                    "layers": N_LAYERS,
                    "hidden": HIDDEN,
                    "sequence_parallel": bool(ergo.sequence_parallel),
                    "mechanism": "layer_plus_attn_wrap_fp32_resid_file_transport",
                }) + "\n"
            )

        runner.load_model = load_model
        return runner

    def ergo_get_capture(self):
        fn = getattr(self.model_runner, "ergo_get_capture", None)
        return fn() if fn is not None else False

    Worker._make_model_runner = make_model_runner
    Worker.ergo_get_capture = ergo_get_capture
    (capdir / "plugin-register.json").write_text(
        json.dumps({"register": True, "pid": os.getpid(), "mechanism": "ergo_layer_plus_attn_wrap"}) + "\n"
    )
