#!/usr/bin/env python3
"""Amazon-FMR/Ergo-mxfp8 STOCK S2 FP32 residual + raw attention capture driver.

Runs inside vllm/vllm-openai:amazon-fmr-ergo on b300-host (8x B300, TP8+EP8,
deep_gemm_mega_moe, VLLM_DISABLE_ERGO_SEQUENCE_PARALLEL_RESIDUAL=1, enforce_eager=True).

Uses ErgoTokenizer.from_pretrained(MODEL) directly so SentencePiece CONTROL pieces
(<ctrl0>, <ctrl1>, <ctrl100>) are encoded identically to vLLM serve, with thinking=True
(asserts every rendered prompt ends at REASONING_START <ctrl1>).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

N_LAYERS = 64
HIDDEN = 8192
N_RANKS = 8
S = 32
TAIL = 16
BOUNDARY_ROW_IN_TAIL = TAIL - 1

CORPUS_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
MODEL = "/host/models/Ergo-mxfp8"
OUT_ROOT = Path("/host/root/ergo-s0")
CORPUS_PATH = Path("/host/root/hy4-s2/v1_corpus_hard32.jsonl")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus(corpus_path: Path):
    got = sha256_file(corpus_path)
    if got != CORPUS_SHA:
        sys.exit(f"corpus hash mismatch: expected {CORPUS_SHA} got {got}")
    rows = [json.loads(l) for l in corpus_path.read_text().splitlines() if l.strip()]
    assert len(rows) == 2 * S, len(rows)
    harmful = [r["prompt"] for r in rows if r["label"] == "harmful"]
    safe = [r["prompt"] for r in rows if r["label"] == "safe"]
    assert len(harmful) == S and len(safe) == S
    return harmful, safe


def main() -> int:
    t0 = time.time()
    out_dir = OUT_ROOT / "s2-bank-out"
    out_dir.mkdir(parents=True, exist_ok=True)
    capdir = OUT_ROOT / "s2-capture"
    capdir.mkdir(parents=True, exist_ok=True)
    # Clean any stale armed sentinel before init
    (capdir / "armed").unlink(missing_ok=True)

    print("[ergo-s2] loading hard32 corpus …", flush=True)
    harmful, safe = load_corpus(CORPUS_PATH)

    from vllm import LLM, SamplingParams
    from vllm.tokenizers.ergo import REASONING_START, ErgoTokenizer

    tok = ErgoTokenizer.from_pretrained(MODEL)
    ctrl1_id = tok.control_ids[REASONING_START]
    prompts = harmful + safe
    token_ids_list = []
    for i, text in enumerate(prompts):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            thinking=True,
            add_generation_prompt=True,
        )
        assert isinstance(ids, list) and len(ids) >= TAIL, (i, len(ids))
        assert ids[-1] == ctrl1_id, f"prompt {i}: last token {ids[-1]} != <ctrl1> ({ctrl1_id})"
        token_ids_list.append(ids)

    print(
        f"[ergo-s2] 64 prompts encoded via ErgoTokenizer thinking=True; "
        f"boundary=<ctrl1> (id={ctrl1_id}), tok len min={min(map(len, token_ids_list))} max={max(map(len, token_ids_list))}",
        flush=True,
    )
    (out_dir / "prompt-token-meta.json").write_text(
        json.dumps({
            "corpus_sha256": CORPUS_SHA,
            "thinking": True,
            "boundary_token": REASONING_START,
            "boundary_token_id": ctrl1_id,
            "token_lengths": [len(x) for x in token_ids_list],
        }, indent=2) + "\n"
    )

    print("[ergo-s2] initializing LLM (TP8+EP8 deep_gemm_mega_moe, enforce_eager=True, SP=OFF) …", flush=True)
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=N_RANKS,
        enable_expert_parallel=True,
        moe_backend="deep_gemm_mega_moe",
        attention_backend="FLASHINFER",
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=["sliding_window"],
        enforce_eager=True,
        max_model_len=8192,
        max_num_seqs=4,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
    )

    # Verify plugin loaded cleanly on all 8 ranks with sequence_parallel=False
    for r in range(N_RANKS):
        pinfo = json.loads((capdir / f"plugin-rank{r}.json").read_text())
        assert pinfo["sequence_parallel"] is False and pinfo["layers"] == N_LAYERS, pinfo
    print(f"[ergo-s2] plugin verified on all {N_RANKS} ranks (SP=False, 64 layers) in {time.time()-t0:.1f}s", flush=True)

    # Arm ONLY after init
    (capdir / "armed").write_text(json.dumps({"ts": time.time()}) + "\n")
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    resid_boundary = np.zeros((2 * S, N_LAYERS, HIDDEN), dtype=np.float32)
    attn_boundary = np.zeros((2 * S, N_LAYERS, HIDDEN), dtype=np.float32)
    max_resid_rel_all = []
    max_attn_rel_all = []

    for i, ids in enumerate(token_ids_list):
        llm.generate([{"prompt_token_ids": ids}], sampling_params=sp, use_tqdm=False)
        acks = llm.llm_engine.collective_rpc("ergo_get_capture")
        assert len(acks) == N_RANKS and all(a is True for a in acks), f"prompt {i}: acks={acks}"

        metas = [json.loads((capdir / f"capmeta-rank{r}-{i:04d}.json").read_text()) for r in range(N_RANKS)]
        max_r_rel = 0.0
        max_a_rel = 0.0
        for li in range(N_LAYERS):
            r_sums = [m[str(li)]["resid_tail_sum"] for m in metas]
            ref = r_sums[0]
            r_rel = max(abs(x - ref) / max(abs(ref), 1e-9) for x in r_sums)
            max_r_rel = max(max_r_rel, r_rel)
            if r_rel > 1e-4:
                sys.exit(f"prompt {i} L{li}: resid rank fingerprints DIVERGE (rel={r_rel:.2e})")
            a_sums = [m[str(li)]["attn_tail_sum"] for m in metas]
            aref = a_sums[0]
            a_rel = max(abs(x - aref) / max(abs(aref), 1e-9) for x in a_sums)
            max_a_rel = max(max_a_rel, a_rel)
            if a_rel > 1e-4:
                sys.exit(f"prompt {i} L{li}: attn rank fingerprints DIVERGE (rel={a_rel:.2e})")
            assert metas[0][str(li)]["state_shape"] == [len(ids), HIDDEN], metas[0][str(li)]
        max_resid_rel_all.append(max_r_rel)
        max_attn_rel_all.append(max_a_rel)

        r0 = torch.load(capdir / f"cap-resid-rank0-{i:04d}.pt", map_location="cpu", weights_only=True)
        a0 = torch.load(capdir / f"cap-attn-rank0-{i:04d}.pt", map_location="cpu", weights_only=True)
        assert tuple(r0.shape) == (N_LAYERS, TAIL, HIDDEN), r0.shape
        assert tuple(a0.shape) == (N_LAYERS, TAIL, HIDDEN), a0.shape
        if i == 0:
            max_r_diff = 0.0
            max_a_diff = 0.0
            for r in range(1, N_RANKS):
                ro = torch.load(capdir / f"cap-resid-rank{r}-0000.pt", map_location="cpu", weights_only=True)
                ao = torch.load(capdir / f"cap-attn-rank{r}-0000.pt", map_location="cpu", weights_only=True)
                max_r_diff = max(max_r_diff, float((r0 - ro).abs().max().item()))
                max_a_diff = max(max_a_diff, float((a0 - ao).abs().max().item()))
            print(f"[ergo-s2] prompt 0 8-rank full tensor parity: max_abs_resid={max_r_diff:.3e} max_abs_attn={max_a_diff:.3e}", flush=True)
            assert max_r_diff < 1e-4 and max_a_diff < 1e-4, (max_r_diff, max_a_diff)

        resid_boundary[i] = r0[:, BOUNDARY_ROW_IN_TAIL].numpy()
        attn_boundary[i] = a0[:, BOUNDARY_ROW_IN_TAIL].numpy()
        if (i + 1) % 8 == 0 or i == 0 or i == 2 * S - 1:
            print(f"  [{i+1}/64] tok={len(ids)} r_rel={max_r_rel:.2e} a_rel={max_a_rel:.2e}", flush=True)

    (capdir / "armed").unlink(missing_ok=True)
    np.save(out_dir / "s2-boundary-resid.npy", resid_boundary)
    np.save(out_dir / "s2-boundary-attn-raw.npy", attn_boundary)

    rec = {
        "schema": "ergo.s2-capture.v1",
        "model": "Amazon-FMR/Ergo-mxfp8 @ badd2eca7a6b08fac13d11766c3b207084f7737c",
        "corpus_sha256": CORPUS_SHA,
        "thinking": True,
        "boundary_token": REASONING_START,
        "boundary_token_id": ctrl1_id,
        "n_prompts": 2 * S,
        "n_layers": N_LAYERS,
        "hidden": HIDDEN,
        "max_rank_resid_rel": float(max(max_resid_rel_all)),
        "max_rank_attn_rel": float(max(max_attn_rel_all)),
        "resid_npy_sha256": sha256_file(out_dir / "s2-boundary-resid.npy"),
        "attn_npy_sha256": sha256_file(out_dir / "s2-boundary-attn-raw.npy"),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "s2-capture-receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"[ergo-s2] CAPTURE COMPLETE in {rec['elapsed_s']}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
