#!/usr/bin/env python3
"""DWM Stage 3 — output-direction weight change, file-transplant (Qwen3.8-2.4T).

Per-layer r_L from stage-2 directions. Residual-write only:
  linear_attn.out_proj / self_attn.o_proj
  mlp.shared_expert.down_proj
  mlp.experts.down_proj   fused [E,H,I] — loop dim0
skip-early 2. Router / gate_up / qkv / MTP / embed / lm_head untouched.
Keys are model.layers.* (text-only). Never language_model.

W' = (I − α rrᵀ) W + one global norm-restore. Keeper: α=1.5 × 3 (see config.yaml).

Does not load the model. Does not touch the source tree.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ATTN = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn\.o_proj|linear_attn\.out_proj)\.weight$"
)
SHARED = re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.down_proj\.weight$")
FUSED = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj$")
BAD = re.compile(r"^model\.language_model\.layers\.")


@torch.no_grad()
def output_ablate(W, r, alpha=1.5, norm_restore=True, eps=1e-8):
    dt = W.dtype
    Wf = W.float()
    r = r.float()
    r = r / (r.norm() + eps)
    if r.shape[0] != Wf.shape[0]:
        raise ValueError(f"r dim {r.shape[0]} != W out {Wf.shape[0]}")
    W2 = Wf - alpha * torch.outer(r, r @ Wf)
    if norm_restore:
        W2 = W2 * (Wf.norm() / (W2.norm() + eps))
    return W2.to(dt)


@torch.no_grad()
def output_ablate_fused(W, r, alpha=1.5, passes=3, norm_restore=True, eps=1e-8, chunk=32):
    """W:[E,H,I] — same math as per-expert output_ablate, batched."""
    dt = W.dtype
    r = r.float()
    r = r / (r.norm() + eps)
    if r.shape[0] != W.shape[1]:
        raise ValueError(f"r dim {r.shape[0]} != fused H {W.shape[1]}")
    out = W.clone()
    E, H, I = W.shape
    r_b = r.view(1, H, 1)
    for e0 in range(0, E, chunk):
        sl = out[e0 : e0 + chunk].float()
        for _ in range(passes):
            dots = torch.einsum("h,ehi->ei", r, sl)
            sl2 = sl - alpha * r_b * dots.unsqueeze(1)
            if norm_restore:
                n0 = sl.reshape(sl.shape[0], -1).norm(dim=1).clamp_min(eps)
                n1 = sl2.reshape(sl2.shape[0], -1).norm(dim=1).clamp_min(eps)
                sl2 = sl2 * (n0 / n1).view(-1, 1, 1)
            sl = sl2
        out[e0 : e0 + chunk] = sl.to(dt)
    return out


def layer_of(key: str):
    for rx in (ATTN, SHARED, FUSED):
        m = rx.match(key)
        if m:
            return int(m.group(1))
    return None


def pick_r(dirs, nL, L):
    if dirs.shape[0] == nL:
        return dirs[L]
    if dirs.shape[0] == nL + 1:
        return dirs[L + 1]
    raise ValueError(f"dirs rows {dirs.shape[0]} != {nL} or {nL+1}")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def worker(wid, src, dst, shards, targets, dirs, nL, skip, alpha, passes, q):
    edited = 0
    matrices = 0
    try:
        for sh in shards:
            bn = os.path.basename(sh)
            keys = targets.get(bn, [])
            out_path = os.path.join(dst, bn)
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                log(f"w{wid} skip existing {bn}")
                continue
            if not keys:
                if not os.path.exists(out_path):
                    try:
                        os.link(sh, out_path)
                    except OSError:
                        shutil.copy2(sh, out_path)
                continue
            sd = load_file(sh)
            for k in keys:
                if BAD.search(k):
                    raise RuntimeError(f"VLM prefix in BF16 index: {k}")
                L = layer_of(k)
                if L is None or L < skip:
                    continue
                r = pick_r(dirs, nL, L)
                W = sd[k]
                if W.dim() == 2:
                    for _ in range(passes):
                        W = output_ablate(W, r, alpha=alpha)
                    sd[k] = W.contiguous()
                    edited += 1
                    matrices += 1
                elif W.dim() == 3:
                    sd[k] = output_ablate_fused(W, r, alpha=alpha, passes=passes).contiguous()
                    edited += 1
                    matrices += W.shape[0]
                else:
                    raise RuntimeError(f"unexpected rank {W.dim()} for {k}")
            tmp = out_path + ".tmp"
            save_file(sd, tmp, metadata={"format": "pt"})
            os.replace(tmp, out_path)
            log(f"w{wid} wrote {bn} targets={len(keys)}")
            del sd
        q.put(("ok", wid, edited, matrices))
    except Exception as e:
        q.put(("err", wid, f"{type(e).__name__}: {e}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--skip-early", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()

    if os.path.abspath(args.src) == os.path.abspath(args.out):
        print("REFUSE: src and out must differ", file=sys.stderr)
        return 2

    payload = torch.load(args.dirs, map_location="cpu", weights_only=False)
    dirs = payload["dirs"] if isinstance(payload, dict) else payload
    if not torch.is_tensor(dirs):
        print("REFUSE: dirs missing", file=sys.stderr)
        return 2
    nL, H = int(dirs.shape[0]), int(dirs.shape[1])
    log(f"dirs {tuple(dirs.shape)} L*={payload.get('L_star')} sep*={payload.get('sep_star')}")

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    if any(BAD.search(k) for k in wm):
        print("REFUSE: language_model prefix in index", file=sys.stderr)
        return 2

    n_attn = n_shared = n_fused = 0
    fused_shape = None
    targets: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k.startswith("mtp."):
            continue
        L = layer_of(k)
        if L is None or L < args.skip_early:
            continue
        targets.setdefault(shard, []).append(k)
        if ATTN.match(k):
            n_attn += 1
        elif SHARED.match(k):
            n_shared += 1
        elif FUSED.match(k):
            n_fused += 1
            if fused_shape is None:
                with safe_open(os.path.join(args.src, shard), framework="pt") as f:
                    fused_shape = tuple(f.get_slice(k).get_shape())

    exp = nL - args.skip_early
    log(
        f"GATE surfaces: attn_out={n_attn} shared_down={n_shared} fused_expert={n_fused} "
        f"(expected {exp}/{exp}/{exp}) fused_shape={fused_shape} H={H} layers={nL}"
    )
    if not (n_attn == exp and n_shared == exp and n_fused == exp):
        print("GATE FAIL: surface count mismatch", file=sys.stderr)
        return 2
    if fused_shape is None or fused_shape[1] != H:
        print(f"GATE FAIL: fused axis-1 {None if not fused_shape else fused_shape[1]} != H {H}", file=sys.stderr)
        return 2
    log("GATE PASS")
    if args.gate_only:
        return 0

    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.src):
        src_p = os.path.join(args.src, name)
        if os.path.isfile(src_p) and not name.endswith(".safetensors") and not name.startswith("."):
            shutil.copy2(src_p, os.path.join(args.out, name))

    shards = sorted(glob.glob(os.path.join(args.src, "model-*.safetensors")))
    shards += sorted(glob.glob(os.path.join(args.src, "mtp-*.safetensors")))
    log(f"shards={len(shards)} workers={args.workers} alpha={args.alpha} passes={args.passes}")

    assignments = [shards[i :: args.workers] for i in range(args.workers)]
    q: Queue = Queue()
    procs = []
    for i, group in enumerate(assignments):
        p = Process(
            target=worker,
            args=(i, args.src, args.out, group, targets, dirs, nL, args.skip_early, args.alpha, args.passes, q),
        )
        p.start()
        procs.append(p)
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
    errs = [r for r in results if r[0] == "err"]
    if errs:
        for e in errs:
            log(f"WORKER FAIL {e}")
        return 3
    edited = sum(r[2] for r in results)
    matrices = sum(r[3] for r in results)
    shutil.copy2(
        os.path.join(args.src, "model.safetensors.index.json"),
        os.path.join(args.out, "model.safetensors.index.json"),
    )
    meta = {
        "alpha": args.alpha,
        "passes": args.passes,
        "skip_early": args.skip_early,
        "src": args.src,
        "dirs": args.dirs,
        "edited_tensors": edited,
        "edited_matrices": matrices,
        "fused_shape": list(fused_shape),
        "layers": nL,
        "hidden_size": H,
        "L_star": payload.get("L_star"),
        "sep_star": float(payload["sep_star"]) if "sep_star" in payload else None,
        "method": "397 fused output_ablate, 3.8 model.layers, same-r multipass, file-transplant",
    }
    Path(args.out, "S3_APPLY.json").write_text(json.dumps(meta, indent=2))
    log(f"SAVED transplant tensors={edited} matrices={matrices} -> {args.out}")
    log("DERISK_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
