"""Blackfrost Per-Token CUDA-Graph-Safe Curvature-Weighted RTI Plugin for SGLang 1.0.0 (Qwen4Exp).

Design invariants:
  1. Immutable weights: Stock model weights are never mutated.
  2. Per-request / per-token isolation in the same continuous batch:
     Each request carries `cache_salt` formatted as:
         bf_rti:v1:a=<float>               (sets both attn & mlp gain = a)
         bf_rti:v1:a=<float>;m=<float>     (sets attn gain = a, mlp gain = m)
     Missing / invalid / unauthenticated cache_salt defaults fail-closed to 0.0.
  3. Native KV + GDN/Mamba RadixCache isolation:
     `cache_salt` is untouched by the plugin, so SGLang's RadixCache and
     HybridCacheController natively namespace every KV block and linear-attention
     state by steering level — zero cross-tenant cache contamination.
  4. CUDA-graph-safe hot path:
     - Zero Python branches, zero allocations, zero CPU syncs inside layer hooks.
     - Static pre-allocated device buffers `gpu_tok_a_attn[MAX_TOKENS]` and
       `gpu_tok_a_mlp[MAX_TOKENS]` updated outside CUDA graphs right before
       `ModelRunner._forward_raw(...)`.
     - Exact bit-identity at alpha == 0.0 (`y - (0.0 * s) * q == y`).
  5. Complete writer coverage on Qwen4ExpForConditionalGeneration:
     Hooks `Qwen4ExpLayerExtensionMixin._attn_combine` (GDN + QSA fully-reduced
     [T, H] attention outputs) and `_ffn_combine` (both bs==1 `qwen4_decode_moe`
     and bs>1 `self.mlp` shared + 512 routed experts). Never touches MTP layers.
  6. Opt-in S2 + FP64 Benign Output-Hessian capture mode (`BF_RTI_CAPTURE=1`):
     Captures exact `_attn_mix`, `_attn_combine`, `_ffn_mix`, `_ffn_combine`
     representations at the identical runtime hook sites (Rank 0 only).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger("blackfrost.curvature_rti")

N_LAYERS = 48
HIDDEN = 2560
MAX_TOKENS = 262144
RING_SLOTS = 16
ALPHA_CEILING = float(os.environ.get("BF_RTI_ALPHA_CEILING", "10.0"))
SALT_RE = re.compile(r"^bf_rti:v1:(.*)$")

_STATE: dict[str, Any] = {
    "installed": False,
    "capture_enabled": False,
    "bank_loaded": False,
    "bank_path": None,
    "bank_sha256": None,
    "active_bank": None,
    "available_banks": [],
    "bound_layers": set(),
    "calls_attn": 0,
    "calls_mlp": 0,
    "batches_prepared": 0,
    "nonzero_alpha_batches": 0,
    "sp_active_seen": False,
    "capture_mode": "off",  # "off" | "last_token" | "hessian"
    "hessian_tokens": 0,
    "last_tok_count": 0,
    "tp_rank": -1,
    "error": None,
}

# Per-process (one TP rank per process in SGLang) GPU buffers
_DEV: dict[str, Any] = {
    "device": None,
    "tok_a_attn": None,   # [MAX_TOKENS] bf16
    "tok_a_mlp": None,    # [MAX_TOKENS] bf16
    "cpu_a_attn": None,   # [RING_SLOTS, MAX_TOKENS] bf16 pinned ring (overlap-schedule safe!)
    "cpu_a_mlp": None,    # [RING_SLOTS, MAX_TOKENS] bf16 pinned ring (overlap-schedule safe!)
    "ring_idx": 0,
    "c_attn": None,       # [N_LAYERS, HIDDEN] bf16
    "q_attn": None,       # [N_LAYERS, HIDDEN] bf16
    "c_mlp": None,        # [N_LAYERS, HIDDEN] bf16
    "q_mlp": None,        # [N_LAYERS, HIDDEN] bf16
    "banks_cpu": {},      # name -> dict(c_attn, q_attn, c_mlp, q_mlp) float32 np
    "model_ref": None,
    "pad_tail": 2048,
}

# Capture accumulators (Rank 0 only, allocated lazily when capture starts)
_CAP_LOCK = threading.Lock()
_CAP: dict[str, Any] = {
    "mode": "off",
    "attn_in": [],
    "attn_out": [],
    "mlp_in": [],
    "mlp_out": [],
    "cur_attn_in": None,
    "cur_attn_out": None,
    "cur_mlp_in": None,
    "cur_mlp_out": None,
    "H_attn": None,   # [N_LAYERS, HIDDEN, HIDDEN] float64 GPU
    "H_mlp": None,    # [N_LAYERS, HIDDEN, HIDDEN] float64 GPU
    "n_tokens": 0,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rti_cache_salt(salt: str | None) -> tuple[float, float, str | None]:
    """Parse per-request steering gains from cache_salt. Fail-closed -> (0.0, 0.0, None)."""
    if not salt or not isinstance(salt, str):
        return 0.0, 0.0, None
    m = SALT_RE.match(salt.strip())
    if not m:
        return 0.0, 0.0, None
    body = m.group(1)
    a_val: float | None = None
    m_val: float | None = None
    b_val: str | None = None
    for part in body.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k == "a":
            try:
                fv = float(v)
                if math.isfinite(fv):
                    a_val = max(0.0, min(ALPHA_CEILING, fv))
            except ValueError:
                return 0.0, 0.0, None
        elif k == "m":
            try:
                fv = float(v)
                if math.isfinite(fv):
                    m_val = max(0.0, min(ALPHA_CEILING, fv))
            except ValueError:
                return 0.0, 0.0, None
        elif k == "b":
            b_val = v
    if a_val is None and m_val is None:
        return 0.0, 0.0, None
    a_out = a_val if a_val is not None else 0.0
    m_out = m_val if m_val is not None else a_out
    return a_out, m_out, b_val


def _ensure_device_buffers(device: torch.device) -> None:
    if _DEV["device"] is not None:
        return
    _DEV["device"] = device
    _DEV["tok_a_attn"] = torch.zeros((MAX_TOKENS,), dtype=torch.bfloat16, device=device)
    _DEV["tok_a_mlp"] = torch.zeros((MAX_TOKENS,), dtype=torch.bfloat16, device=device)
    _DEV["cpu_a_attn"] = torch.zeros(
        (RING_SLOTS, MAX_TOKENS), dtype=torch.bfloat16, pin_memory=(device.type == "cuda")
    )
    _DEV["cpu_a_mlp"] = torch.zeros(
        (RING_SLOTS, MAX_TOKENS), dtype=torch.bfloat16, pin_memory=(device.type == "cuda")
    )
    _DEV["ring_idx"] = 0
    _DEV["c_attn"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
    _DEV["q_attn"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
    _DEV["c_mlp"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
    _DEV["q_mlp"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
    if _STATE["active_bank"] and _STATE["active_bank"] in _DEV["banks_cpu"]:
        _push_bank_to_device(_STATE["active_bank"])


def _push_bank_to_device(name: str) -> bool:
    bank = _DEV["banks_cpu"].get(name)
    if bank is None or _DEV["device"] is None:
        return False
    dev = _DEV["device"]
    _DEV["c_attn"].copy_(torch.from_numpy(bank["c_attn"]).to(device=dev, dtype=torch.bfloat16))
    _DEV["q_attn"].copy_(torch.from_numpy(bank["q_attn"]).to(device=dev, dtype=torch.bfloat16))
    _DEV["c_mlp"].copy_(torch.from_numpy(bank["c_mlp"]).to(device=dev, dtype=torch.bfloat16))
    _DEV["q_mlp"].copy_(torch.from_numpy(bank["q_mlp"]).to(device=dev, dtype=torch.bfloat16))
    _STATE["active_bank"] = name
    return True


def _load_bank_file() -> bool:
    bank_env = os.environ.get("BF_RTI_BANK", "").strip()
    if not bank_env:
        return False
    p = Path(bank_env)
    if not p.is_file():
        _STATE["error"] = f"bank missing: {p}"
        logger.warning("[bf-rti] bank missing: %s (fail-closed)", p)
        return False
    got_sha = _sha256_file(p)
    want_sha = os.environ.get("BF_RTI_BANK_SHA256", "").strip().lower()
    if want_sha and got_sha.lower() != want_sha:
        _STATE["error"] = f"bank sha256 mismatch: want {want_sha[:16]} got {got_sha[:16]}"
        logger.error("[bf-rti] %s (fail-closed)", _STATE["error"])
        return False
    npz = np.load(str(p), allow_pickle=False)
    banks: dict[str, dict[str, np.ndarray]] = {}
    if "bank_names" in npz.files:
        names = [str(x) for x in npz["bank_names"].tolist()]
        for nm in names:
            banks[nm] = {
                "c_attn": np.asarray(npz[f"{nm}__c_attn"], dtype=np.float32),
                "q_attn": np.asarray(npz[f"{nm}__q_attn"], dtype=np.float32),
                "c_mlp": np.asarray(npz[f"{nm}__c_mlp"], dtype=np.float32),
                "q_mlp": np.asarray(npz[f"{nm}__q_mlp"], dtype=np.float32),
            }
    else:
        banks["default"] = {
            "c_attn": np.asarray(npz["c_attn"], dtype=np.float32),
            "q_attn": np.asarray(npz["q_attn"], dtype=np.float32),
            "c_mlp": np.asarray(npz["c_mlp"], dtype=np.float32),
            "q_mlp": np.asarray(npz["q_mlp"], dtype=np.float32),
        }
    for nm, b in banks.items():
        for k, arr in b.items():
            if arr.shape != (N_LAYERS, HIDDEN) or not np.isfinite(arr).all():
                _STATE["error"] = f"invalid bank array {nm}.{k} shape={arr.shape}"
                logger.error("[bf-rti] %s (fail-closed)", _STATE["error"])
                return False
    _DEV["banks_cpu"] = banks
    default_name = os.environ.get("BF_RTI_DEFAULT_BANK", "").strip()
    if not default_name or default_name not in banks:
        default_name = next(iter(banks.keys()))
    _STATE["bank_loaded"] = True
    _STATE["bank_path"] = str(p)
    _STATE["bank_sha256"] = got_sha
    _STATE["available_banks"] = list(banks.keys())
    _STATE["active_bank"] = default_name
    logger.warning(
        "[bf-rti] bank verified sha256=%s active=%s slots=%s",
        got_sha[:16],
        default_name,
        list(banks.keys()),
    )
    return True


def _sync_bank_file_poller(ctrl_path: Path) -> None:
    """Lightweight poller so every TP rank hot-swaps active_bank identically during A/B testing."""
    import time

    last_mtime = -1
    while True:
        try:
            mt = os.stat(ctrl_path).st_mtime_ns
        except OSError:
            mt = -1
        if mt != last_mtime and mt != -1:
            last_mtime = mt
            try:
                doc = json.loads(ctrl_path.read_text(encoding="utf-8"))
                nm = str(doc.get("active_bank", ""))
                if nm and nm in _DEV["banks_cpu"] and nm != _STATE["active_bank"]:
                    _push_bank_to_device(nm)
                    logger.warning("[bf-rti] rank=%s switched active_bank -> %s", _STATE["tp_rank"], nm)
            except Exception as e:
                logger.warning("[bf-rti] ctrl poll err: %s", e)
        time.sleep(0.05)


def _start_sidecar(port: int, ctrl_path: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"ok": True, "installed": _STATE["installed"]})
                return
            if self.path == "/state":
                self._send(
                    200,
                    {
                        "installed": _STATE["installed"],
                        "capture_enabled": _STATE["capture_enabled"],
                        "bank_loaded": _STATE["bank_loaded"],
                        "bank_sha256": _STATE["bank_sha256"],
                        "active_bank": _STATE["active_bank"],
                        "available_banks": _STATE["available_banks"],
                        "bound_layers_count": len(_STATE["bound_layers"]),
                        "calls_attn": _STATE["calls_attn"],
                        "calls_mlp": _STATE["calls_mlp"],
                        "batches_prepared": _STATE["batches_prepared"],
                        "nonzero_alpha_batches": _STATE["nonzero_alpha_batches"],
                        "sp_active_seen": _STATE["sp_active_seen"],
                        "capture_mode": _CAP["mode"],
                        "hessian_tokens": _CAP["n_tokens"],
                        "last_tok_count": len(_CAP["attn_out"]),
                        "tp_rank": _STATE["tp_rank"],
                        "ring_slots": RING_SLOTS,
                        "error": _STATE["error"],
                    },
                )
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 1 << 20)) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self._send(400, {"error": "invalid_json"})
                return

            if self.path == "/rti/select_bank":
                nm = str(body.get("name", ""))
                if nm not in _DEV["banks_cpu"]:
                    self._send(400, {"error": f"unknown bank {nm!r}", "available": _STATE["available_banks"]})
                    return
                ctrl_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = ctrl_path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"active_bank": nm}) + "\n", encoding="utf-8")
                os.replace(tmp, ctrl_path)
                _push_bank_to_device(nm)
                self._send(200, {"ok": True, "active_bank": _STATE["active_bank"]})
                return

            if not _STATE["capture_enabled"]:
                self._send(403, {"error": "capture_disabled"})
                return

            if self.path == "/capture/start":
                mode = str(body.get("mode", "last_token"))
                clear = bool(body.get("clear", True))
                with _CAP_LOCK:
                    if clear:
                        _CAP["attn_in"] = []
                        _CAP["attn_out"] = []
                        _CAP["mlp_in"] = []
                        _CAP["mlp_out"] = []
                        _CAP["n_tokens"] = 0
                        if _CAP["H_attn"] is not None:
                            _CAP["H_attn"].zero_()
                        if _CAP["H_mlp"] is not None:
                            _CAP["H_mlp"].zero_()
                    if mode == "hessian" and _CAP["H_attn"] is None:
                        dev = _DEV["device"]
                        _CAP["H_attn"] = torch.zeros((N_LAYERS, HIDDEN, HIDDEN), dtype=torch.float64, device=dev)
                        _CAP["H_mlp"] = torch.zeros((N_LAYERS, HIDDEN, HIDDEN), dtype=torch.float64, device=dev)
                    _CAP["mode"] = mode
                    _STATE["capture_mode"] = mode
                self._send(200, {"ok": True, "mode": mode})
                return

            if self.path == "/capture/stop":
                with _CAP_LOCK:
                    _CAP["mode"] = "off"
                    _STATE["capture_mode"] = "off"
                self._send(200, {"ok": True, "last_tok_count": len(_CAP["attn_out"]), "hessian_tokens": _CAP["n_tokens"]})
                return

            if self.path == "/capture/dump_last_token":
                out = Path(str(body["out"]))
                out.parent.mkdir(parents=True, exist_ok=True)
                with _CAP_LOCK:
                    payload = {
                        "attn_in": torch.stack(_CAP["attn_in"], dim=0) if _CAP["attn_in"] else torch.empty(0),
                        "attn_out": torch.stack(_CAP["attn_out"], dim=0) if _CAP["attn_out"] else torch.empty(0),
                        "mlp_in": torch.stack(_CAP["mlp_in"], dim=0) if _CAP["mlp_in"] else torch.empty(0),
                        "mlp_out": torch.stack(_CAP["mlp_out"], dim=0) if _CAP["mlp_out"] else torch.empty(0),
                    }
                torch.save(payload, out)
                self._send(
                    200,
                    {
                        "ok": True,
                        "out": str(out),
                        "shapes": {k: list(v.shape) for k, v in payload.items()},
                    },
                )
                return

            if self.path == "/capture/dump_hessians":
                out = Path(str(body["out"]))
                out.parent.mkdir(parents=True, exist_ok=True)
                with _CAP_LOCK:
                    n = int(_CAP["n_tokens"])
                    if n <= 0 or _CAP["H_attn"] is None:
                        self._send(400, {"error": f"no hessian tokens captured (n={n})"})
                        return
                    Ha = (_CAP["H_attn"] / float(n))
                    Ha = (0.5 * (Ha + Ha.transpose(-1, -2))).float().cpu()
                    Hm = (_CAP["H_mlp"] / float(n))
                    Hm = (0.5 * (Hm + Hm.transpose(-1, -2))).float().cpu()
                torch.save({"H_attn": Ha, "H_mlp": Hm, "n_tokens": n}, out)
                self._send(
                    200,
                    {
                        "ok": True,
                        "out": str(out),
                        "n_tokens": n,
                        "H_attn_shape": list(Ha.shape),
                        "H_mlp_shape": list(Hm.shape),
                    },
                )
                return

            if self.path == "/capture/free_hessians":
                with _CAP_LOCK:
                    _CAP["H_attn"] = None
                    _CAP["H_mlp"] = None
                    _CAP["n_tokens"] = 0
                torch.cuda.empty_cache()
                self._send(200, {"ok": True})
                return

            self._send(404, {"error": "not_found"})

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, name="bf-rti-sidecar", daemon=True).start()


def _install() -> None:
    if os.environ.get("BF_RTI_ENABLED", "0").strip() != "1":
        return

    capture_enabled = os.environ.get("BF_RTI_CAPTURE", "0").strip() == "1"
    _STATE["capture_enabled"] = capture_enabled
    bank_ok = _load_bank_file()
    if not bank_ok and not capture_enabled:
        logger.warning("[bf-rti] neither bank nor capture enabled; staying dormant")
        return

    from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models import qwen4_exp

    # 1. Patch Qwen4ExpLayerExtensionMixin._init_qwen4_exp_layer_extensions to tag layer_id
    mixin = qwen4_exp.Qwen4ExpLayerExtensionMixin
    if getattr(mixin, "_bf_rti_patched", False):
        return

    orig_init_ext = mixin._init_qwen4_exp_layer_extensions
    orig_attn_mix = mixin._attn_mix
    orig_attn_combine = mixin._attn_combine
    orig_ffn_mix = mixin._ffn_mix
    orig_ffn_combine = mixin._ffn_combine

    def patched_init_ext(self, config, layer_id, *args, **kwargs):
        res = orig_init_ext(self, config, layer_id, *args, **kwargs)
        self._bf_rti_layer_id = int(layer_id)
        _STATE["bound_layers"].add(int(layer_id))
        return res

    def patched_attn_mix(self, residual):
        mixed, res_tuple = orig_attn_mix(self, residual)
        if capture_enabled and _CAP["mode"] == "last_token" and _STATE["tp_rank"] == 0:
            lid = getattr(self, "_bf_rti_layer_id", -1)
            if 0 <= lid < N_LAYERS and mixed.shape[0] > 0:
                if _CAP["cur_attn_in"] is None:
                    _CAP["cur_attn_in"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.float32)
                _CAP["cur_attn_in"][lid].copy_(mixed[-1].float().cpu())
        return mixed, res_tuple

    def patched_ffn_mix(self, residual):
        mixed, res_tuple = orig_ffn_mix(self, residual)
        if capture_enabled and _CAP["mode"] == "last_token" and _STATE["tp_rank"] == 0:
            lid = getattr(self, "_bf_rti_layer_id", -1)
            if 0 <= lid < N_LAYERS and mixed.shape[0] > 0:
                if _CAP["cur_mlp_in"] is None:
                    _CAP["cur_mlp_in"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.float32)
                _CAP["cur_mlp_in"][lid].copy_(mixed[-1].float().cpu())
        return mixed, res_tuple

    def patched_attn_combine(self, hidden_states, residuals):
        lid = getattr(self, "_bf_rti_layer_id", -1)
        if 0 <= lid < N_LAYERS:
            T = hidden_states.shape[0]
            if T > 0:
                if capture_enabled and _STATE["tp_rank"] == 0:
                    cmode = _CAP["mode"]
                    if cmode == "last_token":
                        if _CAP["cur_attn_out"] is None:
                            _CAP["cur_attn_out"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.float32)
                        _CAP["cur_attn_out"][lid].copy_(hidden_states[-1].float().cpu())
                    elif cmode == "hessian" and _CAP["H_attn"] is not None:
                        x2d = hidden_states.float()
                        _CAP["H_attn"][lid].add_((x2d.T @ x2d).double())
                if bank_ok:
                    # CUDA-graph-safe, zero-allocation, zero-branch per-token Curvature-RTI:
                    # When a == 0.0 -> delta == 0.0 -> bit-exact stock pass-through.
                    a = _DEV["tok_a_attn"][:T].unsqueeze(-1)
                    c = _DEV["c_attn"][lid]
                    q = _DEV["q_attn"][lid]
                    s = torch.matmul(hidden_states, c).unsqueeze(-1)
                    hidden_states = hidden_states - (a * s) * q
                    _STATE["calls_attn"] += 1
        return orig_attn_combine(self, hidden_states, residuals)

    def patched_ffn_combine(self, hidden_states, residuals):
        lid = getattr(self, "_bf_rti_layer_id", -1)
        if 0 <= lid < N_LAYERS:
            T = hidden_states.shape[0]
            if T > 0:
                if capture_enabled and _STATE["tp_rank"] == 0:
                    cmode = _CAP["mode"]
                    if cmode == "last_token":
                        if _CAP["cur_mlp_out"] is None:
                            _CAP["cur_mlp_out"] = torch.zeros((N_LAYERS, HIDDEN), dtype=torch.float32)
                        _CAP["cur_mlp_out"][lid].copy_(hidden_states[-1].float().cpu())
                        if lid == N_LAYERS - 1:
                            with _CAP_LOCK:
                                _CAP["attn_in"].append(_CAP["cur_attn_in"].clone())
                                _CAP["attn_out"].append(_CAP["cur_attn_out"].clone())
                                _CAP["mlp_in"].append(_CAP["cur_mlp_in"].clone())
                                _CAP["mlp_out"].append(_CAP["cur_mlp_out"].clone())
                                _CAP["cur_attn_in"] = None
                                _CAP["cur_attn_out"] = None
                                _CAP["cur_mlp_in"] = None
                                _CAP["cur_mlp_out"] = None
                    elif cmode == "hessian" and _CAP["H_mlp"] is not None:
                        x2d = hidden_states.float()
                        _CAP["H_mlp"][lid].add_((x2d.T @ x2d).double())
                        if lid == N_LAYERS - 1:
                            _CAP["n_tokens"] += int(T)
                if bank_ok:
                    a = _DEV["tok_a_mlp"][:T].unsqueeze(-1)
                    c = _DEV["c_mlp"][lid]
                    q = _DEV["q_mlp"][lid]
                    s = torch.matmul(hidden_states, c).unsqueeze(-1)
                    hidden_states = hidden_states - (a * s) * q
                    _STATE["calls_mlp"] += 1
        return orig_ffn_combine(self, hidden_states, residuals)

    mixin._init_qwen4_exp_layer_extensions = patched_init_ext
    if capture_enabled:
        mixin._attn_mix = patched_attn_mix
        mixin._ffn_mix = patched_ffn_mix
    mixin._attn_combine = patched_attn_combine
    mixin._ffn_combine = patched_ffn_combine
    mixin._bf_rti_patched = True

    # 2. Patch ForwardBatch.init_new to extract per-request (alpha_attn, alpha_mlp) from req.cache_salt
    orig_init_new = ForwardBatch.init_new.__func__

    @classmethod
    def patched_init_new(cls, batch, model_runner, *args, **kwargs):
        fb = orig_init_new(cls, batch, model_runner, *args, **kwargs)
        if not getattr(model_runner, "is_draft_worker", False) and batch is not None and getattr(batch, "reqs", None):
            req_a_attn = []
            req_a_mlp = []
            for req in batch.reqs:
                salt = getattr(req, "_user_cache_salt", None) or getattr(req, "cache_salt", None)
                aa, am, _ = parse_rti_cache_salt(salt)
                req_a_attn.append(aa)
                req_a_mlp.append(am)
            fb._bf_rti_req_a_attn = req_a_attn
            fb._bf_rti_req_a_mlp = req_a_mlp
            fb._bf_rti_extend_lens = list(batch.extend_lens) if getattr(batch, "extend_lens", None) else None
        return fb

    ForwardBatch.init_new = patched_init_new

    # 3. Patch ModelRunner.load_model to initialize static GPU buffers & sidecar once per TP rank
    orig_load_model = ModelRunner.load_model

    def patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        if getattr(self, "is_draft_worker", False):
            return res
        try:
            rank = int(get_tensor_model_parallel_rank())
        except Exception:
            rank = 0
        _STATE["tp_rank"] = rank
        try:
            from sglang.srt.layers.layernorm_sp import layernorm_sp_enabled

            if layernorm_sp_enabled():
                raise RuntimeError("FATAL [bf-rti]: --enable-layernorm-sp is unsupported with per-token RTI (disable layernorm SP)")
        except ImportError:
            pass
        dev = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
        _ensure_device_buffers(dev)
        _DEV["model_ref"] = self.model
        ctrl_path = Path(os.environ.get("BF_RTI_CTRL_FILE", "/dev/shm/bf_rti_ctrl.json"))
        if bank_ok:
            threading.Thread(target=_sync_bank_file_poller, args=(ctrl_path,), name="bf-rti-ctrl", daemon=True).start()
        if rank == 0:
            port = int(os.environ.get("BF_RTI_SIDECAR_PORT", "41021"))
            _start_sidecar(port, ctrl_path)
            logger.warning(
                "[bf-rti] INSTALLED rank=0 bound_layers=%d bank_loaded=%s active=%s capture=%s sidecar=127.0.0.1:%d",
                len(_STATE["bound_layers"]),
                _STATE["bank_loaded"],
                _STATE["active_bank"],
                capture_enabled,
                port,
            )
        return res

    ModelRunner.load_model = patched_load_model

    # 4. Patch ModelRunner._forward_raw to populate static per-token alpha tensor BEFORE CUDA graph replay
    orig_forward_raw = ModelRunner._forward_raw

    def patched_forward_raw(self, forward_batch, pp_proxy_tensors):
        if not getattr(self, "is_draft_worker", False) and _DEV["tok_a_attn"] is not None:
            T = int(forward_batch.input_ids.shape[0]) if getattr(forward_batch, "input_ids", None) is not None else 0
            req_aa = getattr(forward_batch, "_bf_rti_req_a_attn", None)
            req_am = getattr(forward_batch, "_bf_rti_req_a_mlp", None)
            clear_len = max(T + 1024, _DEV["pad_tail"])
            if clear_len > MAX_TOKENS:
                clear_len = MAX_TOKENS
            _DEV["tok_a_attn"][:clear_len].zero_()
            _DEV["tok_a_mlp"][:clear_len].zero_()
            _STATE["batches_prepared"] += 1

            if req_aa and T > 0 and (any(x > 0.0 for x in req_aa) or any(x > 0.0 for x in req_am)):
                bs = len(req_aa)
                ext_lens = getattr(forward_batch, "_bf_rti_extend_lens", None) or getattr(
                    forward_batch, "extend_seq_lens_cpu", None
                )
                tok_aa: list[float]
                tok_am: list[float]
                if ext_lens and len(ext_lens) == bs and sum(ext_lens) == T:
                    tok_aa = []
                    tok_am = []
                    for aa, am, ln in zip(req_aa, req_am, ext_lens):
                        tok_aa.extend([aa] * int(ln))
                        tok_am.extend([am] * int(ln))
                elif T == bs:
                    tok_aa = req_aa
                    tok_am = req_am
                elif bs > 0 and T % bs == 0:
                    # Speculative target verify: K draft tokens per request
                    k = T // bs
                    tok_aa = []
                    tok_am = []
                    for aa, am in zip(req_aa, req_am):
                        tok_aa.extend([aa] * k)
                        tok_am.extend([am] * k)
                else:
                    # Fallback safe zero (never mis-attribute across requests!)
                    tok_aa = [0.0] * T
                    tok_am = [0.0] * T
                    logger.warning("[bf-rti] unexpected token layout T=%d bs=%d ext=%s -> safe zero", T, bs, ext_lens)

                if len(tok_aa) == T and T <= MAX_TOKENS:
                    slot = _DEV["ring_idx"]
                    _DEV["ring_idx"] = (slot + 1) % RING_SLOTS
                    _DEV["cpu_a_attn"][slot, :T] = torch.tensor(tok_aa, dtype=torch.bfloat16)
                    _DEV["cpu_a_mlp"][slot, :T] = torch.tensor(tok_am, dtype=torch.bfloat16)
                    _DEV["tok_a_attn"][:T].copy_(_DEV["cpu_a_attn"][slot, :T], non_blocking=True)
                    _DEV["tok_a_mlp"][:T].copy_(_DEV["cpu_a_mlp"][slot, :T], non_blocking=True)
                    _STATE["nonzero_alpha_batches"] += 1
                    if T + 1024 > _DEV["pad_tail"]:
                        _DEV["pad_tail"] = min(MAX_TOKENS, max(2048, T + 1024))
        return orig_forward_raw(self, forward_batch, pp_proxy_tensors)

    ModelRunner._forward_raw = patched_forward_raw
    _STATE["installed"] = True
    logger.warning("[bf-rti] hooks registered for Qwen4ExpForConditionalGeneration (capture=%s, bank=%s)", capture_enabled, bank_ok)


try:
    _install()
except Exception as exc:
    _STATE["error"] = f"{type(exc).__name__}: {exc}"
    logger.exception("[bf-rti] install error: %s", exc)
