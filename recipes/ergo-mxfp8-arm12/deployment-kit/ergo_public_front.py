#!/usr/bin/env python3
"""Hardened high-concurrency OpenAI front proxy for Ergo-DERISKED-MXFP8 on the inference host.

Bindings:
  - 0.0.0.0:40001 -> http://127.0.0.1:8000 (Bearer API key REQUIRED via /root/.ergo_api_key)

Features:
  1. Constant-time Bearer / X-API-Key authentication (401 on missing/invalid key).
  2. Strict route allowlist (/v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /health, /version).
  3. Strips internal fields (root, parent) and internal headers; neutral Server header.
  4. Aliases Ergo `reasoning` <-> `reasoning_content` on both non-streaming and SSE streaming
     responses so litellm / harbor (terminus-2) / mini-swe-agent see standard `reasoning_content`
     while preserving `reasoning` for native vLLM clients.
  5. Bounded RAM-only LRU reasoning history restoration (zero disk persistence, zero prompt logging):
     restores stripped assistant reasoning_content on subsequent multi-turn tool calls so Ergo's
     chat_template.jinja preserves <ctrl1>...<ctrl2> and vLLM KV prefix cache stays warm.
  6. High-concurrency async aiohttp (TCPConnector limit=512, limit_per_host=512).
"""
import asyncio
import hashlib
import hmac
import json
import os
import re
import signal
from collections import OrderedDict
from pathlib import Path
from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web

UPSTREAM = os.environ.get("ERGO_UPSTREAM", "http://127.0.0.1:8000").rstrip("/")
PUBLIC_KEY_FILE = Path(os.environ.get("PUBLIC_KEY_FILE", "/root/.ergo_api_key"))
BIND_HOST = os.environ.get("BIND_HOST", "0.0.0.0")
BIND_PORT = int(os.environ.get("BIND_PORT", "40001"))

ALLOWED_ROUTES = {
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/embeddings"),
    ("GET", "/health"),
    ("GET", "/version"),
}
BLOCK_RE = re.compile(r"(security[-_]sidecar|gateway|receipt|sidecar|kernel|debug)", re.I)
DROP_HDR_RE = re.compile(r"(security-sidecar|sidecar|gateway|receipt|x-powered-by)", re.I)
MODEL_DROP_KEYS = {"root", "parent"}
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
    "authorization", "x-api-key",
}
RESP_STRIP = {
    "connection", "keep-alive", "transfer-encoding", "content-encoding",
    "content-length", "server", "x-powered-by",
}

REASONING_LRU_MAX = 8192
_REASONING_LRU: OrderedDict[str, str] = OrderedDict()


def load_key(path: Path) -> str:
    k = path.read_text(encoding="utf-8").strip()
    assert len(k) >= 32, f"Key in {path} too short"
    return k


def is_authorized(req: web.Request, expected_key: str) -> bool:
    auth = req.headers.get("Authorization", "")
    token = ""
    if auth.startswith("Bearer "):
        token = auth[7:].strip()
    elif req.headers.get("X-API-Key"):
        token = req.headers.get("X-API-Key", "").strip()
    if not token:
        return False
    return hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8"))


def _norm_content(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
        return "\n".join(parts).strip()
    return ""


def _assistant_key(content, tool_calls) -> str | None:
    norm_c = _norm_content(content)
    norm_tcs = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        norm_tcs.append((str(fn.get("name") or ""), str(fn.get("arguments") or "")))
    if not norm_c and not norm_tcs:
        return None
    raw = json.dumps({"c": norm_c, "t": norm_tcs}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def lru_put(content, tool_calls, reasoning: str) -> None:
    if not reasoning:
        return
    k = _assistant_key(content, tool_calls)
    if not k:
        return
    _REASONING_LRU[k] = reasoning
    _REASONING_LRU.move_to_end(k)
    while len(_REASONING_LRU) > REASONING_LRU_MAX:
        _REASONING_LRU.popitem(last=False)


def lru_get(content, tool_calls) -> str | None:
    k = _assistant_key(content, tool_calls)
    if not k:
        return None
    val = _REASONING_LRU.get(k)
    if val is not None:
        _REASONING_LRU.move_to_end(k)
    return val


def restore_request_reasoning(body: bytes) -> bytes:
    try:
        obj = json.loads(body)
    except Exception:
        return body
    msgs = obj.get("messages")
    if not isinstance(msgs, list):
        return body
    changed = False
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        if m.get("reasoning_content") or m.get("reasoning"):
            continue
        cached = lru_get(m.get("content"), m.get("tool_calls"))
        if cached:
            m["reasoning_content"] = cached
            changed = True
    if not changed:
        return body
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def alias_response_reasoning(obj: dict, *, cache: bool = True) -> dict:
    choices = obj.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message")
            if isinstance(msg, dict):
                r = msg.get("reasoning")
                rc = msg.get("reasoning_content")
                if r is not None and rc is None:
                    msg["reasoning_content"] = r
                elif rc is not None and r is None:
                    msg["reasoning"] = rc
                if cache and (msg.get("reasoning_content") or msg.get("reasoning")):
                    lru_put(msg.get("content"), msg.get("tool_calls"), msg.get("reasoning_content") or msg.get("reasoning"))
            delta = ch.get("delta")
            if isinstance(delta, dict):
                r = delta.get("reasoning")
                rc = delta.get("reasoning_content")
                if r is not None and rc is None:
                    delta["reasoning_content"] = r
                elif rc is not None and r is None:
                    delta["reasoning"] = rc
    return obj


def scrub_models(obj):
    if isinstance(obj, dict):
        return {k: scrub_models(v) for k, v in obj.items() if k not in MODEL_DROP_KEYS}
    if isinstance(obj, list):
        return [scrub_models(v) for v in obj]
    return obj


def make_app(public_key: str, session_holder: dict) -> web.Application:
    app = web.Application(client_max_size=128 * 1024 * 1024)

    async def handle(req: web.Request) -> web.StreamResponse:
        if not is_authorized(req, public_key):
            return web.json_response(
                {"error": {"message": "Unauthorized: valid Bearer API key required.", "type": "authentication_error", "code": 401}},
                status=401,
                headers={"WWW-Authenticate": "Bearer", "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
            )

        method = req.method.upper()
        path = req.path
        if BLOCK_RE.search(path) or (method, path) not in ALLOWED_ROUTES:
            return web.json_response(
                {"error": {"message": "Not Found", "type": "invalid_request_error", "code": 404}},
                status=404,
                headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
            )

        target_url = UPSTREAM + path + (("?" + req.query_string) if req.query_string else "")
        fwd_headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP_BY_HOP}
        body = await req.read() if method in ("POST", "PUT", "PATCH") else None
        if body and path == "/v1/chat/completions":
            body = restore_request_reasoning(body)

        session: ClientSession = session_holder["session"]
        try:
            async with session.request(method, target_url, headers=fwd_headers, data=body) as up:
                out_headers = {
                    k: v for k, v in up.headers.items()
                    if k.lower() not in RESP_STRIP and not DROP_HDR_RE.search(k)
                }
                out_headers["Server"] = "uvicorn"
                out_headers["X-Content-Type-Options"] = "nosniff"
                out_headers["Cache-Control"] = "no-store"

                ct = up.headers.get("Content-Type", "").lower()
                if "text/event-stream" in ct:
                    out_headers["X-Accel-Buffering"] = "no"
                    resp = web.StreamResponse(status=up.status, headers=out_headers)
                    await resp.prepare(req)
                    buf = b""
                    rc_parts: list[str] = []
                    ct_parts: list[str] = []
                    tc_accum: dict[int, dict] = {}
                    async for chunk in up.content.iter_any():
                        if not chunk:
                            continue
                        buf += chunk
                        while b"\n" in buf:
                            line_b, buf = buf.split(b"\n", 1)
                            line = line_b.decode("utf-8", errors="replace").rstrip("\r")
                            if line.startswith("data: ") and line != "data: [DONE]":
                                try:
                                    obj = json.loads(line[6:])
                                    alias_response_reasoning(obj, cache=False)
                                    for ch in obj.get("choices") or []:
                                        d = ch.get("delta") or {}
                                        if d.get("reasoning_content"):
                                            rc_parts.append(d["reasoning_content"])
                                        if d.get("content"):
                                            ct_parts.append(d["content"])
                                        for tc in d.get("tool_calls") or []:
                                            idx = int(tc.get("index", 0))
                                            cur = tc_accum.setdefault(idx, {"function": {"name": "", "arguments": ""}})
                                            fn = tc.get("function") or {}
                                            if fn.get("name"):
                                                cur["function"]["name"] += fn["name"]
                                            if fn.get("arguments"):
                                                cur["function"]["arguments"] += fn["arguments"]
                                    line = "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                                except Exception:
                                    pass
                            await resp.write((line + "\n").encode("utf-8"))
                    if buf:
                        await resp.write(buf)
                    if rc_parts:
                        tcs = [tc_accum[i] for i in sorted(tc_accum)] if tc_accum else None
                        lru_put("".join(ct_parts), tcs, "".join(rc_parts))
                    await resp.write_eof()
                    return resp

                raw = await up.read()
                if "application/json" in ct:
                    try:
                        obj = json.loads(raw)
                        if path == "/v1/models":
                            obj = scrub_models(obj)
                        elif path == "/v1/chat/completions":
                            obj = alias_response_reasoning(obj, cache=True)
                        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                    except Exception:
                        pass
                return web.Response(status=up.status, body=raw, headers=out_headers)
        except (ClientError, asyncio.TimeoutError) as e:
            return web.json_response(
                {"error": {"message": f"Upstream error: {type(e).__name__}", "type": "server_error", "code": 502}},
                status=502,
                headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
            )

    app.router.add_route("*", "/{tail:.*}", handle)
    return app


async def main() -> None:
    public_key = load_key(PUBLIC_KEY_FILE)
    connector = TCPConnector(limit=512, limit_per_host=512, ttl_dns_cache=300, enable_cleanup_closed=True)
    timeout = ClientTimeout(total=1800, sock_connect=30, sock_read=1800)
    session_holder: dict = {}
    async with ClientSession(connector=connector, timeout=timeout) as session:
        session_holder["session"] = session
        app = make_app(public_key, session_holder)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, BIND_HOST, BIND_PORT, backlog=1024)
        await site.start()
        print(f"ergo_public_front READY on {BIND_HOST}:{BIND_PORT} -> {UPSTREAM} (auth=Bearer, limit=512, lru={REASONING_LRU_MAX})", flush=True)

        stop_ev = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop_ev.set)
        await stop_ev.wait()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
