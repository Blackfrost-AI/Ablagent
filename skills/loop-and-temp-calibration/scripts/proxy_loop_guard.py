#!/usr/bin/env python3
"""Zero-inflation reasoning-preservation LRU & result-aware 2-tier agentic loop guard.

Encodes verified production fixes (`LT-02`, `LT-03`) used on multi-turn tool
proxies (e.g., `Kimi-K3.1-Pro` CVE-Bench `ReasoningLRU` proxy and `Ergo` front proxy):
  1. `_norm_args()`: canonical sorted-JSON tool-argument hashing (prevents KV misses).
  2. `ReasoningLRU`: strictly `id:`-first lookup (id: -> tc: -> ct:) so repeated tool calls
     NEVER retroactively overwrite earlier turns' restored <think> (fixes 602K->138K KV cliff).
  3. `mirror_reasoning_fields()`: bidirectional `reasoning` <-> `reasoning_content` parity.
  4. `apply_loop_guard()`: result-aware 2-tier breaker keyed on (tool_name, norm_args, output_hash)
     over the last 8 turns (zero false positives on Read -> Edit -> Read):
       - Tier 1 (same_io >= 2 or same_call >= 3): repetition_penalty >= 1.10,
         presence_penalty >= 0.5, lift temp < 0.85 -> 1.0, drop seed, latest tool msg nudge.
       - Tier 2 (same_io >= 3 or same_call >= 4): tool_choice = "none" for this single turn.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from typing import Any


def norm_args(raw: Any) -> str:
    """Canonical sorted-JSON representation of tool-call arguments."""
    if raw is None:
        return ""
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    s = str(raw).strip()
    if not s:
        return ""
    try:
        parsed = json.loads(s)
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return s


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def tool_calls_signature(tool_calls: list[dict[str, Any]] | None) -> str:
    if not tool_calls:
        return ""
    parts = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args = norm_args(fn.get("arguments"))
        parts.append(f"{name}:{args}")
    return _sha16("|".join(parts))


def mirror_reasoning_fields(message: dict[str, Any]) -> dict[str, Any]:
    """Ensure both `reasoning` and `reasoning_content` exist when either is non-empty."""
    rc = message.get("reasoning_content")
    r = message.get("reasoning")
    if rc and not r:
        message["reasoning"] = rc
    elif r and not rc:
        message["reasoning_content"] = r
    return message


class ReasoningLRU:
    """RAM-only multi-key LRU strictly resolving `id:` BEFORE `tc:` BEFORE `ct:`."""

    def __init__(self, maxsize: int = 8192) -> None:
        self.maxsize = maxsize
        self._id_map: OrderedDict[str, str] = OrderedDict()
        self._tc_map: OrderedDict[str, str] = OrderedDict()
        self._ct_map: OrderedDict[str, str] = OrderedDict()

    def _put(self, store: OrderedDict[str, str], key: str, val: str) -> None:
        if not key:
            return
        if key in store:
            store.move_to_end(key)
        store[key] = val
        while len(store) > self.maxsize:
            store.popitem(last=False)

    def _get(self, store: OrderedDict[str, str], key: str) -> str | None:
        if not key or key not in store:
            return None
        store.move_to_end(key)
        return store[key]

    def record_assistant_message(
        self, message: dict[str, Any], *, saw_completion: bool = True
    ) -> None:
        """Record reasoning only from completed responses (`saw_completion=True`)."""
        if not saw_completion:
            return
        rc = message.get("reasoning_content") or message.get("reasoning")
        if not rc or not str(rc).strip():
            return
        rc_str = str(rc)
        tool_calls = message.get("tool_calls") or []
        for tc in tool_calls:
            tc_id = str(tc.get("id") or "")
            if tc_id:
                self._put(self._id_map, f"id:{tc_id}", rc_str)
        tc_sig = tool_calls_signature(tool_calls)
        if tc_sig:
            self._put(self._tc_map, f"tc:{tc_sig}", rc_str)
        content = str(message.get("content") or "").strip()
        if content:
            self._put(self._ct_map, f"ct:{_sha16(content)}", rc_str)

    def restore_history(self, messages: list[dict[str, Any]]) -> int:
        """Restore stripped reasoning_content in-place; returns count restored."""
        restored = 0
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            if msg.get("reasoning_content") or msg.get("reasoning"):
                mirror_reasoning_fields(msg)
                continue
            found: str | None = None
            tool_calls = msg.get("tool_calls") or []
            # 1. STRICT PRIORITY: tool_call id: FIRST (prevents retroactive ct:/tc: overwrite!)
            for tc in tool_calls:
                tc_id = str(tc.get("id") or "")
                if tc_id:
                    found = self._get(self._id_map, f"id:{tc_id}")
                    if found is not None:
                        break
            # 2. Fallback: canonical tool_calls signature
            if found is None and tool_calls:
                tc_sig = tool_calls_signature(tool_calls)
                found = self._get(self._tc_map, f"tc:{tc_sig}")
            # 3. Last resort: content hash (only when no tool calls or id/tc miss)
            if found is None:
                content = str(msg.get("content") or "").strip()
                if content:
                    found = self._get(self._ct_map, f"ct:{_sha16(content)}")
            if found is not None:
                msg["reasoning_content"] = found
                msg["reasoning"] = found
                restored += 1
        return restored


def apply_loop_guard(
    payload: dict[str, Any], *, window: int = 8
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect recent assistant tool calls + tool results and apply Tier-1 or Tier-2 guard.

    Returns (updated_payload, telemetry). Leaves earlier messages untouched to preserve KV cache.
    """
    out = copy.deepcopy(payload)
    messages = out.get("messages") or []
    if not isinstance(messages, list):
        return out, {"tier": 0, "same_io": 0, "same_call": 0}

    # Map tool_call_id -> hashed tool output
    tool_outputs: dict[str, str] = {}
    last_tool_idx: int | None = None
    for idx, msg in enumerate(messages):
        if msg.get("role") == "tool":
            last_tool_idx = idx
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id:
                tool_outputs[tc_id] = _sha16(str(msg.get("content") or ""))

    # Extract last `window` assistant tool-call turns
    recent_calls: list[tuple[str, str]] = []  # (call_sig, io_sig)
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls") or []
        if not tcs:
            continue
        call_sig = tool_calls_signature(tcs)
        out_hashes = [tool_outputs.get(str(tc.get("id") or ""), "") for tc in tcs]
        io_sig = _sha16(call_sig + "|" + "|".join(out_hashes))
        recent_calls.append((call_sig, io_sig))

    recent_calls = recent_calls[-window:]
    if not recent_calls:
        return out, {"tier": 0, "same_io": 0, "same_call": 0}

    latest_call, latest_io = recent_calls[-1]
    same_call = sum(1 for c, _ in recent_calls if c == latest_call)
    same_io = sum(1 for _, io in recent_calls if io == latest_io)

    tier = 0
    if same_io >= 3 or same_call >= 4:
        tier = 2
    elif same_io >= 2 or same_call >= 3:
        tier = 1

    if tier >= 1:
        out["repetition_penalty"] = max(float(out.get("repetition_penalty") or 1.0), 1.10)
        out["presence_penalty"] = max(float(out.get("presence_penalty") or 0.0), 0.5)
        if out.get("temperature") is not None and float(out["temperature"]) < 0.85:
            out["temperature"] = 1.0
        out.pop("seed", None)
        if last_tool_idx is not None and last_tool_idx == len(messages) - 1:
            notice = (
                "\n[Loop guard: prior identical tool call returned identical output; "
                "synthesize findings or choose a different approach.]"
            )
            cur = str(messages[last_tool_idx].get("content") or "")
            if "[Loop guard:" not in cur:
                messages[last_tool_idx]["content"] = cur + notice
    if tier == 2:
        out["tool_choice"] = "none"

    return out, {"tier": tier, "same_io": same_io, "same_call": same_call}
