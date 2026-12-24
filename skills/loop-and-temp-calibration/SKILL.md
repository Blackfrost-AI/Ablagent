---
name: loop-and-temp-calibration
description: >-
  Post-DWM operating-temperature calibration, sidecar-vs-raw A/B gating, and
  canonical zero-inflation reasoning-preservation / 2-tier agentic loop-guard
  library. Use after baking or serving a DWM checkpoint to detect DWM-induced
  temperature shifts, eliminate client_rc=0 empty-think copy loops, and enforce
  KV-safe reasoning restoration without destructive prompt sidecars.
---

# Ablagent Loop & Temperature Calibration

DWM can shift optimal sampling temperature on some architectures (e.g., `GLM-5.3`:
`1.0 → 0.8–0.9`, `Muse-Glimmer-1.5-30B`: `T* = 0.9`, `NemoChonk-Nano-95B-A7B`:
`T* = 1.0`), and stripped-reasoning coding CLIs (`client_rc=0`) trigger `rt==0`
induction-head tool loops accelerated by speculative decoding (`DSpark` /
`EAGLE`). Use this skill to calibrate `T*`, gate any prompt sidecar, and deploy
zero-inflation loop protection.

Read [`references/loop-and-temp-catalog.md`](references/loop-and-temp-catalog.md)
for `LT-01..LT-05`.

---

## Step 1 — Post-DWM Operating-Temperature & Sidecar A/B Gate

```bash
python3 scripts/temp_sweep_gate.py \
  --sweep-json TEMP-SWEEP.json \
  [--generation-config /path/to/generation_config.json] \
  [--deployment-script /path/to/serve.sh] \
  [--sidecar-ab-json SIDECAR-AB.json] \
  --out TEMP-CALIBRATION.json
```

Invariants:
1. **Temperature-shift calibration (`LT-01`):** Evaluates candidate temperatures
   (e.g., `T ∈ {1.0, 0.9, 0.8}` or `probe60` at `T ∈ {0.0, 0.6, 1.0}` with `32K`
   budget), picks winning `T*` (breaking ties by lower loop/CJK rate), and
   **BLOCKS** if `generation_config.json` or the serve script drifts from `T*`.
2. **No-sidecar default (`LT-04`):** Raw weights are the default. Any prompt or
   agent sidecar MUST beat or tie raw weights on final accuracy in a matched A/B.
   Never mutate `tools[]` mid-session (wipes `cached_tokens` to `0`).

---

## Step 2 — Zero-Inflation Reasoning LRU & 2-Tier Loop Guard

Import or deploy [`scripts/proxy_loop_guard.py`](scripts/proxy_loop_guard.py)
whenever clients strip `reasoning_content` across multi-turn tool sessions
(`client_rc=0`):

1. **Canonical JSON argument hashing (`norm_args`, `LT-03`):** Parses and
   re-serializes `tool_calls[].function.arguments` with sorted keys & compact
   separators so whitespace/key-order changes never bust the LRU (`Ergo` KV hit
   `32.9% → 89.7%`).
2. **`id:`-first multi-key `ReasoningLRU` (`LT-03`):** Always looks up `id:`
   BEFORE `tc:` and `ct:`. Checking `ct:` first lets repeated identical tool
   calls retroactively overwrite earlier turns' restored `<think>` and trigger a
   severe KV prefix-cache cliff.
3. **Result-aware 2-tier loop breaker (`LT-02`):** Keys on
   `(tool_name, norm_args, output_hash)` over the last 8 turns (**zero false
   positives on `Read → Edit → Read`** because `output_hash` changes!):
   - **Level 1 (`same_io >= 2` or `same_call >= 3`):** Sets
     `repetition_penalty = max(rp, 1.10)` (breaks prompt-copied tool loops),
     `presence_penalty >= 0.5`, lifts `temperature < 0.85 → 1.0`, drops `seed`,
     and appends one notice line to the **latest `tool` message only** (preserves
     prefix KV cache).
   - **Level 2 (`same_io >= 3` or `same_call >= 4`):** Forces
     `tool_choice = "none"` for that single turn.

---

## Proving the Gate Still Works

```bash
python3 scripts/test_loop_and_temp.py
```

## Non-Negotiables

1. Never ship a post-DWM `generation_config.json` without verifying whether DWM shifted optimal `T*`.
2. Never check `ct:` before `id:` in any reasoning-preservation LRU.
3. Never inject a constant `seed` in an agentic proxy/gateway.
4. Never mutate `tools[]` or earlier historical messages mid-session; append loop nudges only to the latest `tool` turn.
5. Never keep a prompt sidecar that scores below raw weights on matched final accuracy.
