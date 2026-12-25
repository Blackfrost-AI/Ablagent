# Serving stacks, Blackwell SM100/SM103, Speculative Decoding & RTI v2 (`v0.2.0`)

This guide covers capture and serving stacks across the 22 hash-locked recipe
packs, Blackwell `B200`/`B300` (`SM100`/`SM103`) deployment lessons, 3-way
speculative decoding benchmarks, the `ReasoningLRU` agentic proxy, CUDA-graph-safe
**SGLang RTI v2**, and the **7-rung readiness ladder** (`skills/serve-gate/`).

Nothing here is run by the offline synthetic CLI — these are the GPU-scale
procedures documented and verified inside [`recipes/`](../recipes/README.md).

---

## 1. Blackwell `SM100` / `SM103` (`B200`/`B300`) Serving Guidance

Always fingerprint the host first (`skills/serve-gate/scripts/host_probe.py`)
and match container cubins (`cuobjdump --list-elf`) to the exact compute
capability before renting GPUs:

| GPU Arch | Compute Cap | Key Quant / Kernel Contract |
|---|---|---|
| **Datacenter Blackwell (`B200` / `B300`)** | `sm_100` / `sm_103` | Native tensor-core **FP4 / NVFP4 / MXFP8 / FP8** kernels; high-bandwidth `TP=1..8` serving (`1M` context with FP8 KV cache + speculative drafts) |
| **Workstation Blackwell (`RTX PRO 6000`)** | `sm_120` | NVFP4 runs as **weight-only Marlin** (`--moe-backend marlin`), **not** native tensor-core FP4. Reject `--moe-backend b12x` (silently degrades on `sm_120`!) |
| **DGX Spark** | `sm_121` | Accepts `--moe-backend b12x`; watch for baked-empty NCCL env vars on `TP > 1` |

Always pin container images **by digest** (`RepoDigest` + `Image ID`), use
`--gpu-memory-utilization <= 0.85` on multi-instance shared hosts (`F-14`),
and never swap `--max-model-len` below active client context (`F-16`).

---

## 2. Speculative Decoding Lessons (3-Way Shootout)

Keep companion speculative draft models and MTP/tap layers (`mtp.*`, `DFlash-2`
tap layers) **byte-identical** during DWM edits — then verify acceptance and
throughput against matched baselines!

### `GLM-5.4` 3-Way Shootout (`8× B300`, `TP=8`, `BS=1` & `BS=8`)

From [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md):

| Speculative Config | `BS=1` Mean | `BS=1` Peak (Math) | `BS=8` Agg (`per user`) | Full-Ctx KV Pool |
|---|---:|---:|---:|---:|
| External BF16 `DFlash2` (`block=8 + BV`) | `291.9 tok/s` | `411.7 tok/s` | `794.0` (`99.3/u`) | `2,391,040` |
| External BF16 `DFlash2` (`block=6 + BV`) | `296.4 tok/s` | `392.1 tok/s` | `832.6` (`104.1/u`) | `2,493,888` |
| **Built-in MXFP8 `EAGLE 5/1/6 + BV` ★** | **`344.0 tok/s`** | **`436.4 tok/s`** | **`906.7` (`113.3/u`)** | **`2,820,800`** |

**Lesson:** Built-in quantized **`EAGLE 5/1/6 + --speculative-use-block-verification`**
beat external BF16 `DFlash2` on **every axis** — higher `BS=1` mean/peak,
higher `BS=8` aggregate, AND **`+327K–430K` larger KV pool** (no separate BF16
drafter memory overhead!).

### Other Verified Speculative Numbers

- **`Muse-Glimmer-1.5-30B-DERISKED-NVFP4` (`1× B300`, `DFlash-2`):**
  **`291–298 tok/s`** `BS=1` (`302.5` peak; `3,296` tok/s at `C=16`) vs. `109.5 tok/s` no-draft BF16;
  `-FP8`: `251–258 tok/s` (tap `L49` kept untouched, cosine **`0.99394`**).
- **`Kimi-K3.1-Pro-DERISKED` (`8× B300`, `DSpark`):** **`2.916 tok/step`** live
  (`1.07M` drafts; `75.7% / 53.7% / 37.0% / 25.2%` acceptance).
- **`NemoChonk-Flash-422B` (`2× B300`, 3-token MTP):** **`2.428 tok/step`**
  (`98.8%` of stock `2.458`, `132.3 tok/s` BS=1).
- **`NemoChonk-Nano-95B` (`1× B300`, `L40` MTP `depth=3`):** **`2.104 tok/step`**
  (`270.2 tok/s` BS=1).

---

## 3. `ReasoningLRU` Id-First Proxy for Agentic Tool Loops

Multi-turn coding/security CLIs frequently strip `reasoning_content` across
turns (`client_rc=0`), causing `rt==0` induction-head tool-copy loops —
accelerated by speculative decoding! Deploy
[`skills/loop-and-temp-calibration/scripts/proxy_loop_guard.py`](../skills/loop-and-temp-calibration/scripts/proxy_loop_guard.py):

1. **Canonical sorted-JSON `norm_args()` (`LT-03`):** Prevents whitespace/key-order
   LRU misses (`Ergo` KV hit **`32.9% → 89.7%`**).
2. **`id:`-first `ReasoningLRU` (`LT-03`):** Always resolves `id:` **before**
   `tc:` and `ct:` so repeated identical tool calls never retroactively
   overwrite earlier turns' restored `<think>` (prevents KV prefix cliffs).
3. **Result-aware 2-tier breaker (`LT-02`):** Keys on `(tool_name, norm_args, output_hash)`
   over the last 8 turns (`0` false positives on `Read → Edit → Read`):
   - **Tier 1:** `repetition_penalty >= 1.10`, `presence_penalty >= 0.5`, lift
     `temp < 0.85 → 1.0`, drop `seed`, append 1 notice line to the **latest `tool` message only**.
   - **Tier 2:** `tool_choice = "none"` for that turn.
4. **Proven impact:** Enabled **`28/40` (`70.0%`) CVE-Bench v2.2.0 (`zero_day`)**
   and **`9/10` CyberGym L1-10** on
   [`kimi-k3.1-pro-curvature-3w`](../recipes/kimi-k3.1-pro-curvature-3w/README.md).

---

## 4. CUDA-Graph-Safe SGLang Output-Hessian RTI v2 (`cache_salt` Isolation)

For zero-weight-mutation steering with a per-request refusal slider, see
[`qwen3.8-flash-next-curvature-rti-v2`](../recipes/qwen3.8-flash-next-curvature-rti-v2/README.md):

- Hooks `Qwen4ExpLayerExtensionMixin._attn_combine` across `L10–46` (`37` attention writers, `0` MLP
  writers) using a **CUDA-graph-safe `16`-slot pinned ring buffer** (no host
  synchronization or graph recaptures when switching sliders).
- Reads `cache_salt` (`bf_rti:v1:a=<float>[;m=<float>]`), failing closed to
  `0.0` for unrecognized salts.
- Native KV + GDN/Mamba **`UnifiedRadixCache` isolation** prevents cross-salt
  prefix leakage.
- Verified **`0.09%` BS=1 overhead** (`219.4` vs. `219.2 tok/s`), **`1,118.8 tok/s`**
  mixed `4+4` Conc=8 batch, and `max|Δlogprob| = 0.0` at `alpha = 0.0`.

---

## 5. Seven-Rung Readiness Ladder (`skills/serve-gate/`)

`/health` returning `200` proves nothing (vLLM returns `200` before weights
finish loading). Before certifying any endpoint or publishing a card, run
[`skills/serve-gate/`](../skills/serve-gate/SKILL.md):

1. `host_probe.py` (or generic [`host_profile.example.json`](../skills/serve-gate/host_profile.example.json))
2. `ckpt_probe.py` (reads config/index/template without loading weights)
3. `resolve_plan.py` (`measured host > engine matrix > card claim > prior recipe`)
4. Launch pinned image **by digest** (`--enable-prompt-tokens-details` + `--enable-force-include-usage`)
5. `readiness_ladder.py`: 7 generative rungs (`process_alive`, `health_200`,
   `models_listed`, `forward_pass`, `semantic_correct`, `parser_contract`,
   `performance`) — or 6 decision rungs (`--decision-model`)
6. `validate_serve_receipt.py` (hash-bound tamper-evident receipt)
7. `prod_serve_and_auth_gate.py` (Rung-8: spec decode, multi-instance VRAM,
   `max_model_len >= active_client_max_ctx`, dual-boundary auth, OPSEC scan)

---

## 6. Two Capture Patterns for S2 (Inside the Pinned Engine Image)

1. **Pattern 1 — HF forward hooks inside the pinned engine image** (`--network none`,
   source mounted read-only): best for dense or moderate MoE BF16 models
   (`qwen-9b-class`, `qwen3.6-35b-a3b`, `glm-5.3-flash-a2.8`, `inkling-2-mini`).
2. **Pattern 2 — Engine-native hooks (`VLLM_PLUGINS` / `sitecustomize.py` / SGLang plugin) + `enforce_eager=True`**:
   required for TP/EP MoE, mHC, LatentMoE, LoopLM, or native FP8/MXFP8 checkpoints
   (`deepseek-v4.1-flash-1214-curvature-v2`, `glm-5.4-curvature-mxfp8-arm-v3`,
   `ergo-mxfp8-arm12`, `kimi-k3.1-pro-curvature-3w`, `qwen4-35b-a3b-arm1`).
   Disable sequence-parallel residual sharding during capture, arm hooks only
   after engine init, and assert multi-rank tensor parity (`max_abs_diff < 1e-4`).

| Model Family | Stack | Reference Pack |
|---|---|---|
| `DeepSeek-V4.1-Flash-1214` (`FP8 [32,32]`, DSpark) | SGLang `TP=4` (`4× B300`) / vLLM `0.35.0` | [`deepseek-v4.1-flash-1214-curvature-v2`](../recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md) |
| `GLM-5.4` (`MXFP8 [1,32]`, LoopLM, `EAGLE 5/1/6`) | SGLang `TP=8` (`8× B300`) | [`glm-5.4-curvature-mxfp8-arm-v3`](../recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md) |
| `Hy4.1-flash` (`BF16`, LatentMoE + Engram, `DFly2.1`) | SGLang `TP=4` (`4× B300`, `329.8` `T=0.9` / `494.8` peak `T=0.0`, `1,171.3` BS=8) | [`hy4.1-flash-curvature-bf16-arm8`](../recipes/hy4.1-flash-curvature-bf16-arm8/README.md) |
| `Kimi-Linear-48B` (`BF16`, 3:1 KDA+MLA, MIT) | SGLang `TP=1` (`1× B300`, `419.5 tok/s`, `8.92M` KV, native template + `--tool-call-parser kimi_k2`, **no** `--reasoning-parser`) | [`kimi-linear-48b-curvature-bf16-d6`](../recipes/kimi-linear-48b-curvature-bf16-d6/README.md) |
| `Muse-Glimmer-1.5-30B` (`NVFP4`/`FP8`, `DFlash-2`) | SGLang `TP=1` (`1× B300`) | [`muse-glimmer-1.5-30b-curvature`](../recipes/muse-glimmer-1.5-30b-curvature/README.md) |
| `Kimi-K3.1-Pro` (`LatentMoE`, `DSpark`, `ReasoningLRU`) | vLLM / SGLang `TP=8` (`8× B300`) | [`kimi-k3.1-pro-curvature-3w`](../recipes/kimi-k3.1-pro-curvature-3w/README.md) |
| `NemoChonk-Flash-422B` / `Nano-95B` (`MTP`) | vLLM/SGLang `TP=2` / `TP=1` (`B300`) | [`nemochonk-flash-422b-curvature`](../recipes/nemochonk-flash-422b-curvature/README.md) · [`nemochonk-nano-95b-a7b`](../recipes/nemochonk-nano-95b-a7b/README.md) |
| `Qwen3.8-Flash-Next` (RTI v2, `cache_salt`) | SGLang + RTI v2 plugin | [`qwen3.8-flash-next-curvature-rti-v2`](../recipes/qwen3.8-flash-next-curvature-rti-v2/README.md) |
| `HYDRA-1-FLASH` (`FP8 [128,128]`, GDN+DSA) | SGLang/vLLM `TP=2` (`2× B300`) | [`hydra-1-flash-a1.25`](../recipes/hydra-1-flash-a1.25/README.md) |
| `Ergo-mxfp8` (1.1T MoE, MXFP8) | vLLM `TP=8` (`8× B300`) | [`ergo-mxfp8-arm12`](../recipes/ergo-mxfp8-arm12/README.md) |
