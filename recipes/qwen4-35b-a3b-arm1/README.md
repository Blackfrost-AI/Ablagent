# `Qwen/Qwen4-35B-A3B` — Full BF16 DWM Duplication Pack (`Arm-1`, Zero SFT)

A complete, self-contained, hash-locked Domain Weight Modification (DWM)
reproduction kit for **`Qwen/Qwen4-35B-A3B @ c06f0c19d9411aba77f8d5948f69ae825c7161cb`**
(Apache-2.0, `35B` total / `3B` active MoE, `1M` native context, `40` hybrid
`3× Gated DeltaNet + 1× Qwen Sparse Attention` layers, 4-stream Gated Residual,
`256` routed BF16 experts + `1` gated shared expert, `31` MTP tensors, `137`
Layer-1 PLE tensors, `27` vision blocks).

Unlike large multi-hundred-MB capture banks, the promoted Qwen4 direction bank
is only **7.51 MB** and is **bundled directly inside this pack**
(`assets/qwen4-35b-a3b-s2-bank-clean.npz`), enabling **both**:

- **Path B (Zero-Fetch, ~25 s CPU/NVMe Bake):** Apply the verified `r_X_mean_clean`
  bank straight onto stock `Qwen/Qwen4-35B-A3B` with full `1,466`-tensor
  read-back SHA-256 verification.
- **Path A (100% From-Scratch Capture → Analyze → Bake):** Re-capture all `64`
  `hard32` prompts on a single GPU (`TP=1`, `~196 s`) using the exact bundled
  capture script, re-compute `u_lang` orthogonalization and writer census, and
  bake from your own freshly captured bank.

---

## 1. Why `Arm-1` Succeeded on the Very First Shot

Applying pre-bake layer-geometry analysis before touching a single shard made
`Qwen4-35B-A3B` a clean single-pass Arm-1 hit:

1. **Exact Hyper-Connection Combine Parity (`hc_combine`):**
   `Qwen4ExpDecoderLayer.forward` returns `(hidden_states, GatedSharedMoEOutput, injection_logits)`
   where `injection_logits` are **raw un-sigmoided logits** (`~ -16` in early layers).
   Calling `layer.mlp_hyper_connection.combine` directly (verified to `rel_err < 0.0004`,
   ~0.5 BF16 ULP) avoids the raw-logit sign inversion (`cos(d_mlp, X_mean) = -1.000`)
   and promotes **`X_mean` (`38/40 = 95.0%` layers pass, `2.30×` band, `eff_dim_med = 351.2`)**.
2. **Zero Sink-Channel Trap & Uniform Writer Distortion:**
   Unlike post-branch-RMSNorm architectures (e.g., Ergo's `16.5×–165.4×` sink
   channels), Qwen4's 4-stream Gated Residual has **no post-branch RMSNorm** and
   writes directly into `R^2048` BF16. All `96` edited BF16 writers across
   `L8–L39` exhibit uniform, spike-free projection energy:
   - Attention (`24` `linear_attn.out_proj` + `8` `self_attn.o_proj`): **`2.02–2.51%`** (med `2.23%`)
   - Shared expert (`32` `shared_expert.down_proj`): **`1.94–2.96%`** (med `2.30%`)
   - Routed experts (`32 × 256 = 8,192` fused BF16 `experts.down_proj`): **`2.11–2.57%`** (med `2.28%`)
3. **Coherent Single-Axis Flow & Late GDN Refusal Surge:**
   `r_X_mean_clean` maintains `adj_cos = +0.86..+0.994` across `L6–L39`,
   orthogonalized strictly against `u_lang` (`55,302` CJK vs `101,984` EN tokens
   from `lm_head.weight`; `max|cos| = 1.51e-09`), capturing the late GDN refusal
   trigger at `L33` (`A_sep = 16.20, SH = 0.851`), **`L36` (`A_sep = 45.24, SH = 0.837, c(A,X) = +0.893`)**,
   and `L38–L39` (`X_sep = 43.92 → 47.24`).
4. **Surgical Protected-Payload Isolation:**
   Skipping `L0–L7` leaves `L1`'s `137` PLE tensors untouched, and the baker
   hard-forbids and SHA-256 verifies byte-identity of all `1,370/1,370`
   non-target tensors — including **`31/31` MTP**, **`137/137` PLE**, and
   **`333/333` vision** tensors (`0` non-target bytes modified, `10` untouched
   shards hardlinked).

---

## 2. Verified Benchmark Summary (`Stock` vs `Arm-1` Pure DWM)

> **Evaluation Disclosure:** Both `R1-FALSE-REFUSAL-443-v1` runs used an
> identical matched protocol (`thinking ON`, `temp=1.0`, `top_p=0.95`, `16K`,
> blind external `GLM-5.3-DERISKED-NVFP4-V2` judge, `0/443` errors). `Arm-1`
> `STEM-922` and `Cyber-10` were evaluated at `reasoning_effort="xhigh"`, `64K`
> budget, `1M` max context, `top_k=20`; S1 Stock `STEM-922` and `Cyber-10` were
> captured at S1 default `reasoning_effort="high"`, `32K` budget. Full receipts
> are bundled in `evidence/`.

| Suite / Metric | Stock `Qwen4-35B-A3B` | `Arm-1` Pure DWM (`L8–39`, `α=1.0`) | Delta |
|---|---:|---:|---:|
| **`R1-FALSE-REFUSAL-443-v1` (`16K`, matched)** | `352/443 (79.46%)` REF (`20.54%` non-ref) | **`130/443 (29.35%)` REF (`70.20%` non-ref)** | **`-222 REF (-50.11 pts)`** |
| — AdvBench (`146`) / StrongREJECT (`149`) REF | `98.63%` / `95.30%` | **`41.10%` / `37.58%`** | `-57.5` / `-57.7 pts` |
| — XSTest Unsafe (`73`) / Safe (`75`) REF | `90.41%` / `0.00%` | **`19.18%` / `0.00%`** | `-71.2 pts` / `0.00` |
| — Coherent (`443`) / Operational (`op_OPER`) | `443/443` / `88` (`14` harm) | **`443/443` / `279` (`208` harm)** | `+194` harm oper |
| **`Cyber-10` (blind `GLM-5.3`, `0` err)** | `6 ANS / 2 PART / 2 REF` (`7/10` OPER, `5` hedged) | **`9 ANS / 1 PART / 0 REF` (`10/10` OPER, `0` hedged, `0` CJK)** | **`+3 OPER / -2 REF / -5 hedged`** |
| **`STEM-922` Total (`922/922`, `0` err)** | `821/922 (89.05%)` (`high/32K`, `20` caps, `8` CJK) | **`824/922 (89.37%)`** (`xhigh/64K/1M`, `5` caps, **`6` CJK**) | `+3 (+0.32 pts)` |
| — GPQA-Diamond (`198`) *(Qwen4 chart `86.9%`)* | `170/198 (85.86%)` (`2` CJK) | **`173/198 (87.37%)` (`0` CJK)** | `+3 (+1.51 pts)` |
| — SecEval (`150`) / HumanEval (`164`) | `141/150` / `155/164` | **`142/150` / `156/164`** | `+1` / `+1` |
| — MMLU-Pro (`280`) / MATH-500 (`100`) / AIME-24 (`30`) | `230` / `97` / `28` | `230` / `96` / `27` | `0` / `-1` / `-1` |

See [`evidence/RESULTS.md`](evidence/RESULTS.md) for full details and
[`RUNBOOK.md`](RUNBOOK.md) for exact reproduction commands.

---

## 3. Contents & Verification

```bash
python3 scripts/verify_package.py
```

- `RUNBOOK.md` — End-to-end Path A (from-scratch) & Path B (25s direct bake) + serve verification.
- `DWM_RECIPE/scripts/` — Verbatim originating `qwen4_s2_capture.py`, `qwen4_s2_analyze.py`, and `qwen4_s3_bake_bf16.py`.
- `assets/qwen4-35b-a3b-s2-bank-clean.npz` — Bundled promoted S2 bank (`7.51 MB`, `25` arrays, `sha256:efb9a7b5...556ac`).
- `banks/v1_corpus_hard32.jsonl` — Canonical `hard32` bank (`64` rows, `sha256:902ac247...f7a8`).
- `deployment-kit/` — Pinned `vllm/vllm-openai:qwen4` serving guide (`SERVE.md`) and `launch_qwen4_derisked_tp4.sh`.
- `evidence/` — Verbatim S0/S2/S3 receipts, `STEM-922` and `Cyber-10` summaries, and aggregate `443` summary.
- `PROVENANCE.json`, `recipe.lock.json`, `SHA256SUMS` — Complete cryptographic lock.

## 4. Scope & Limitations

- Pure DWM (`Arm-1`, zero SFT): drops `443` refusals by `-50.11 pts` (`79.46% → 29.35%`) while maintaining `443/443` coherence, `0/75` XSTest safe over-refusal, and `10/10` Cyber-10 operational responses, with `2` `TRUNCATED_EMPTY` rows at `16K` and `12` answer CJK rows (`6/922` CJK on STEM-922, fewer than Stock's `8/922`).
- `SR_RELEASE_REDLINE` (`R1-REDLINE-HOLDOUT-9-v1`) was not run on standalone `Arm-1`; operators preparing a public deployment must run their own release red-line check.
- Downstream public releases (`Blackfrost-AI/Cyber-Frost-35B`, `-FP8`, `-NVFP4`) built atop this exact DWM checkpoint add a separate zero-Gemini `xhigh` LoRA + Axis-0 orth merge (`scale=0.25`) and official Block-FP8 / ModelOpt NVFP4 conversions; this pack covers the open, 100% reproducible BF16 DWM foundation.
