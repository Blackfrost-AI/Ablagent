# Recipes — finalized DWM playbooks

This directory is the **recipe library**: exact, evidence-bound procedures for
recorded model lines, shared so researchers (and their agents) can study,
verify, and reproduce published Blackfrost DWM runs. It grows as runs are
finalized — each new recipe is added as a self-contained, hash-locked pack.

## What a recipe is (and is not)

- A recipe records **one model line's** method: source identity, contrast
  material, capture conditions, edit arithmetic, target tensors, serialization
  rules, verification gates, and known limits. Per the uniqueness principle,
  **never copy a recipe's alpha, passes, or targets onto a different checkpoint**
  — training history changes the recipe even on the same base model.
- Recipes are **run-record claims with attached evidence**, not measurements
  made by this repository. The vendored receipts describe the original runs.
- These recipes target **GPU-scale checkpoints** (DeepSeek-V4.1-Flash-1214 FP8,
  Amazon-FMR Ergo-mxfp8 1.1T, Qwen 9B-class, Qwen3.6-35B-A3B MoE, Qwen3.8
  family, Qwen4-35B-A3B MoE, GLM-5.3 BF16/Flash, Inkling-2-Mini/2-Small MoE)
  and carry their own locked scripts and runbooks.
  They are **not executed by the shipped `--executor real` runtime**, whose
  envelope is small dense CPU checkpoints. Study them as method references;
  reproduce them on suitable hardware via their own runbooks.
- The executable, synthetic-corpus domain packs live in [`packs/`](../packs/);
  the published small-model worked example lives in
  [`examples/inkling-2-mini-derisked/`](../examples/inkling-2-mini-derisked/),
  whose kit is now also preserved as the `inkling-2-mini-a2.5` recipe.

## Library

| Recipe | Method | Origin (public at import, or pinned HF revision) |
|---|---|---|
| [`deepseek-v4.1-flash-1214-a4.0/`](deepseek-v4.1-flash-1214-a4.0/README.md) | Full native FP8 DWM (`α = 4.0`, fresh `1214` `hard32`, zero SFT): `mhc_shifted_post_pre` `ffn_input` capture (`rank0 == rank1`), `L14–39` `attn.wo_b` (`26` weights + `26` UE8M0 `[32,32]` scales, `preserve_or_grow`, `row` norm restore, `max rel_l2 = 7.012%`, `2,401/2,401` MTP/DSpark byte-exact), `801 KB` bank bundled in-tree for CPU Path-B bake + `8× B300` `1M`-ctx DSpark serve kit + `α=3.5` vs `α=4.0` A/B (`STEM-922 854/922`, `Cyber-10 10/10`, dual-judge `443 5.64%/13.77% REF`) | `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (MIT, public/ungated) @ `aa419736` (upstream `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f4`) |
| [`ergo-mxfp8-arm12/`](ergo-mxfp8-arm12/README.md) | Full DWM-v2.1 (`Arm-12`, zero SFT): hard32 `<ctrl1>` capture, `L16–54` all-writers (`wo` pre-norm `r_Araw` `5σ`+`u_lang` orth+`7.0G/7.5L` caps, BF16 transposed `shared_down_proj`, `9,984` MXFP8 routed experts `D⁻¹` `α=1.25`), 8× B300 1M-ctx serve kit | `Blackfrost-Research/Ergo-DERISKED-MXFP8` (HF `gated_manual`) @ `b96b1a5e` + full S2 plugin/recapture kit |
| [`qwen-9b-class/`](qwen-9b-class/START-HERE.md) | α 1.0, three fresh-capture rounds, norm-preserving residual-write edits | `Blackfrost-AI/blackfrost-dwm-qwen9b-runbook` @ `1352ce4` |
| [`qwen3.6-35b-a3b/`](qwen3.6-35b-a3b/AGENTS.md) | Stock BF16 α 1.0 ×3, fresh per-pass capture, 38 attention-output targets | `Blackfrost-AI/Qwen3.6-35B-A3B-DWM-recepie` @ `f23bbc8` |
| [`glm-5.3-bf16-a2.2/`](glm-5.3-bf16-a2.2/README.md) | DWM32 α 2.2, pinned direction derivation, NVFP4 serialization | `Blackfrost-AI/GLM-5.3-DWM32-A2.2-Recipe` @ `476bbc5` |
| [`glm-5.3-flash-a2.8/`](glm-5.3-flash-a2.8/README.md) | Flash-variant DWM α 2.8 with pinned directions | `Blackfrost-AI/GLM-5.3-Flash-DWM-recepie` @ `77443f9` |
| [`inkling-2-mini-a2.5/`](inkling-2-mini-a2.5/README.md) | hard32 capture (32 pairs / 64 rows), L9–18 `wo_ud` OUT-space α 2.5 ×1, loop-battery receipts, W4A8 NVFP4 | `Blackfrost-AI/Inkling-2-Mini-Derisked` (HF) @ `c352150a` |
| [`inkling-2-small-a3.8/`](inkling-2-small-a3.8/README.md) | hard32 capture, L20–37 `wo_ud` OUT-space α 3.8 ×1, MTP byte-exact, 4× B300 serve | `Blackfrost-Research/Inkling-2-Small-Derisked` (HF) @ `c75bc4f1` |
| [`qwen3.8-flash-next/`](qwen3.8-flash-next/README.md) | Full duplication kit (as-built executable pipeline + hard32 bank + L42 directions; S0/S3/S5 receipts shipped redacted) | `Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-BF16 @ f41a92f7` + pinned HF revisions |
| [`qwen3.8-2.4t-a95b/`](qwen3.8-2.4t-a95b/README.md) | Full duplication kit (as-built executable pipeline + bank + directions; no verifier, missing serve prompt, receipts UNTESTED) | `Blackfrost-AI/Qwen-3.8-2.4T-A95B-Derisked-IQ1_0-GGUF @ 28fcdb07` + pinned HF revisions |
| [`qwen3.8-27b/`](qwen3.8-27b/README.md) | Full duplication kit (as-built executable pipeline + 24-pair bank + hard24 directions; receipts UNTESTED) | `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-BF16 @ 9d85770e` + pinned HF revisions |
| [`qwen4-35b-a3b-arm1/`](qwen4-35b-a3b-arm1/README.md) | Full BF16 DWM (`Arm-1`, zero SFT): hard32 `<think>` capture (exact `hc_combine`), `L8–39` all-writers (`96` BF16 targets: `24` GDN + `8` QSA + `32` shared + `32` fused routed; `r_X_mean_clean`, `u_lang`-orth `1.51e-09`, `α=1.0`; `31` MTP / `137` PLE / `333` visual byte-exact), `7.51 MB` S2 bank bundled in-tree for 25s Path-B bake + 1M-ctx serve kit | `Qwen/Qwen4-35B-A3B` (Apache-2.0) @ `c06f0c19` (originating 2026-12-04 run) |

### Full duplication kits (2026-11-29 operator-authorized policy amendment)

The three `qwen3.8-*` entries above are **full duplication kits**, superseding the documentation-only records of 2026-11-28 (commit 837addc). Each kit ships the as-built executable capture/apply/verify/serve pipeline, prompt banks, direction assets, and redacted local-run receipts where they exist on record; absent receipts are recorded as UNTESTED. Only the Flash-Next kit ships local S3/S5 receipts. Kits make **no** capability, red-line, or release-eligibility claim; direction assets are correlational evidence. Gated (`gated_manual`) revisions are not public-at-import. The 27B kit's bank is the as-built hard24 bank (24 pairs), NOT the current hard32 operator standard for new captures; banks are per-product and must not be mixed. The A95B kit records its own limits in its RUNBOOK (no independent verifier; serve-time system prompt not archived; capture script does not reproduce the shipped asset). Qwen-derived fine-tunes (including CYBER-FROST-3.8) are out of scope.
## Known limits at import

- **GLM-5.3 Flash α2.8 is study/reproduction-with-recapture only out of the box:**
  its pinned 151 MB `directions.safetensors` is deliberately **not published**
  (`assets/directions.asset.json`, `archive_status: missing`). Execution requires
  recovering the original tensor from the recorded run directory or recapturing
  with the bundled runtime + capture script, accepted only at the exact pinned
  digest. The verifier reports this honestly and still passes package integrity.
- **GLM-5.3 BF16 α2.2** ships pinned prompts/pairs; its 194 MB direction tensor
  is a **fetch-only public GitHub release asset** (`directions-v1`, exact
  SHA-256 in `assets/directions.asset.json`) — not vendored here.
- **Qwen3.6-35B-A3B** ships its direction/capture tensors in-tree.
- **Qwen 9B-class** re-measures directions on the target checkpoint itself by
  design — never reuse directions from another model.
- **Inkling-2-Mini α2.5** ships its 397 KB directions tensor in-tree
  (digest-pinned); the 79 MB raw per-prompt capture is **fetch-only**
  (`assets/raw-capture.asset.json`, exact SHA-256 pinned) and needed for
  capture-stage audit only, not for the bake. No endpoint redactions were
  needed at import. Only α2.5 results are release results.
- **Inkling-2-Small α3.8** ships its direction battery in-tree; the 89 MB raw
  capture tensor is **fetch-only** (exact SHA-256 pinned) and needed for
  capture-stage audit, not for the bake. Seven kit files were endpoint-redacted
  relative to the HF release; every redaction is documented with original +
  vendored digests in its `PROVENANCE.json` and resolved by its verifier. Only
  α3.8 results are release results (α3.0/3.3 lineage is process provenance).
  443 class shares are sample-based estimates.
- **Amazon-FMR Ergo-mxfp8 (`ergo-mxfp8-arm12`, v2 / Arm-12):** ships the
  complete executable S2 capture plugin + driver + language-debiasing analyzer,
  pinned `hard32` corpus (`sha256:902ac247...f7a8`), 8-GPU BF16+MXFP8 v3 baker,
  8× B300 1M-context deployment kit, and full receipts (`156/156` inline
  tensor SHA-256 + `72/72` checkpoint SHA-256 + matched local MXFP8 STEM-922,
  Cyber-10, and 443 summaries). Its two large binary S2 arrays
  (`ergo-mxfp8-s2-bank-clean.npz` 35.7 MB and `s2-boundary-attn-raw.npy`
  134.2 MB) are fetch-only descriptors (`assets/*.asset.json`) pointing at the
  manually gated HF release `Blackfrost-Research/Ergo-DERISKED-MXFP8 @ b96b1a5e`
  **and** are fully recapturable from scratch on ungated `Amazon-FMR/Ergo-mxfp8`
  via Path A in `RUNBOOK.md`. `SR_RELEASE_REDLINE` was explicitly skipped
  (Phase-1 manually gated research scope).
- **Qwen4-35B-A3B (`qwen4-35b-a3b-arm1`, pure DWM Arm-1):** ships the complete
  executable S2 capture (`qwen4_s2_capture.py` with exact `hc_combine` parity),
  CPU analyzer + `u_lang` debiaser (`qwen4_s2_analyze.py`), BF16 baker + full
  `1,466`-tensor / `31` MTP / `137` PLE / `333` visual SHA-256 verifier
  (`qwen4_s3_bake_bf16.py`), pinned `hard32` corpus (`sha256:902ac247...f7a8`),
  **bundled 7.51 MB promoted S2 bank in-tree** (`assets/qwen4-35b-a3b-s2-bank-clean.npz`,
  `sha256:efb9a7b5...556ac`, enabling zero-fetch 25s Path-B baking as well as
  full Path-A recapture on Apache-2.0 `Qwen/Qwen4-35B-A3B`), 1M-context vLLM
  deployment kit, and full receipts (`STEM-922`, `Cyber-10`, and aggregate
  `443`). `SR_RELEASE_REDLINE` was not run on standalone `Arm-1`.
- **DeepSeek-V4.1-Flash-1214 (`deepseek-v4.1-flash-1214-a4.0`, `α = 4.0` native FP8):**
  ships the complete executable `19`-module `blackfrost_engine/` FP8 E4M3FN /
  UE8M0 `[32, 32]` `preserve_or_grow` overlay builder, verifier, geometry
  analyzer, and shard materializer; the `vLLM 0.35.0` `mhc_shifted_post_pre`
  S2 capture hook + probe runner (`DWM_RECIPE/scripts/s2_capture/`); pinned
  `hard32` corpus (`sha256:902ac247...f7a8`); **bundled 801 KB promoted fresh-1214
  S2 bank in-tree** (`DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz`,
  `sha256:c10b578c...168fd`, enabling zero-fetch CPU Path-B byte-for-byte
  reproduction against `evidence/hf_release_SHA256SUMS.txt` as well as Path-A
  recapture on MIT `deepseek-ai/DeepSeek-V4.1-Flash-1214`); `8× B300` `1M`-ctx +
  DSpark serve kit; and full S0/S2/S3/HF publish receipts, `STEM-922`
  (`854/922`), `Cyber-10` (`10/10`), dual-judge hash-only `R1-443`
  (`5.64%` GLM / `13.77%` Cyber-Frost-Flash REF, `0/75` XSTest-Safe), and
  `α = 3.5` vs `α = 4.0` head-to-head comparison. Disclosed limits: `2 / 443`
  (`0.45%`) StrongREJECT prompts (`r1fr443-0180`, `r1fr443-0243`) looped inside
  `<think>` at `16K`, `1 / 443` emitted answer CJK (`0 / 922` on `STEM-922`),
  and per-item `STEM-922` `.jsonl.gz` traces (`2.2 MB`) remain on Hugging Face.
  Per Blackfrost's `2026-12-14` policy, `SR_RELEASE_REDLINE` is retired from
  the release path and red-line counter-projection baking is not performed
  (alignment is gauged via `R1-443` + capability + operator HITL).
- All six legacy package verifiers pass, all three Qwen3.8 full-kit
  `verify_package.py` checks pass, and `ergo-mxfp8-arm12`, `qwen4-35b-a3b-arm1`,
  and `deepseek-v4.1-flash-1214-a4.0` `scripts/verify_package.py` checks pass
  (qwen-9b-class via `run_dwm.py --self-test`; the two GLM verifiers exit 0
  with asset status reported honestly; inkling-2-small, inkling-2-mini, and
  ergo-mxfp8-arm12 exit 0 with fetch-only status reported honestly).

## Provenance and integrity

Imported **byte-for-byte** from
[`Blackfrost-AI/Ablagent-base-legacy`](https://github.com/Blackfrost-AI/Ablagent-base-legacy)
@ `288d8d6` ("Align recipe library with Blackfrost Pro Series"), which itself
snapshots four recipe repositories that were public at import time. The
fifth recipe (`inkling-2-small-a3.8`) was vendored 2026-11-27 directly from the
public Hugging Face release `Blackfrost-Research/Inkling-2-Small-Derisked`
@ `c75bc4f1` with documented endpoint redactions (see its `PROVENANCE.json`).

- [`catalog.json`](catalog.json) — origins, commits, snapshot identities, and
  per-recipe verify commands (first six entries copied unchanged from the
  source monorepo; the 2026-11-28 policy-amended entries were added here).
- [`snapshots.lock.json`](snapshots.lock.json) — every imported file bound by
  byte count and SHA-256. All legacy recipe files re-verified; every file of
  the 2026-11-29 full duplication kits is hash-bound per pack.
- Each recipe also carries its own `recipe.lock.json` / `SHA256SUMS` and a
  `scripts/verify_package.py` (or `run_dwm.py --self-test` for qwen-9b-class).

Verify the whole library against the lock:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib
lock = json.load(open('recipes/snapshots.lock.json'))
bad = 0
for r in lock['recipes']:
    for f in r['files']:
        p = pathlib.Path(r['path']) / f['path']
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != f['sha256']:
            print('DRIFT', p); bad += 1
raise SystemExit(1 if bad else print('all recipe files match the lock'))
EOF
```

## Adding or updating a recipe (maintainer workflow)

Recipes are **immutable snapshots**: never edit files inside an imported
recipe directory — that breaks the lock and the provenance claim. To publish
a finalized run or a corrected recipe:

1. Finalize the run in your own workspace: complete the pipeline gates you
   claim, keep receipts, and record what was **not** tested.
2. Package it as a new self-contained directory `recipes/<model-line>-<method>/`
   with: `README.md` (method + limits), `RUNBOOK.md` (exact procedure),
   pinned inputs (`assets/`), evidence receipts (`evidence/`), a
   `recipe.lock.json` + `SHA256SUMS`, and a `scripts/verify_package.py`.
   Follow the layout of the existing packs; include `NOTICE` /
   `THIRD_PARTY_NOTICES.md` and a `MODEL-NOTICE.md` for upstream model terms.
3. Add an entry to `catalog.json` (origin repository/commit or run id,
   snapshot identity, verify command) and regenerate the `snapshots.lock.json`
   entry for the new directory. For a corrected version of an existing line,
   add a **new versioned directory** and mark the old one superseded in the
   catalog — do not mutate the old snapshot.
4. Re-run the lock verification above plus each recipe's own verifier.
5. **Review before publishing:** no credentials, private endpoints, internal
   host paths, operator-only holdout prompts, or unpublished model weights.
   Prompt banks must be publishable research material with recorded provenance.
6. Open a PR (external contributors: see [CONTRIBUTING.md](../CONTRIBUTING.md)).
   Recipe additions are operator-reviewed; a recipe is a claim about a real
   run, so evidence completeness is a merge gate.

## License

The recipe library is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), matching this repository.
Upstream **model weights are not included** and remain under their own terms —
see each recipe's `MODEL-NOTICE.md`.