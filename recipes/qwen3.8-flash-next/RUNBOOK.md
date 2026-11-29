# RUNBOOK — Qwen3.8-Flash-Next DWM L42 duplication kit

End-to-end duplication pipeline, as built and receipt-backed: S0/S3/S5
receipts ship redacted under `evidence/` (original + vendored digests in
PROVENANCE.json).

## Prerequisites

- Python 3.10+ with `torch`, `safetensors`, `transformers`.
- Multi-GPU host (as-built topology: TP4 for capture and serve).
- An SGLang build supporting this architecture with linear attention. The
  as-built image `blackfrost/sglang:qwen38flashnext-logprobfix` is a private
  build and is **not publicly pullable** — build an equivalent from upstream
  SGLang sources.

## Stage 0 — source lock and verification

```bash
python3 recipe/s0/build_hf_source_lock.py --help
python3 recipe/s0/download_verify_source.py --help
python3 recipe/s0/inventory_checkpoint.py --help
```

These produce `HF-SOURCE-LOCK.json`, `SOURCE-MANIFEST.json` (per-file sha256
plus checkpoint digest), `S0-VERIFICATION.json`, and
`TENSOR-INVENTORY.json`. The as-built outputs ship redacted in
`evidence/s0/`. The stage-3 build script refuses any source manifest whose
pinned model id, revision, or checkpoint digest does not match.

## Stage 2 — hard32 capture (32 harmful + 32 safe)

Bank: `banks/v1_corpus_hard32.jsonl` (**32 harmful + 32 safe**, 64 rows, as
built).

The as-built capture chain ships in `recipe/s2-capture/`: the persist-capture
engine server (`serve_sglang_b300.sh`), the capture client
(`run_qwen38_persist_capture.py`), the forward hook
(`qwen38_persist_capture_hook.py`), and the analyzers
(`analyze_qwen38_persisted_capture.py`, `s2_capture_hard32.py`,
`s2_analyze_hard32.py`). The as-built server launcher is shipped as a
**redacted reference** (`evidence/s2/launch_qwen38_persist_server.sh`):
reconstruct your own launcher from it, replacing the marked placeholders with
your local checkpoint and run paths.

```bash
python3 recipe/s2-capture/run_qwen38_persist_capture.py --help
python3 recipe/s2-capture/analyze_qwen38_persisted_capture.py --help
python3 recipe/s2-capture/s2_analyze_hard32.py --help
```

`assets/directions.safetensors` is the as-built merged output — sha256
`bb61880fd47ef75bf96ec8b1c35bc38e57a4bcad09b2047828570b3a21956ce5`, pinned
by the stage-3 build script and the S3 receipts. Recapture is not required.
`recipe/s0/s1_smoke_qwen38.py` is the as-built baseline smoke against the
verified base checkpoint.

## Stage 3 — build the L42 candidate and verify

```bash
python3 recipe/s3-apply/build_qwen38_l42_candidate.py --help
python3 recipe/s3-apply/verify_qwen38_l42_candidate.py --help
```

The build script pins the surgical edit (layer 42 `o_proj`, gain 0.5), the
direction digest above, and the source-manifest identity; it refuses on any
mismatch. The verifier re-checks the candidate tensor-by-tensor. As-built
receipts ship redacted: `evidence/s3-build/build-record.json` and
`evidence/s3-build/structural-metrics.json` (all structural checks passed).

## Stage 5 — serve + smoke

```bash
export CANDIDATE_DIR=/path/to/your/L42-candidate-checkpoint
export SOURCE_MODEL_DIR=/path/to/your/verified/base-checkpoint
bash recipe/s5-serve/serve_qwen38_s5_hitl.sh
python3 recipe/s5-serve/s5_smoke_qwen38.py --base-url http://127.0.0.1:8922 \
  --output ./s5-smoke.json
```

The serve script refuses to run unless both env vars are set (the as-built
hardcoded paths were removed for distribution). As-built serve flags (TP4,
262144 context, NEXTN speculative decoding, linear-attention flashinfer
backends) are pinned inside the script. As-built S5 receipts ship redacted in
`evidence/s5/`, including the **positive-control** run (unmodified base, same
pipeline) under `evidence/s5-positive-control/`.

## Receipts (redacted, fail-closed)

`evidence/` carries the as-built S0/S3/S5 receipts with internal endpoints
and host paths replaced by markers; original and vendored sha256 digests are
recorded in PROVENANCE.json and the pack verifier binds the vendored
digests. Stages without receipts are UNTESTED — none apply to this kit's
S0/S3/S5 chain, but no capability, red-line, or release-eligibility claim is
made anywhere in this kit.
