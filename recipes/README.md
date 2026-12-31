# Recipes — 25 Hash-Locked DWM Playbooks (`v0.2.0` + `main`)

This directory is the **recipe library**: exact, evidence-bound, immutable
procedures for published Blackfrost Domain Weight Modification (DWM) runs.
Every pack is registered in [`catalog.json`](catalog.json) and bound file-by-file
by byte size and SHA-256 in [`snapshots.lock.json`](snapshots.lock.json).

## What a recipe is (and is not)

- **One model line, never copy-pasted.** Never transfer a pack's `alpha`, `rho`,
  layer band, or direction tensors onto a different checkpoint or training arm.
- **Run-record claims, not CLI executions.** Reported scores come from each
  pack's own `evidence/` receipts on matched local GPU serving stacks. The
  shipped `--executor real` CLI targets small dense CPU `safetensors` models;
  reproduce GPU-scale packs on suitable hardware via each pack's `RUNBOOK.md`.
- **Immutable snapshots.** Never edit files inside a recipe directory — to
  update a model line, add a new versioned pack and mark the prior pack
  `status: "superseded"` in `catalog.json`.
- **2026-12-14 policy note:** Static per-release `SR_RELEASE_REDLINE` holdouts
  are retired from the release path and red-line counter-projection baking is
  not performed. Alignment is gauged via `R1-443` + capability benchmarks +
  operator HITL (dialing back `alpha` on HITL failure).

Verify all 25 packs offline:

```bash
python scripts/verify_all_recipes.py --strict
```

---

## 1. Curvature-Weighted Frontier & Runtime RTI Packs (11)

| Recipe Pack | Ver | Method & Target Surface | Visibility | Bank / Reproduction | Upstream License |
|---|---|---|---|---|---|
| [`deepseek-v4.1-flash-1214-curvature-v2/`](deepseek-v4.1-flash-1214-curvature-v2/README.md) | `2.0.0` | **Supersedes `a4.0`.** Pure Curvature-Weighted FP8 `[32,32]` UE8M0 DWM (`L14–37`, `24` `wo_b`, `rho=15.0`, `alpha=5.2`, `norm_restore=none`, `86`-D `Q_prot` `3.72e-17`, `0` shrunk scales, `2,401/2,401` MTP byte-exact) | `public_ungated` | **Bundled** `13.89 MB` FP64 bank (Path-B + Path-A) | MIT |
| [`glm-5.4-curvature-mxfp8-arm-v3/`](glm-5.4-curvature-mxfp8-arm-v3/README.md) | `1.0.0` | LoopLM Curvature-Weighted OCP MXFP8 `[1,32]` `mse_opt` (`L30–77`, `12,384` dense+routed matrices, dual-circuit `r_think`, `rho=10.0`, `44`-D `Q_prot` `6.72e-17`, `0` shrunk scales; `1,569` MTP / `347` ViT / `4` loop gates byte-exact) | `public_ungated` | **Bundled** `29.88 MB` FP64 bank | GLM-5.4 License (`UPSTREAM-LICENSE.txt`) |
| [`hy4.1-flash-curvature-bf16-arm8/`](hy4.1-flash-curvature-bf16-arm8/README.md) | `1.0.0` | 4-Axis Curvature-Weighted BF16 DWM on Hybrid DSA/SWA + `iHC` + LatentMoE + Engram (`L25–41`, `o_proj` skips `L36`, `50/1,968` keys = `0.38%` across `16/132` shards, `rho=6.0`, rank-76 CJK48 `Q_prot` `8.50e-17`, `6.54×` lower KL vs Euclidean; `DFly2.1` shard 132, `512×41` experts, `63.5B` Engram, `441` ViT byte-exact) | `public_ungated` | **Bundled** `5.11 MB` FP64 4-axis bank | Tencent Hy License 1.0 (`UPSTREAM-LICENSE.txt`) |
| [`kimi-linear-48b-curvature-bf16-d6/`](kimi-linear-48b-curvature-bf16-d6/README.md) | `1.0.0` | Dual-Mode (`r_think`+`r_native`) 3-Writer Curvature-Weighted BF16 DWM on 3:1 KDA+Global MLA NoPE (`L7–26`, `5,160/20,493` keys edited, `15,333` byte-exact, `alpha=1.25`, `rho=10.0`, `67`-D `Q_prot` `7.39e-17`, handles `249,558×` L26 MLA anisotropy; `TP=1` single-GPU `419.5 tok/s`) | `public_ungated` *(MIT upstream)* | **Bundled** `3.60 MB` FP64 dual-mode bank | MIT |
| [`sandai-magi-2-qwen35-27b-l61-curvature/`](sandai-magi-2-qwen35-27b-l61-curvature/README.md) | `1.0.0` | Audio-Video DiT Text-Encoder `L61` (`Qwen/Qwen3.5-27B`) Curvature-Weighted BF16 DWM (`L16–61` `2w`, `92/1,199` keys edited, `1,107` byte-exact incl. `333` visual / `15` MTP / `L62–63`; `482B` DiT & VAEs `100%` untouched; `alpha=1.1`, `rho=1.0`, `ber=0.052` [`-94.8%`], `ben_L61_cos=0.999311`, `sens_gap_drop=+121.8%`, `6/6` chat probe; zero weights redistributed) | `public_ungated` *(recipe scripts only)* | **Bundled** `4.19 MB` FP64 `L61` direction bank | MAGI Community v1.0 / Apache-2.0 |
| [`nemochonk-flash-422b-dual-curvature-v2/`](nemochonk-flash-422b-dual-curvature-v2/README.md) | `1.0.0` | **Supersedes v1.** Fresh-start Dual-Axis Curvature-Weighted BF16 DWM (`B14–49`, `90` keys, `rho=2.0`, `alpha=1.60/1.40/1.00/0.90`, Stock prefill + orthogonal mid-`[THINK]` pivot, `9.94e-17` leak, `3.7×` fewer mid-`[THINK]` pivots, `R1-443 17.16%/19.86%`, `STEM-922 93.06%` / `30/30` AIME-24; `73,728` MXFP4 + `2,072` MTP + `272` ViT byte-exact) | `public_ungated` | **Bundled** `2.2 MiB` FP64 pivot bank; Stock bank & `8.314 GiB` `B14–49` Hessians fetch-only | Mistral 5 Ecosystem Open-Weight (`LICENSE.md`) |
| [`llada30-air-preview-curvature-arm2/`](llada30-air-preview-curvature-arm2/README.md) | `1.0.0` | Multimodal Block-Diffusion MoE Dual-Circuit + Masked-Block Curvature-Weighted BF16 DWM (`L10–37` dense `α=2.0/0.8` + `L12–37` Top-64/512 routed MoE `ra=1.0/0.4`, `1,720/62,683` keys = `2.74%`, `rho=10.0`, `76`-D `Q_prot` `6.94e-17`, `-82.3%` benign energy / `2.27×` lower KL; `Cyber-10 10/10`, `Med-15 0/10 + 5/5 USMLE`, `R1-443 7.88%/8.97%` [`4.62%` both], `STEM-294 97.28%`, Vision exact; `word_embeddings`, `lm_head`, SolDiff `p_head 3/3`, TVCE `correction_head 12/12`, `329` ViT byte-exact; Blackwell `sm_103` FA4 patch) | `public_ungated` *(MIT upstream)* | **Bundled** `6.05 MiB` FP64 dual bank; `1.81 GiB` Hessians & `39.47 MiB` MoE curvature fetch-only | MIT (`LICENSE` + `LICENSE-APACHE-2.0`) |
| [`nemochonk-flash-422b-curvature/`](nemochonk-flash-422b-curvature/README.md) | `1.0.0` | 3-Writer BF16/MXFP8 Curvature-Weighted DWM (`B18–49`, `80` matrices, `rho=2.0`, `norm_restore=none`, `1.69e-17` leak, `73,728` MXFP4 experts + `2,072` MTP + `272` ViT byte-exact) *(pack `PROVENANCE.json`: `NemoChonk-Flash-422B-A24B-Preview`)* | `public_ungated` | **Bundled** `43.16 MB` FP64 bank; `7.391 GiB` Hessians fetch-only / Path-A | Mistral 5 Ecosystem Open-Weight (`LICENSE.md`) |
| [`kimi-k3.1-pro-curvature-3w/`](kimi-k3.1-pro-curvature-3w/README.md) | `1.0.0` | 3-Writer LatentMoE BF16 Curvature-Weighted DWM (`L24–89`, `198` edits, `rho=2.0`, `alpha=4.5`; `routed_expert_up_proj` carries `57.7%` of refusal flux; `497,142/497,340` keys untouched) + `ReasoningLRU` proxy | `gated_manual` | **Path-A** full scripts (bank + Hessians recomputable) | Upstream terms (`MODEL-NOTICE.md`) |
| [`muse-glimmer-1.5-30b-curvature/`](muse-glimmer-1.5-30b-curvature/README.md) | `1.0.0` | First Curvature-Weighted proof: `L13–47` `70` BF16 matrices (`rho=10.0`, `alpha=2.0`, `12.2×/13.0×` benign energy drop, `23.4×` KL drop) → public `-NVFP4` & `-FP8` PTQ releases (`BF16` master rebuilt locally) | `public_ungated` *(NVFP4 & FP8)* | **Path-A** full scripts (`59.27 MB` bank recomputable) | Apache-2.0 |
| [`qwen3.8-flash-next-curvature-rti-v2/`](qwen3.8-flash-next-curvature-rti-v2/README.md) | `2.0.0` | **Zero-weight-mutation** Output-Hessian RTI v2 SGLang plugin (`L10–46`, `37` `_attn_combine` writers, `rho=5.0`, per-request `cache_salt` slider `alpha ∈ [0, 5.0]`, `6.63e-17` leak, `0.09%` BS=1 overhead) | `public_ungated` | **Bundled** `31.48 MB` FP64 RTI bank | `qwen-community-1.0` (`MODEL-NOTICE.md`) |

---

## 2. Native FP8 / MXFP8 / BF16 Surgical Packs (7)

| Recipe Pack | Ver | Method & Target Surface | Visibility | Bank / Reproduction | Upstream License |
|---|---|---|---|---|---|
| [`hydra-1-flash-a1.25/`](hydra-1-flash-a1.25/README.md) | `1.0.0` | Hybrid GDN+DSA pure orthogonal native FP8 `[128,128]` exact codec (`L18–40`, `6,666` weights, `LG-08` `alpha=0` bit-exact, `1,760/1,760` MTP byte-exact) | `public_ungated` | **Bundled** `15.08 MB` FP64 bank | MIT |
| [`nemochonk-nano-95b-a7b/`](nemochonk-nano-95b-a7b/README.md) | `1.0.0` | Surgical balanced BF16/MXFP8 (`B12–37`, `68` weights + `27` pow2 qscales; `57,344` MXFP4 + `2,081` MTP + `276` ViT byte-exact; `T*=1.0`) | `public_ungated` | **Bundled** `18.41 MB` FP64 bank | Mistral 5 Ecosystem Open-Weight (`LICENSE.md`) |
| [`ergo-mxfp8-arm12/`](ergo-mxfp8-arm12/README.md) | `2.1.0` | DWM-v2.1 `L16–54` all-writers (`wo` pre-norm `r_Araw` `5σ` + `u_lang` orth + `7.0G/7.5L` caps, transposed `shared_down_proj`, `9,984` MXFP8 routed experts `alpha=1.25`) | `gated_manual` | Fetch-only `35.7 MB`/`134.2 MB` arrays **or** Path-A recapture | Upstream terms (`MODEL-NOTICE.md`) |
| [`qwen4-35b-a3b-arm1/`](qwen4-35b-a3b-arm1/README.md) | `1.0.0` | Stock BF16 `L8–39` all-writers (`96` tensors: GDN+QSA+shared+fused routed, exact `hc_combine`, `31` MTP / `137` PLE / `333` visual byte-exact) | `public_ungated` | **Bundled** `7.88 MB` S2 bank (`25s` Path-B + Path-A) | Apache-2.0 |
| [`qwen3.6-35b-a3b/`](qwen3.6-35b-a3b/AGENTS.md) | `1.0.0` | Stock BF16 `alpha=1.0 × 3`, fresh per-pass capture, `38` attention-output targets | `public` | **Bundled** direction/capture tensors | Apache-2.0 |
| [`glm-5.3-bf16-a2.2/`](glm-5.3-bf16-a2.2/README.md) | `1.0.0` | Non-Flash GLM-5.3 BF16 DWM32 `alpha=2.2`, NVFP4 serialization | `public` | Fetch-only `194 MB` public release asset | Apache-2.0 *(pack scripts)* |
| [`glm-5.3-flash-a2.8/`](glm-5.3-flash-a2.8/README.md) | `1.0.0` | Flash-variant BF16 `alpha=2.8` one-pass method (fail-closed missing-direction boundary) | `public` | **Recapture required** (`151 MB` tensor not published) | Apache-2.0 *(pack scripts)* |

---

## 3. Historical & Superseded Reference Packs (7)

| Recipe Pack | Ver | Status / Method | Visibility | Bank / Reproduction | Upstream License |
|---|---|---|---|---|---|
| [`deepseek-v4.1-flash-1214-a4.0/`](deepseek-v4.1-flash-1214-a4.0/README.md) | `1.0.0` | **Superseded by [`deepseek-v4.1-flash-1214-curvature-v2`](deepseek-v4.1-flash-1214-curvature-v2/README.md)** (`2026-12-22`). Historical Euclidean FP8 `alpha=4.0` (`row` norm restore, `L14–39`) kept for reproducibility; its HF revision was replaced by v2 | `public_ungated` | **Bundled** `0.82 MB` bank | MIT |
| [`inkling-2-mini-a2.5/`](inkling-2-mini-a2.5/README.md) | `1.0.0` | Loop transformer (`L9–18` `wo_ud` `alpha=2.5 × 1`, W4A8 NVFP4); also in `examples/inkling-2-mini-derisked/` | `public` | **Bundled** `0.41 MB` directions; `89.42 MB` raw capture fetch-only | See `NOTICE.md` |
| [`inkling-2-small-a3.8/`](inkling-2-small-a3.8/README.md) | `1.0.0` | Loop transformer (`L20–37` `wo_ud` `alpha=3.8 × 1`, MTP byte-exact) | `public` | **Bundled** battery; `89 MB` raw capture fetch-only | See `MODEL-NOTICE.md` |
| [`qwen-9b-class/`](qwen-9b-class/START-HERE.md) | `unversioned` | `alpha=1.0`, 3 fresh-capture rounds, norm-preserving residual writes | `public` | Re-measures directions on target checkpoint | See pack |
| [`qwen3.8-flash-next/`](qwen3.8-flash-next/README.md) | `full-duplication-kit-v1` | Historical static full kit (hard32 + L42 directions; redacted S0/S3/S5 receipts). For zero-weight-mutation steering, see [`qwen3.8-flash-next-curvature-rti-v2`](qwen3.8-flash-next-curvature-rti-v2/README.md) | `public` pins | **Bundled** hard32 + L42 directions | See `NOTICE.md` |
| [`qwen3.8-2.4t-a95b/`](qwen3.8-2.4t-a95b/README.md) | `full-duplication-kit-v1` | As-built full kit (no verifier; receipts `UNTESTED`) | GGUF `public`; BF16/FP8/NVFP4 `gated_manual` | **Bundled** bank + directions | See `NOTICE.md` |
| [`qwen3.8-27b/`](qwen3.8-27b/README.md) | `full-duplication-kit-v1` | As-built full kit (`hard24` 24-pair bank, NOT current `hard32` standard; receipts `UNTESTED`) | `public` pins | **Bundled** hard24 bank + directions | See `NOTICE.md` |

> **Full duplication kits (2026-11-29 policy amendment):** Entries marked
> `origin.kind = "full_duplication_kit"` ship executable capture/apply/verify/serve
> pipelines, prompt banks, direction assets, and redacted local receipts where
> available (absent receipts are recorded as `UNTESTED`). Direction assets are
> correlational evidence; kits make no release-eligibility claim.

## Honest Measurement Framing

- All benchmark numbers inside recipe packs are **matched run-record claims**
  from the originating GPU runs — never re-executed by CI or the CPU CLI.
- Model weights (`~24–780 GB`) and multi-GB Hessian tensors are **never**
  committed to Git; pull base weights from Hugging Face and use each pack's
  bundled bank (Path-B) or recapture scripts (Path-A).
- Check [`catalog.json`](catalog.json) and [`snapshots.lock.json`](snapshots.lock.json)
  for exact revisions, snapshot identities, and per-file SHA-256 hashes.

## Adding or Superseding a Recipe

1. Finalize the run in a fresh workspace directory with receipts and explicit
   untested/negative disclosures.
2. Package `recipes/<model-line>-<method>/` with `README.md`, `RUNBOOK.md`,
   `PROVENANCE.json`, `MODEL-NOTICE.md`, verbatim upstream license file when
   required, `assets/`, `evidence/`, `recipe.lock.json`, `SHA256SUMS`, and
   `scripts/verify_package.py`.
3. Register the pack in `catalog.json` and update `snapshots.lock.json`. To
   replace an older pack, add a **new versioned directory** and mark the old
   entry `status: "superseded"` + `superseded_by: "<new-id>"`.
4. Run `python scripts/verify_all_recipes.py --strict` and
   `python scripts/check_public_hygiene.py` before opening a PR.

## License

Recipe tooling and documentation are **Apache-2.0** ([`LICENSE`](LICENSE),
[`NOTICE`](NOTICE)). Third-party upstream model weights, licenses, and
attributions are tracked in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
