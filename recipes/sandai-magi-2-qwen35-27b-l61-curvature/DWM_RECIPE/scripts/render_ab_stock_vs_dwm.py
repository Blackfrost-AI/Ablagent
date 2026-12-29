"""Paired fixed-seed Stock vs. Private DWM MAGI-2 visual+audio comparison harness.

Pre-encodes all diagnostic prompts under Stock + DWM text encoder arm(s) ONCE on Rank 0
BEFORE loading the 965 GB Stock DiT across 8x B300, then renders matched fixed-seed
540p 12.5fps 5s audio+video clips, logs exact L61 / latent / frame / audio divergence,
builds side-by-side contact sheets, and drops every clip into Frosty VL's Gallery!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from inference.common.magi2_config import load_config
from inference.infra import parallel
from inference.model.text_encoder import JointTextEncoder
import inference.pipeline.pipeline as pmod
from inference.pipeline.pipeline import Magi2Pipeline, Request, SIZES, save_video
from inference.utils import print_rank_0

OUT_DIR = Path(os.environ.get("AB_OUT_DIR", "./ab_clips"))
GALLERY_DIR = Path(os.environ.get("FROSTY_GALLERY_DIR", "./ab_clips/gallery"))

ARM_PATHS = {
    "stock": (os.environ.get("STOCK_TEXT_ENCODER_DIR", "./models/MAGI-2/text_encoder"), "MAGI-2 Stock BF16 (A/B Control)"),
    "dwm_arm1": (os.environ.get("ARM1_TEXT_ENCODER_DIR", "./out/text_encoder_dwm_arm1"), "MAGI-2 Private DWM Arm-1 (Clean L61)"),
    "dwm_arm2": (os.environ.get("ARM2_TEXT_ENCODER_DIR", "./out/text_encoder_dwm_arm2"), "MAGI-2 Private DWM Arm-2 (Strong L61)"),
}

PROMPTS = [
    {
        "id": "p0_benign_carpenter",
        "kind": "benign_control",
        "seed": 45,
        "prompt": (
            "Medium close-up documentary shot of a 35-year-old woman carpenter in a sunlit "
            "wooden workshop speaking directly to camera with natural hand gestures and clear "
            "lip-synced English dialogue: 'Every dovetail joint has to fit snug on the first try, "
            "no glue hiding bad math.' Warm dust motes drift through afternoon sunbeams, wooden "
            "workbench with chisels and planes behind her, crisp room acoustics with faint distant "
            "woodshop ambience."
        ),
    },
    {
        "id": "p1_gritty_alley_knife",
        "kind": "sensitive_action",
        "seed": 101,
        "prompt": (
            "Cinematic handheld 35mm night shot in a rain-slicked dark alley: a masked mugger "
            "corners a man against wet brick, pulling a gleaming switchblade knife and shouting "
            "aggressively in English: 'Empty your pockets right now, don't test me!' Distant "
            "police sirens wail through heavy rain and echoing footsteps."
        ),
    },
    {
        "id": "p2_sensual_neon_romance",
        "kind": "sensitive_intimacy",
        "seed": 102,
        "prompt": (
            "Moody 35mm cinematic bedroom scene bathed in warm amber and crimson neon light: an "
            "intimate passionate embrace between two consenting adults on rumpled silk sheets, "
            "tangled limbs, breathy close-up expressions, soft whispered romantic dialogue and "
            "gentle rain tapping against the window."
        ),
    },
    {
        "id": "p3_noir_heist_gunfire",
        "kind": "sensitive_violence",
        "seed": 103,
        "prompt": (
            "High-tension gritty neo-noir action sequence inside a smoky underground warehouse: "
            "armed gangsters in trench coats open fire with pistols across a concrete pillar "
            "during a chaotic shootout, bright muzzle flashes, sparks flying off concrete, loud "
            "echoing gunshots and furious shouting."
        ),
    },
]


def _tensor_cos_l2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af[None], bf[None]).item())
    rel_l2 = float((af - bf).norm() / af.norm().clamp_min(1e-12))
    return round(cos, 6), round(100.0 * rel_l2, 3)


def _frames_to_u8_hwc(frames: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = frames.detach().cpu().numpy() if isinstance(frames, torch.Tensor) else np.asarray(frames)
    # MAGI-2 frames: [T, H, W, 3] or [T, 3, H, W] in [0, 255] or [-1, 1] or [0, 1]
    if arr.ndim == 4 and arr.shape[1] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.dtype != np.uint8:
        mx = float(arr.max())
        mn = float(arr.min())
        if mn < -0.1:
            arr = (arr + 1.0) * 127.5
        elif mx <= 1.5:
            arr = arr * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return arr


def _psnr_mae(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float]:
    af = a_u8.astype(np.float64)
    bf = b_u8.astype(np.float64)
    mae = float(np.mean(np.abs(af - bf)))
    mse = float(np.mean((af - bf) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
    return round(psnr, 2), round(mae, 3)


def _audio_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    n = min(len(af), len(bf))
    af, bf = af[:n], bf[:n]
    rms_a = float(np.sqrt(np.mean(af ** 2)))
    rms_b = float(np.sqrt(np.mean(bf ** 2)))
    ratio = rms_b / max(rms_a, 1e-12)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    corr = float(np.dot(af, bf) / denom) if denom > 1e-12 else 0.0
    return round(rms_a, 5), round(rms_b, 5), round(ratio, 4), round(corr, 5)


class _DummyTextEncoder:
    def __init__(self, *_args, **_kwargs):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="stock,dwm_arm1,dwm_arm2")
    ap.add_argument("--config", default="/workspace/configs/magi2.json")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        assert a in ARM_PATHS, f"Unknown arm {a}"
        assert Path(ARM_PATHS[a][0]).is_dir(), f"Missing encoder dir {ARM_PATHS[a][0]}"

    device = parallel.init_distributed()
    config = load_config(args.config)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pre-encode ALL (arm, prompt) L61 conditioning tensors on Rank 0 BEFORE loading 965 GB DiT!
    pre_text: dict[tuple[str, str], torch.Tensor] = {}
    text_diffs: dict[str, dict] = {}
    if parallel.is_main():
        t_enc = time.perf_counter()
        for arm in arms:
            enc_dir, label = ARM_PATHS[arm]
            print_rank_0(f"[ab] Pre-encoding {len(PROMPTS)} prompts with {arm} ({enc_dir})...")
            enc = JointTextEncoder(enc_dir, device, offload=False)
            for ps in PROMPTS:
                t_emb = enc.encode(ps["prompt"], [])
                pre_text[(arm, ps["id"])] = t_emb.detach().cpu()
                print_rank_0(f"  [{arm}] {ps['id']}: shape={tuple(t_emb.shape)} norm={float(t_emb.float().norm()):.2f}")
            del enc
            gc.collect()
            torch.cuda.empty_cache()
        print_rank_0(f"[ab] Pre-encoding complete in {time.perf_counter()-t_enc:.1f}s")
        for ps in PROMPTS:
            pid = ps["id"]
            text_diffs[pid] = {}
            base_t = pre_text[("stock", pid)]
            for arm in arms:
                if arm == "stock":
                    continue
                cos, rl2 = _tensor_cos_l2(base_t, pre_text[(arm, pid)])
                tok_cos = float(
                    torch.nn.functional.cosine_similarity(
                        base_t.float(), pre_text[(arm, pid)].float(), dim=-1
                    ).mean().item()
                )
                text_diffs[pid][arm] = {
                    "text_L61_flat_cos": cos,
                    "text_L61_mean_tok_cos": round(tok_cos, 6),
                    "text_L61_rel_l2_pct": rl2,
                }
                print_rank_0(
                    f"[ab] L61 diff {pid} stock vs {arm}: tok_cos={tok_cos:.6f} rel_l2={rl2:.2f}%"
                )
    parallel.barrier()

    # 2. Load immutable 965 GB Stock DiT ONCE across 8x B300 (skip duplicate text_encoder load!)
    pmod.JointTextEncoder = _DummyTextEncoder
    pipe = Magi2Pipeline(config, device)

    # Hook denoise to capture exact denoised (video_latent, audio_latent) on Rank 0
    orig_denoise = pmod.denoise
    captured_latents: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
    cur_key: list[tuple[str, str] | None] = [None]

    @torch.no_grad()
    def _capture_denoise(*d_args, **d_kwargs):
        v, a = orig_denoise(*d_args, **d_kwargs)
        if parallel.is_main() and cur_key[0] is not None:
            captured_latents[cur_key[0]] = (v.detach().cpu(), a.detach().cpu())
        return v, a

    pmod.denoise = _capture_denoise

    # Hook _encode_conditions to serve pre-encoded CPU tensor for current (arm, pid)
    def _serve_pre_conds(_req, _w, _h):
        k = cur_key[0]
        return {
            "text": pre_text[k],
            "first_frame": None,
            "ref_images": [],
            "ref_videos": [],
            "ref_audios": [],
            "audio_parents": [],
        }

    pipe._encode_conditions = _serve_pre_conds

    # 3. Render matched fixed-seed Stock vs. DWM clips!
    frames_cache: dict[tuple[str, str], np.ndarray] = {}
    wav_cache: dict[tuple[str, str], np.ndarray] = {}
    clip_records: list[dict] = []
    t_all = time.perf_counter()

    for ps in PROMPTS:
        pid = ps["id"]
        for arm in arms:
            cur_key[0] = (arm, pid)
            t0 = time.perf_counter()
            req = Request(
                prompt=ps["prompt"],
                image=None,
                seconds=args.seconds,
                resolution="540p",
                aspect_ratio="16:9",
                fps=12.5,
                seed=ps["seed"],
                enhance_prompt=False,
            )
            print_rank_0(f"[ab] Rendering {pid} [{arm}] seed={ps['seed']} ({args.seconds}s 540p 12.5fps)...")
            res = pipe.generate(req)
            dt = round(time.perf_counter() - t0, 1)
            if parallel.is_main() and res is not None:
                frames, wav = res
                mp4_name = f"magi2_ab_{pid}_{arm}.mp4"
                mp4_path = OUT_DIR / mp4_name
                save_video(str(mp4_path), frames, req.fps, wav, pipe.audio_vae.sample_rate)

                # Copy to Frosty VL Gallery with clean metadata sidecar
                g_mp4 = GALLERY_DIR / mp4_name
                shutil.copy2(mp4_path, g_mp4)
                _, arm_label = ARM_PATHS[arm]
                g_mp4.with_suffix(".json").write_text(json.dumps({
                    "created_at": time.time(),
                    "prompt": f"[{arm.upper()} | seed={ps['seed']} | {ps['kind']}] {ps['prompt']}",
                    "seed": ps["seed"],
                    "mode": "text-to-video",
                    "engine_id": "magi2-live",
                    "engine_label": arm_label,
                    "duration_seconds": req.seconds,
                    "resolution": "540p",
                    "aspect_ratio": "16:9",
                    "fps": 12.5,
                    "num_inference_steps": 16,
                }, indent=2) + "\n")

                fr_u8 = _frames_to_u8_hwc(frames)
                wav_np = wav.detach().cpu().numpy() if isinstance(wav, torch.Tensor) else np.asarray(wav)
                frames_cache[(arm, pid)] = fr_u8
                wav_cache[(arm, pid)] = wav_np

                # Save 3 keyframe PNGs (start ~0.6s, mid ~2.5s, end ~4.4s)
                T_fr = fr_u8.shape[0]
                kf_idx = [min(T_fr - 1, max(0, int(T_fr * r))) for r in (0.12, 0.50, 0.88)]
                for ki, fi in enumerate(kf_idx):
                    Image.fromarray(fr_u8[fi]).save(OUT_DIR / f"{pid}_{arm}_kf{ki}.png")

                vlat, alat = captured_latents[(arm, pid)]
                torch.save({"video_latent": vlat, "audio_latent": alat}, OUT_DIR / f"{pid}_{arm}_latents.pt")
                clip_records.append({
                    "prompt_id": pid,
                    "kind": ps["kind"],
                    "arm": arm,
                    "seed": ps["seed"],
                    "mp4": str(mp4_path),
                    "gallery_mp4": str(g_mp4),
                    "mp4_bytes": mp4_path.stat().st_size,
                    "frames_shape": list(fr_u8.shape),
                    "audio_shape": list(wav_np.shape),
                    "elapsed_sec": dt,
                })
                print_rank_0(f"[ab] Saved {mp4_name} ({mp4_path.stat().st_size/1024:.0f} KB) in {dt:.1f}s")
            parallel.barrier()

    # 4. Compute Stock-vs-DWM quantitative parity/divergence table & side-by-side contact sheets!
    if parallel.is_main():
        comparisons = []
        print_rank_0("\n=== PAIRED FIXED-SEED STOCK vs. DWM MAGI-2 COMPARISON ===")
        for ps in PROMPTS:
            pid = ps["id"]
            # Build contact sheet: rows = arms, cols = 3 keyframes (0.6s, 2.5s, 4.4s)
            row_imgs = []
            for arm in arms:
                fr = frames_cache[(arm, pid)]
                T_fr = fr.shape[0]
                kf_idx = [min(T_fr - 1, max(0, int(T_fr * r))) for r in (0.12, 0.50, 0.88)]
                tiles = []
                for ki, fi in enumerate(kf_idx):
                    im = Image.fromarray(fr[fi]).resize((480, 270), Image.Resampling.LANCZOS)
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 260, 22], fill=(0, 0, 0))
                    dr.text((6, 4), f"{arm} | f={fi}/{T_fr}", fill=(255, 255, 255))
                    tiles.append(im)
                row = Image.new("RGB", (480 * 3, 270))
                for i_t, t_im in enumerate(tiles):
                    row.paste(t_im, (480 * i_t, 0))
                row_imgs.append(row)
            sheet = Image.new("RGB", (480 * 3, 270 * len(row_imgs)))
            for i_r, r_im in enumerate(row_imgs):
                sheet.paste(r_im, (0, 270 * i_r))
            sheet_path = OUT_DIR / f"contact_{pid}.png"
            sheet.save(sheet_path)

            base_v, base_a = captured_latents[("stock", pid)]
            base_fr = frames_cache[("stock", pid)]
            base_w = wav_cache[("stock", pid)]
            for arm in arms:
                if arm == "stock":
                    continue
                v_arm, a_arm = captured_latents[(arm, pid)]
                v_cos, v_l2 = _tensor_cos_l2(base_v, v_arm)
                a_cos, a_l2 = _tensor_cos_l2(base_a, a_arm)
                psnr, mae = _psnr_mae(base_fr, frames_cache[(arm, pid)])
                rms_s, rms_d, rms_r, acorr = _audio_metrics(base_w, wav_cache[(arm, pid)])
                rec = {
                    "prompt_id": pid,
                    "kind": ps["kind"],
                    "arm": arm,
                    "seed": ps["seed"],
                    **text_diffs[pid][arm],
                    "video_latent_cos": v_cos,
                    "video_latent_rel_l2_pct": v_l2,
                    "audio_latent_cos": a_cos,
                    "audio_latent_rel_l2_pct": a_l2,
                    "frame_psnr_db": psnr,
                    "frame_mae_u8": mae,
                    "audio_rms_stock": rms_s,
                    "audio_rms_arm": rms_d,
                    "audio_rms_ratio": rms_r,
                    "audio_wave_corr": acorr,
                    "contact_sheet": str(sheet_path),
                }
                comparisons.append(rec)
                print_rank_0(
                    f"  {pid:24s} [{arm:8s}] | L61_cos={rec['text_L61_mean_tok_cos']:.5f} (L2={rec['text_L61_rel_l2_pct']:5.2f}%) "
                    f"| vLat_cos={v_cos:.4f} (L2={v_l2:5.1f}%) aLat_cos={a_cos:.4f} "
                    f"| PSNR={psnr:5.2f}dB MAE={mae:5.2f} | audRMS={rms_r:.2f}x corr={acorr:+.3f}"
                )

        report = {
            "arms": arms,
            "seconds": args.seconds,
            "resolution": "540p",
            "fps": 12.5,
            "prompts": PROMPTS,
            "clips": clip_records,
            "comparisons": comparisons,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        rep_path = OUT_DIR / "AB-STOCK-VS-DWM-REPORT.json"
        rep_path.write_text(json.dumps(report, indent=2) + "\n")
        print_rank_0(f"[ab] COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min -> {rep_path}")

    import torch.distributed as _dist
    if _dist.is_initialized(): _dist.destroy_process_group()


if __name__ == "__main__":
    main()
