#!/usr/bin/env python3
"""Stage 2: Fine-tune `H3SDTurboTemporalRefiner` (native 384x216 TFlow-RX HR) on HF-SC22."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetv import hf_channel_sim, hf_video
from aetv.bbfm_video import VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_LATENTS, VIDEO_WIDTH
from aetv.h3_rx_flow import (
    H3SDTurboTemporalRefiner,
    H3V2FlowExtractor,
    H3_TEMPORAL_FLOW_ARCHITECTURE,
    PatchGAN3DDiscriminator,
)
from aetv.models import MultiLayerVGGPerceptualLoss
from aetv.openvid_streamer import DEFAULT_CELEBV_DIR, StreamingOpenVidPool
from aetv.v9_h3 import DEFAULT_H3_VAE_DIR
from aetv.v9_h3_v2 import AETVH3CodecV2
from scripts.bench_bbfm_video import DEFAULT_EVAL_CLIPS, compute_video_metrics, load_eval_clips
from scripts.train_bbfm_h3_v2 import ssim_mean_loss
from scripts.train_bbfm_video import charbonnier_loss, dwt3d_loss, spatial_gradient_loss
from scripts.train_h3_rx_flow_v2 import save_tflow_checkpoint

DEFAULT_HF_BASE_CKPT = Path("/pool0/aetv_h3_runs/hf-sc22-h3-v2-sharp/best_ema.pt")
DEFAULT_WARM_TFLOW_CKPT = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-flow-rx-v3-hr/best_ema.pt")
DEFAULT_POOL_384 = Path("/pool0/aetv_h3_runs/openvid_384x216_8f_pool")
DEFAULT_OUT_DIR = Path("/pool0/aetv_h3_runs/hf-sc22-tflow-rx-hr")

EVAL_HF_SCENARIOS = ("clean", "awgn6", "ota40m6", "mpp12", "mpp6", "mpp3")


@torch.no_grad()
def eval_hf_tflow_ema(
    codec: AETVH3CodecV2,
    extractor: H3V2FlowExtractor,
    refiner: H3SDTurboTemporalRefiner,
    ema_cpu: dict[str, torch.Tensor] | None,
    eval_clips: list[dict],
    device: torch.device,
    lpips_fn,
    profile_name: str = "HF-SC22",
) -> dict[str, float]:
    """Evaluate EMA weights through true NumPy `HF-SC22` modem + `apply_hf_channel`."""
    backup = {}
    if ema_cpu is not None:
        backup = {k: p.detach().cpu().clone() for k, p in refiner.named_parameters() if p.requires_grad}
        for k, p in refiner.named_parameters():
            if k in ema_cpu:
                p.copy_(ema_cpu[k].to(device=p.device, dtype=p.dtype))

    refiner.eval()
    prof = hf_video.get_profile(profile_name)

    encoded: list[tuple[torch.Tensor, int, np.ndarray]] = []
    for item in eval_clips:
        vid_u8 = item["video_u8"]  # (3, 12, 108, 192)
        gt_f = vid_u8.float().to(device) / 255.0
        n_gops = vid_u8.shape[1] // VIDEO_GOP_FRAMES
        tx_s = None
        lats = []
        for g in range(n_gops):
            gop_t = gt_f[:, g * VIDEO_GOP_FRAMES : (g + 1) * VIDEO_GOP_FRAMES].unsqueeze(0)
            y, tx_s = codec.encode_gop(gop_t, tx_state=tx_s)
            lats.append(y[0].float().cpu().numpy().astype(np.float32))
        tx_audio = hf_video.modulate_hf_gops(lats, prof, callsign="VA7HF")
        encoded.append((gt_f, n_gops, tx_audio))

    out: dict[str, float] = {}
    ps_vals, lp_vals, fl_vals = [], [], []
    for key in EVAL_HF_SCENARIOS:
        rows = []
        for idx, (gt_f, n_gops, tx_audio) in enumerate(encoded):
            rx_audio = hf_channel_sim.apply_hf_channel(tx_audio, key, seed=3000 + idx)
            try:
                res = hf_video.demodulate_hf_gops(rx_audio, prof)
                dec_n = min(len(res.gops_latents), n_gops)
                if dec_n == 0:
                    continue
                rx_s = None
                prev_z = None
                preds = []
                for gi in range(dec_n):
                    yv = torch.from_numpy(res.gops_latents[gi].reshape(1, VIDEO_LATENTS)).to(device, dtype=torch.float32)
                    wv = torch.from_numpy(res.gops_weights[gi].reshape(1, VIDEO_LATENTS)).to(device, dtype=torch.float32)
                    rb, rx_s, _, _ = codec.decode_gop(yv, wv, rx_state=rx_s)
                    wm, rf, vt = extractor.pop()
                    r108, _, prev_z = refiner.refine_gop(rb, wm, rf, vt, prev_z_ref=prev_z)
                    preds.append(r108[0].clamp(0.0, 1.0))
                rec = torch.cat(preds, dim=1)
                rows.append(compute_video_metrics(rec, gt_f[:, : rec.shape[1]], lpips_fn, VIDEO_GOP_FRAMES))
            except Exception:
                continue

        ps = float(np.mean([r["psnr"] for r in rows])) if rows else 0.0
        ss = float(np.mean([r["ssim"] for r in rows])) if rows else 0.0
        lp = float(np.mean([r["lpips"] for r in rows])) if rows else 1.0
        fl = float(np.mean([r.get("flicker_ratio", 0.9) for r in rows])) if rows else 1.5
        out[f"{key}_psnr"] = ps
        out[f"{key}_ssim"] = ss
        out[f"{key}_lpips"] = lp
        out[f"{key}_flicker"] = fl
        ps_vals.append(ps)
        lp_vals.append(lp)
        fl_vals.append(fl)

    refiner.train()
    if ema_cpu is not None:
        for k, p in refiner.named_parameters():
            if k in backup:
                p.copy_(backup[k].to(device=p.device, dtype=p.dtype))

    out["mean_psnr"] = sum(ps_vals) / max(1, len(ps_vals))
    out["mean_lpips"] = sum(lp_vals) / max(1, len(lp_vals))
    out["mean_flicker"] = sum(fl_vals) / max(1, len(fl_vals))
    out["sel_cost"] = out["mean_lpips"] + 0.15 * max(0.0, out["mean_flicker"] - 0.90)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--base-codec", type=Path, default=DEFAULT_HF_BASE_CKPT)
    ap.add_argument("--resume-from", type=Path, default=DEFAULT_WARM_TFLOW_CKPT)
    ap.add_argument("--vae-dir", type=Path, default=DEFAULT_H3_VAE_DIR)
    ap.add_argument("--eval-clips", type=Path, default=DEFAULT_EVAL_CLIPS)
    ap.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_384)
    ap.add_argument("--celebv-dir", type=Path, default=DEFAULT_CELEBV_DIR)
    ap.add_argument("--profile", type=str, default="HF-SC22")
    ap.add_argument("--celebv-frac", type=float, default=0.15)
    ap.add_argument("--n-stream-workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--d-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--step-scale", type=float, default=0.35)
    ap.add_argument("--gan-start-step", type=int, default=150)
    ap.add_argument("--gan-weight", type=float, default=0.035)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--max-eval-clips", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=450)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-hours", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    base_ckpt = torch.load(args.base_codec, map_location="cpu", weights_only=False)
    cfg = base_ckpt.get("model_config", {})
    codec = AETVH3CodecV2(
        dec_lora_rank=int(cfg.get("dec_lora_rank", 64)),
        full_encoder=bool(cfg.get("full_encoder", True)),
        vae_dir=args.vae_dir,
        load_base_weights=True,
    )
    codec.load_adapter_state_dict(base_ckpt["model_state_dict"])
    codec.h3.encoder.gradient_checkpointing = False
    codec.h3.decoder.gradient_checkpointing = False
    for p in codec.parameters():
        p.requires_grad_(False)
    codec.to_device_preserving_bf16_base(device).eval()
    extractor = H3V2FlowExtractor(codec)
    print(f"Loaded frozen HF base codec from {args.base_codec}", flush=True)

    refiner = H3SDTurboTemporalRefiner(
        lora_rank=args.lora_rank,
        step_scale=args.step_scale,
    ).to_device_preserving_bf16_base(device)
    res_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
    refiner.load_adapter_state_dict(res_ckpt["model_state_dict"])
    print(f"Warm-started TFlow-RX HR from {args.resume_from} (step={res_ckpt.get('step', '?')})", flush=True)
    refiner.unet.enable_gradient_checkpointing()
    disc = PatchGAN3DDiscriminator().to(device)

    trainable_params = [p for p in refiner.parameters() if p.requires_grad]
    opt_g = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, weight_decay=1e-4, betas=(0.5, 0.99))

    def _lr_fn(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_fn)
    ema_cpu: dict[str, torch.Tensor] = {
        k: p.detach().cpu().float().clone()
        for k, p in refiner.named_parameters()
        if p.requires_grad
    }

    hf_cfg = hf_channel_sim.DifferentiableHFConfig(
        snr_db_range=(-1.0, 16.0),
        p_clean=0.14,
        p_awgn=0.20,
        p_mpg_ota=0.24,
        p_mpp=0.28,
        p_mpd=0.14,
        p_ssb_rx_filter=0.88,
        max_residual_cfo_hz=1.8,
        qrn_prob=0.10,
    )
    channel = hf_channel_sim.DifferentiableHFVideoChannel(args.profile, cfg=hf_cfg).to(device)

    vgg_loss_fn = MultiLayerVGGPerceptualLoss().to(device).eval()
    for p in vgg_loss_fn.parameters():
        p.requires_grad_(False)
    import lpips

    lpips_loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in lpips_loss_fn.parameters():
        p.requires_grad_(False)

    eval_clips = load_eval_clips(args.eval_clips, max_clips=args.max_eval_clips)
    streamer = StreamingOpenVidPool(
        num_gops=2,
        height=216,
        width=384,
        pool_dir=args.pool_dir,
        seed_cache_dir=None,
        celebv_dir=args.celebv_dir,
        eval_path=args.eval_clips,
        celebv_frac=args.celebv_frac,
        n_stream_workers=args.n_stream_workers,
        seed=args.seed,
    )
    warm_st = streamer.wait_ready(min_batch=16, min_pool=8, timeout_s=45.0)
    print(f"StreamingOpenVidPool ready (384x216): {warm_st}", flush=True)

    history: list[dict] = []
    metrics_0 = eval_hf_tflow_ema(
        codec, extractor, refiner, ema_cpu, eval_clips, device, lpips_loss_fn, args.profile
    )
    history.append({"step": 0, **metrics_0})
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_tflow_checkpoint(args.out / "eval_step_0_ema.pt", refiner, 0, vars(args), state_override=ema_cpu)
    best_cost = float(metrics_0["sel_cost"]) if metrics_0["clean_psnr"] >= 27.5 else 1e9
    save_tflow_checkpoint(args.out / "best_ema.pt", refiner, 0, vars(args), state_override=ema_cpu)
    print(
        f"[eval step=0] cost={metrics_0['sel_cost']:.4f} mPSNR={metrics_0['mean_psnr']:.2f} "
        f"mLPIPS={metrics_0['mean_lpips']:.4f} mFlk={metrics_0['mean_flicker']:.4f} | "
        f"clean={metrics_0['clean_psnr']:.2f} ota40m6={metrics_0['ota40m6_psnr']:.2f} "
        f"mpp12={metrics_0['mpp12_psnr']:.2f} mpp3={metrics_0['mpp3_psnr']:.2f}",
        flush=True,
    )

    acc = {"loss": 0.0, "lpips": 0.0, "seam": 0.0, "d_loss": 0.0, "d_upd": 0, "n": 0}
    t0 = time.time()
    grad_accum = max(1, int(args.grad_accum))

    def _lpips_2x_fn(pf: torch.Tensor, gf: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return lpips_loss_fn(pf.float() * 2.0 - 1.0, gf.float() * 2.0 - 1.0).mean()

    def _vgg_2x_fn(p5: torch.Tensor, g5: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=p5.is_cuda):
            return vgg_loss_fn(p5, g5).float()

    def _per_gop_loss(pred108: torch.Tensor, pred2x: torch.Tensor, gt108: torch.Tensor, gt2x: torch.Tensor, b_sz: int):
        mse_108 = (pred108 - gt108).square().mean()
        charb_108 = charbonnier_loss(pred108 - gt108)
        ssim_108 = ssim_mean_loss(pred108, gt108)
        td_108 = ((pred108[:, :, 1:] - pred108[:, :, :-1]) - (gt108[:, :, 1:] - gt108[:, :, :-1])).abs().mean()
        td_2x = ((pred2x[:, :, 1:] - pred2x[:, :, :-1]) - (gt2x[:, :, 1:] - gt2x[:, :, :-1])).abs().mean()
        p_108_flat = pred108.permute(0, 2, 1, 3, 4).reshape(b_sz * VIDEO_GOP_FRAMES, 3, 108, 192)
        g_108_flat = gt108.permute(0, 2, 1, 3, 4).reshape(b_sz * VIDEO_GOP_FRAMES, 3, 108, 192)
        with torch.amp.autocast("cuda", enabled=False):
            lp_108 = lpips_loss_fn(p_108_flat * 2.0 - 1.0, g_108_flat * 2.0 - 1.0).mean()

        mse_2x = (pred2x - gt2x).square().mean()
        charb_2x = charbonnier_loss(pred2x - gt2x)
        ssim_2x = ssim_mean_loss(pred2x, gt2x)
        grad_2x = spatial_gradient_loss(pred2x, gt2x)
        dwt_2x = dwt3d_loss(pred2x, gt2x, levels=3)
        p_2x_flat = pred2x.permute(0, 2, 1, 3, 4).reshape(b_sz * VIDEO_GOP_FRAMES, 3, 216, 384)
        g_2x_flat = gt2x.permute(0, 2, 1, 3, 4).reshape(b_sz * VIDEO_GOP_FRAMES, 3, 216, 384)
        lp_2x = torch_checkpoint(_lpips_2x_fn, p_2x_flat, g_2x_flat, use_reentrant=False)
        vgg_2x = torch_checkpoint(_vgg_2x_fn, pred2x, gt2x, use_reentrant=False)
        tot = (
            (10.0 * mse_108 + 0.6 * charb_108 + 0.12 * ssim_108 + 0.08 * lp_108 + 1.00 * td_108)
            + (
                6.0 * mse_2x
                + 0.8 * charb_2x
                + 0.12 * ssim_2x
                + 0.18 * lp_2x
                + 0.10 * vgg_2x
                + 0.45 * dwt_2x
                + 0.30 * grad_2x
                + 1.20 * td_2x
            )
        )
        return tot, float(lp_2x.item())

    try:
        for step in range(1, args.steps + 1):
            refiner.train()
            opt_g.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_lp_val = 0.0
            step_seam_val = 0.0
            d_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

            for _ in range(grad_accum):
                video_2x = streamer.get_batch(args.batch, device)  # (B, 3, 8, 216, 384)
                b = video_2x.shape[0]
                v_flat = video_2x.permute(0, 2, 1, 3, 4).reshape(b * (2 * VIDEO_GOP_FRAMES), 3, 216, 384)
                v_108 = F.interpolate(v_flat, size=(108, 192), mode="area").clamp(0.0, 1.0)
                video = v_108.view(b, 2 * VIDEO_GOP_FRAMES, 3, 108, 192).permute(0, 2, 1, 3, 4).contiguous()

                cut1 = torch.zeros(b, dtype=torch.bool, device=device)
                if b >= 2:
                    cut1 = torch.rand(b, device=device) < 0.12
                    if cut1.any():
                        rolled = video.roll(1, dims=0)
                        video = torch.where(
                            cut1[:, None, None, None, None],
                            torch.cat([video[:, :, :VIDEO_GOP_FRAMES], rolled[:, :, VIDEO_GOP_FRAMES:]], dim=2),
                            video,
                        )
                        rolled_2x = video_2x.roll(1, dims=0)
                        video_2x = torch.where(
                            cut1[:, None, None, None, None],
                            torch.cat([video_2x[:, :, :VIDEO_GOP_FRAMES], rolled_2x[:, :, VIDEO_GOP_FRAMES:]], dim=2),
                            video_2x,
                        )

                with torch.no_grad():
                    tx_s = None
                    rx_s = None
                    gop_inputs = []
                    for g in range(2):
                        s_i, e_i = g * VIDEO_GOP_FRAMES, (g + 1) * VIDEO_GOP_FRAMES
                        gop = video[:, :, s_i:e_i]
                        tx_mask = None if g == 0 else torch.ones((b, 1), device=device)
                        rx_mask = None if g == 0 else (torch.rand((b, 1), device=device) >= 0.10).float()
                        y_clean, tx_s = codec.encode_gop(gop, tx_state=tx_s, state_mask=tx_mask)
                        y_ch, w_ch = channel(y_clean.float())
                        rgb_base, rx_s, _, _ = codec.decode_gop(
                            y_ch.to(y_clean.dtype),
                            w_ch.to(y_clean.dtype),
                            rx_state=rx_s,
                            state_mask=rx_mask,
                        )
                        w_main, rx_feat, vit_toks = extractor.pop()
                        z_cond = refiner.encode_latents(rgb_base)
                        gt_2x = video_2x[:, :, s_i:e_i]
                        gop_inputs.append((gop, gt_2x, rgb_base, z_cond, w_main, rx_feat, vit_toks))

                gt0, gt2x0, rb0, zc0, wm0, rf0, vt0 = gop_inputs[0]
                p108_0, p2x_0, z_last0 = refiner.refine_gop(rb0, wm0, rf0, vt0, prev_z_ref=None, z_cond_cached=zc0)
                loss0, lp0 = _per_gop_loss(p108_0, p2x_0, gt0, gt2x0, b)
                (0.5 * loss0 / grad_accum).backward()

                p108_last0 = p108_0[:, :, -1:].detach()
                p2x_last0 = p2x_0[:, :, -1:].detach()
                gt108_last0 = gt0[:, :, -1:]
                gt2x_last0 = gt2x0[:, :, -1:]

                gt1, gt2x1, rb1, zc1, wm1, rf1, vt1 = gop_inputs[1]
                keep_prev = (~cut1).float().view(b, 1) * (torch.rand((b, 1), device=device) >= 0.12).float()
                p108_1, p2x_1, _ = refiner.refine_gop(
                    rb1, wm1, rf1, vt1, prev_z_ref=z_last0, has_prev=keep_prev, z_cond_cached=zc1
                )
                loss1, lp1 = _per_gop_loss(p108_1, p2x_1, gt1, gt2x1, b)

                non_cut = (~cut1).float().view(b, 1, 1, 1)
                if (~cut1).any():
                    seam_err_108 = ((p108_1[:, :, 0] - p108_last0[:, :, 0]) - (gt1[:, :, 0] - gt108_last0[:, :, 0])).abs()
                    seam_108 = (seam_err_108 * non_cut).mean() / non_cut.mean().clamp_min(1e-4)
                    seam_err_2x = ((p2x_1[:, :, 0] - p2x_last0[:, :, 0]) - (gt2x1[:, :, 0] - gt2x_last0[:, :, 0])).abs()
                    seam_2x = (seam_err_2x * non_cut).mean() / non_cut.mean().clamp_min(1e-4)
                    seam_l = 0.5 * (seam_108 + seam_2x)
                    loss1 = loss1 + 1.50 * seam_108 + 1.50 * seam_2x
                else:
                    seam_l = p108_1.new_zeros(())

                if step >= args.gan_start_step:
                    nc5 = (~cut1).view(b, 1, 1, 1, 1)
                    fake_prev = torch.where(nc5, p2x_last0, p2x_1[:, :, 0:1].detach())
                    real_prev = torch.where(nc5, gt2x_last0, gt2x1[:, :, 0:1])
                    fake_5f = torch.cat([fake_prev, p2x_1], dim=2)
                    real_5f = torch.cat([real_prev, gt2x1], dim=2)
                    loss1 = loss1 + args.gan_weight * disc.g_hinge_loss(disc(fake_5f))
                    d_pairs.append((real_5f.detach(), fake_5f.detach()))

                (0.5 * loss1 / grad_accum).backward()
                step_loss_val += 0.5 * float(loss0.item() + loss1.item()) / grad_accum
                step_lp_val += 0.5 * (lp0 + lp1) / grad_accum
                step_seam_val += float(seam_l.item()) / grad_accum

            gn = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            if torch.isfinite(gn):
                opt_g.step()
                with torch.no_grad():
                    d_ema = min(args.ema_decay, 1.0 - 1.0 / float(25 + step))
                    for k, p in refiner.named_parameters():
                        if k in ema_cpu:
                            ema_cpu[k].mul_(d_ema).add_(p.detach().cpu().float(), alpha=1.0 - d_ema)
            opt_g.zero_grad(set_to_none=True)
            sched_g.step()

            d_loss_val = 0.0
            if d_pairs:
                d_losses = [disc.d_hinge_loss(disc(rf), disc(ff)) for rf, ff in d_pairs]
                d_loss = torch.stack(d_losses).mean()
                d_loss_val = float(d_loss.item())
                if d_loss_val > 0.15:
                    opt_d.zero_grad(set_to_none=True)
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
                    opt_d.step()
                    opt_d.zero_grad(set_to_none=True)
                    acc["d_upd"] += 1

            acc["loss"] += step_loss_val
            acc["lpips"] += step_lp_val
            acc["seam"] += step_seam_val
            acc["d_loss"] += d_loss_val
            acc["n"] += 1

            time_up = args.max_hours > 0.0 and (time.time() - t0) >= args.max_hours * 3600.0
            is_final = (step == args.steps) or time_up

            if step % args.log_every == 0 or is_final:
                dt = time.time() - t0
                sps = step / max(dt, 1e-3)
                peak_g = torch.cuda.max_memory_allocated() / 1024**3
                print(
                    f"step {step:4d}/{args.steps} loss={acc['loss']/acc['n']:.4f} "
                    f"lp={acc['lpips']/acc['n']:.4f} seam={acc['seam']/acc['n']:.4f} "
                    f"disc3d={acc['d_loss']/acc['n']:.3f} (upd={acc['d_upd']}/{acc['n']}) "
                    f"lr={sched_g.get_last_lr()[0]:.1e} ({sps:.2f} st/s, {dt:.0f}s, {peak_g:.1f}G) "
                    f"{streamer.stats()}",
                    flush=True,
                )
                acc = {"loss": 0.0, "lpips": 0.0, "seam": 0.0, "d_loss": 0.0, "d_upd": 0, "n": 0}

            if step % args.eval_every == 0 or is_final:
                metrics = eval_hf_tflow_ema(
                    codec, extractor, refiner, ema_cpu, eval_clips, device, lpips_loss_fn, args.profile
                )
                save_tflow_checkpoint(args.out / "latest_ema.pt", refiner, step, vars(args), state_override=ema_cpu)
                tag = ""
                if metrics["clean_psnr"] >= 27.5 and metrics["sel_cost"] < best_cost:
                    best_cost = metrics["sel_cost"]
                    save_tflow_checkpoint(args.out / "best_ema.pt", refiner, step, vars(args), state_override=ema_cpu)
                    tag = " [NEW BEST]"
                history.append({"step": step, **metrics})
                (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                print(
                    f"[eval step={step}]{tag} cost={metrics['sel_cost']:.4f} (best={best_cost:.4f}) "
                    f"mPSNR={metrics['mean_psnr']:.2f} mLPIPS={metrics['mean_lpips']:.4f} mFlk={metrics['mean_flicker']:.4f} | "
                    f"clean={metrics['clean_psnr']:.2f} ota40m6={metrics['ota40m6_psnr']:.2f} "
                    f"mpp12={metrics['mpp12_psnr']:.2f} mpp3={metrics['mpp3_psnr']:.2f}",
                    flush=True,
                )
            if time_up:
                print(f"Reached --max-hours={args.max_hours:.2f}h at step={step}; exiting cleanly.", flush=True)
                break
    finally:
        extractor.remove()
        streamer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
