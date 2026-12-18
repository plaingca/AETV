#!/usr/bin/env python3
"""End-to-end fine-tuning of AETVH3CodecV2 (`H3-V2 Sharp`) over DifferentiableHFVideoChannel (HF-SC22)."""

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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetv import hf_channel_sim, hf_video
from aetv.bbfm_video import VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_LATENTS, VIDEO_WIDTH
from aetv.models import MultiLayerVGGPerceptualLoss
from aetv.openvid_streamer import DEFAULT_CELEBV_DIR, StreamingOpenVidPool
from aetv.v9_h3 import DEFAULT_H3_VAE_DIR
from aetv.v9_h3_v2 import AETVH3CodecV2, H3_V2_ARCHITECTURE
from scripts.bench_bbfm_video import DEFAULT_EVAL_CLIPS, load_eval_clips
from scripts.train_bbfm_h3_v2 import save_adapter_checkpoint, ssim_mean_loss
from scripts.train_bbfm_video import charbonnier_loss, dwt3d_loss, spatial_gradient_loss, temporal_losses

DEFAULT_WARM_CKPT = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-sharp/best_ema.pt")
DEFAULT_DISK_POOL = Path("/pool0/aetv_h3_runs/openvid_384x216_8f_pool")
DEFAULT_OUT_DIR = Path("/pool0/aetv_h3_runs/hf-sc22-h3-v2")

EVAL_HF_SCENARIOS = ("clean", "awgn12", "awgn6", "ota40m6", "mpp12", "mpp6", "mpd12")
EVAL_WEIGHTS = {
    "clean": 0.15,
    "awgn12": 0.15,
    "awgn6": 0.15,
    "ota40m6": 0.15,
    "mpp12": 0.15,
    "mpp6": 0.15,
    "mpd12": 0.10,
}


class Disk8FrameDownsampleDataset(Dataset):
    """Stream 8-frame 384x216 uint8 clips from local disk pool and downsample to 192x108."""

    def __init__(self, pool_dir: Path, seed: int = 20261217):
        self.files = sorted(pool_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt clips in {pool_dir}")
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return 100_000_000

    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(8):
            path = self.files[self.rng.randrange(len(self.files))]
            try:
                t = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(t, dict):
                    t = t.get("video_u8", t.get("video"))
                if not isinstance(t, torch.Tensor) or t.shape[0] != 3 or t.shape[1] < 8:
                    continue
                x = t[:, :8].float() / 255.0  # (3, 8, H, W)
                if x.shape[2] != VIDEO_HEIGHT or x.shape[3] != VIDEO_WIDTH:
                    x = F.interpolate(
                        x.permute(1, 0, 2, 3),
                        size=(VIDEO_HEIGHT, VIDEO_WIDTH),
                        mode="area",
                    ).permute(1, 0, 2, 3)
                return x.contiguous()
            except Exception:
                continue
        raise RuntimeError(f"Failed loading valid clip from {len(self.files)} files")


@torch.no_grad()
def evaluate_real_hf_modem(
    model: AETVH3CodecV2,
    ema_cpu: dict[str, torch.Tensor] | None,
    eval_clips: list[dict],
    device: torch.device,
    profile_name: str = "HF-SC22",
    lpips_fn=None,
) -> dict[str, float]:
    """Evaluate EMA weights over true NumPy `hf_video` + `hf_channel_sim`."""
    backup = None
    if ema_cpu is not None:
        backup = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
        for k, p in model.named_parameters():
            if k in ema_cpu:
                p.copy_(ema_cpu[k].to(device=p.device, dtype=p.dtype))

    was_training = model.training
    model.eval()
    old_enc_gc = model.h3.encoder.gradient_checkpointing
    old_dec_gc = model.h3.decoder.gradient_checkpointing
    model.h3.encoder.gradient_checkpointing = False
    model.h3.decoder.gradient_checkpointing = False

    prof = hf_video.get_profile(profile_name)
    encoded_clips: list[tuple[torch.Tensor, int, np.ndarray]] = []
    for item in eval_clips:
        vid_u8 = item["video_u8"]  # (3, 12, 108, 192)
        gt_f = vid_u8.float().to(device) / 255.0
        n_gops = vid_u8.shape[1] // VIDEO_GOP_FRAMES
        tx_state = None
        lats = []
        for g in range(n_gops):
            gop_t = gt_f[:, g * VIDEO_GOP_FRAMES : (g + 1) * VIDEO_GOP_FRAMES].unsqueeze(0)
            y, tx_state = model.encode_gop(gop_t, tx_state=tx_state)
            lats.append(y[0].float().cpu().numpy().astype(np.float32))
        tx_audio = hf_video.modulate_hf_gops(lats, prof, callsign="VA7HF")
        encoded_clips.append((gt_f, n_gops, tx_audio))

    metrics: dict[str, float] = {}
    lp_means: list[float] = []
    for key in EVAL_HF_SCENARIOS:
        psnrs: list[float] = []
        lps: list[float] = []
        gops_ok = 0
        gops_exp = 0
        for idx, (gt_f, n_gops, tx_audio) in enumerate(encoded_clips):
            gops_exp += n_gops
            rx_audio = hf_channel_sim.apply_hf_channel(tx_audio, key, seed=2000 + idx)
            try:
                res = hf_video.demodulate_hf_gops(rx_audio, prof)
                dec_n = min(len(res.gops_latents), n_gops)
                gops_ok += dec_n
                if dec_n == 0:
                    psnrs.append(0.0)
                    continue
                rx_state = None
                preds = []
                for gi in range(dec_n):
                    yv = torch.from_numpy(res.gops_latents[gi].reshape(1, VIDEO_LATENTS)).to(device, dtype=torch.float32)
                    wv = torch.from_numpy(res.gops_weights[gi].reshape(1, VIDEO_LATENTS)).to(device, dtype=torch.float32)
                    rgb_g, rx_state, _, _ = model.decode_gop(yv, wv, rx_state=rx_state)
                    preds.append(rgb_g[0].clamp(0.0, 1.0))
                rec = torch.cat(preds, dim=1)
                gt_c = gt_f[:, : rec.shape[1]]
                mse = float((rec - gt_c).square().mean().item())
                psnrs.append(10.0 * math.log10(1.0 / max(mse, 1e-10)))
                if lpips_fn is not None:
                    rf = rec.permute(1, 0, 2, 3) * 2.0 - 1.0
                    tf = gt_c.permute(1, 0, 2, 3) * 2.0 - 1.0
                    lps.append(float(lpips_fn(rf, tf).mean().item()))
            except Exception:
                psnrs.append(0.0)
        metrics[f"{key}_psnr"] = float(np.mean(psnrs))
        metrics[f"{key}_acq"] = float(gops_ok / max(gops_exp, 1))
        if lps:
            lp_v = float(np.mean(lps))
            metrics[f"{key}_lpips"] = lp_v
            lp_means.append(lp_v)

    weighted_psnr = sum(EVAL_WEIGHTS[k] * metrics[f"{k}_psnr"] for k in EVAL_HF_SCENARIOS)
    metrics["weighted_psnr"] = weighted_psnr
    if lp_means:
        mean_lp = float(np.mean(lp_means))
        metrics["mean_lpips"] = mean_lp
        metrics["score"] = weighted_psnr - 12.0 * mean_lp
    else:
        metrics["score"] = weighted_psnr

    model.h3.encoder.gradient_checkpointing = old_enc_gc
    model.h3.decoder.gradient_checkpointing = old_dec_gc
    if was_training:
        model.train()
    if backup is not None:
        for k, p in model.named_parameters():
            if k in backup:
                p.copy_(backup[k].to(device=p.device, dtype=p.dtype))
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warm-ckpt", type=Path, default=DEFAULT_WARM_CKPT)
    ap.add_argument("--vae-dir", type=Path, default=DEFAULT_H3_VAE_DIR)
    ap.add_argument("--pool-dir", type=Path, default=DEFAULT_DISK_POOL)
    ap.add_argument("--eval-clips", type=Path, default=DEFAULT_EVAL_CLIPS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--profile", type=str, default="HF-SC22")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--min-lr", type=float, default=4e-6)
    ap.add_argument("--warmup-opt", type=int, default=25)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=40)
    ap.add_argument("--max-eval-clips", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--use-streamer", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--celebv-frac", type=float, default=0.15)
    ap.add_argument("--n-stream-workers", type=int, default=8)
    ap.add_argument("--mse-weight", type=float, default=28.0)
    ap.add_argument("--lpips-weight", type=float, default=0.08)
    ap.add_argument("--vgg-weight", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    warm_pl = torch.load(args.warm_ckpt, map_location="cpu", weights_only=False)
    mcfg = warm_pl.get("model_config", {})
    model = AETVH3CodecV2(
        dec_lora_rank=int(mcfg.get("dec_lora_rank", 64)),
        full_encoder=bool(mcfg.get("full_encoder", True)),
        vae_dir=args.vae_dir,
        load_base_weights=True,
    )
    model.load_adapter_state_dict(warm_pl["model_state_dict"])
    model.to_device_preserving_bf16_base(device)
    print(f"Warm-started HF-H3-V2 from {args.warm_ckpt} (step={warm_pl.get('step')})", flush=True)

    # Trainable parameter groups (uniform cosine schedule scaled cleanly from --lr)
    wide_params = list(model.tx_wide.parameters()) + list(model.rx_wide.parameters())
    enh_params = list(model.px_enhancer.parameters())
    v1_params = (
        list(model.tx_proj.parameters())
        + list(model.global_encoder.parameters())
        + list(model.rx_denoiser.parameters())
        + [p for p in model.px_refiner.parameters() if p.requires_grad]
    )
    enc_params = [p for p in model.h3.encoder.parameters() if p.requires_grad] + [
        p for p in model.h3.quant_conv.parameters() if p.requires_grad
    ]
    dec_params = [p for p in model.h3.decoder.parameters() if p.requires_grad] + [
        p for p in model.h3.post_quant_conv.parameters() if p.requires_grad
    ]
    param_groups = [wide_params, enh_params, v1_params, enc_params, dec_params]
    optimizer = torch.optim.AdamW(
        [
            {"params": wide_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": enh_params,  "lr": args.lr, "weight_decay": 1e-4},
            {"params": v1_params,   "lr": args.lr * 0.6, "weight_decay": 1e-4},
            {"params": enc_params,  "lr": args.lr * 0.4, "weight_decay": 1e-4},
            {"params": dec_params,  "lr": args.lr * 0.6, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.99),
    )

    opt_steps = max(1, args.steps // args.accum)
    min_ratio = args.min_lr / max(args.lr, 1e-12)

    def lr_lambda(opt_idx: int) -> float:
        w = max(1, min(args.warmup_opt, opt_steps // 4))
        if opt_idx < w:
            return float(opt_idx + 1) / float(w)
        prog = float(opt_idx - w) / float(max(1, opt_steps - w))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda] * 5)

    ema_cpu: dict[str, torch.Tensor] = {
        k: p.detach().cpu().float().clone()
        for k, p in model.named_parameters()
        if p.requires_grad
    }

    hf_cfg = hf_channel_sim.DifferentiableHFConfig(
        snr_db_range=(-2.0, 16.0),
        p_clean=0.12,
        p_awgn=0.20,
        p_mpg_ota=0.24,
        p_mpp=0.30,
        p_mpd=0.14,
        p_ssb_rx_filter=0.88,
        max_residual_cfo_hz=1.8,
        qrn_prob=0.12,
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
    streamer = None
    data_iter = None
    if args.use_streamer:
        streamer = StreamingOpenVidPool(
            num_gops=2,
            height=216,
            width=384,
            pool_dir=args.pool_dir,
            seed_cache_dir=None,
            celebv_dir=DEFAULT_CELEBV_DIR,
            eval_path=args.eval_clips,
            celebv_frac=args.celebv_frac,
            n_stream_workers=args.n_stream_workers,
            seed=args.seed,
        )
        warm_st = streamer.wait_ready(min_batch=16, min_pool=8, timeout_s=45.0)
        print(f"StreamingOpenVidPool ready (384x216->192x108): {warm_st}", flush=True)
    else:
        ds = Disk8FrameDownsampleDataset(args.pool_dir, seed=args.seed)
        loader = DataLoader(
            ds,
            batch_size=args.batch,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )
        data_iter = iter(loader)

    # Step 0 baseline evaluation
    base_metrics = evaluate_real_hf_modem(model, ema_cpu, eval_clips, device, args.profile, lpips_fn=lpips_loss_fn)
    best_score = base_metrics["score"]
    save_adapter_checkpoint(
        args.out / "best_ema.pt",
        model,
        0,
        vars(args),
        state_override={**model.adapter_state_dict(bf16=False), **ema_cpu},
    )
    save_adapter_checkpoint(args.out / "latest_ema.pt", model, 0, vars(args),
                            state_override={**model.adapter_state_dict(bf16=False), **ema_cpu})
    log_path = args.out / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"event": "eval", "step": 0, **base_metrics}) + "\n")
    print(
        f"[eval step=0] score={best_score:.3f} wpsnr={base_metrics['weighted_psnr']:.2f} lp={base_metrics.get('mean_lpips', 0.0):.4f} | "
        f"clean={base_metrics['clean_psnr']:.2f} awgn6={base_metrics['awgn6_psnr']:.2f} ota40m6={base_metrics['ota40m6_psnr']:.2f} "
        f"mpp12={base_metrics['mpp12_psnr']:.2f} mpp6={base_metrics['mpp6_psnr']:.2f} mpd12={base_metrics['mpd12_psnr']:.2f}",
        flush=True,
    )

    n_gops = 2
    n_frames = n_gops * VIDEO_GOP_FRAMES
    optimizer.zero_grad(set_to_none=True)
    opt_count = 0
    acc = {"loss": 0.0, "psnr": 0.0, "lpips": 0.0, "pwr_err": 0.0, "n": 0}
    t0 = time.time()

    try:
        for step in range(1, args.steps + 1):
            model.train()
            if streamer is not None:
                raw_hr = streamer.get_batch(args.batch, device)  # (B, 3, 8, 216, 384)
                b = raw_hr.shape[0]
                v_flat = raw_hr.permute(0, 2, 1, 3, 4).reshape(b * n_frames, 3, 216, 384)
                v_108 = F.interpolate(v_flat, size=(VIDEO_HEIGHT, VIDEO_WIDTH), mode="area").clamp(0.0, 1.0)
                video = v_108.view(b, n_frames, 3, VIDEO_HEIGHT, VIDEO_WIDTH).permute(0, 2, 1, 3, 4).contiguous()
            else:
                assert data_iter is not None
                video = next(data_iter).to(device, non_blocking=True)
                b = video.shape[0]

            # Occasional scene cut on GOP 1 (12%)
            cuts = torch.zeros(b, dtype=torch.bool, device=device)
            if b >= 2:
                cuts = torch.rand(b, device=device) < 0.12
                if cuts.any():
                    rolled = video.roll(1, dims=0)
                    video = torch.where(
                        cuts[:, None, None, None, None],
                        torch.cat([video[:, :, :VIDEO_GOP_FRAMES], rolled[:, :, VIDEO_GOP_FRAMES:]], dim=2),
                        video,
                    )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tx_state = None
                rx_state = None
                rgbs_out = []
                v1s_out = []
                gates_lat = []
                gates_px = []
                loss_z0 = video.new_zeros((), dtype=torch.float32)
                loss_pwr = video.new_zeros((), dtype=torch.float32)
                rx_mask_g1 = (torch.rand((b, 1), device=device) >= 0.10).float()

                for g in range(n_gops):
                    gop = video[:, :, g * VIDEO_GOP_FRAMES : (g + 1) * VIDEO_GOP_FRAMES]
                    tx_mask = None if g == 0 else torch.ones((b, 1), device=device)
                    rx_mask = None if g == 0 else rx_mask_g1

                    y_clean, tx_state, z0_gt, _ = model.encode_gop(
                        gop, tx_state=tx_state, state_mask=tx_mask, return_latents=True
                    )
                    # Keep TX RMS calibrated around unit power for HF CFR thresholds
                    loss_pwr = loss_pwr + (y_clean.float().square().mean() - 1.0).square() / n_gops

                    # Exact HF SC-FDE differentiable channel (runs internally in FP32)
                    y_ch, w_ch = channel(y_clean.float())

                    rgb_g, rx_state, g_lat, g_px, z0_cold, _, v1_g = model.decode_gop(
                        y_ch.to(y_clean.dtype),
                        w_ch.to(y_clean.dtype),
                        rx_state=rx_state,
                        state_mask=rx_mask,
                        detach_state=False,
                        return_latents=True,
                        return_v1=True,
                    )
                    rgbs_out.append(rgb_g)
                    v1s_out.append(v1_g)
                    gates_lat.append(g_lat)
                    gates_px.append(g_px)
                    loss_z0 = loss_z0 + (z0_cold.float() - z0_gt.float()).square().mean() / n_gops

                rgb_pred = torch.cat(rgbs_out, dim=2)
                v1_pred = torch.cat(v1s_out, dim=2)

                diff = rgb_pred.float() - video.float()
                mse_per = diff.square().mean(dim=(1, 2, 3, 4))
                mse = mse_per.mean()
                log_mse = torch.log(mse_per / 0.002 + 1.0).mean()
                charb = charbonnier_loss(diff)
                ssim_l = ssim_mean_loss(rgb_pred.float(), video.float())
                grad = spatial_gradient_loss(rgb_pred.float(), video.float())
                dwt = dwt3d_loss(rgb_pred, video, levels=3)
                vgg = vgg_loss_fn(rgb_pred, video)
                if args.lpips_weight > 0.0:
                    p_f = rgb_pred.float().clamp(0.0, 1.0).permute(0, 2, 1, 3, 4).reshape(b * n_frames, 3, VIDEO_HEIGHT, VIDEO_WIDTH)
                    t_f = video.float().clamp(0.0, 1.0).permute(0, 2, 1, 3, 4).reshape(b * n_frames, 3, VIDEO_HEIGHT, VIDEO_WIDTH)
                    with torch.amp.autocast("cuda", enabled=False):
                        lpips_l = lpips_loss_fn(p_f * 2.0 - 1.0, t_f * 2.0 - 1.0).mean()
                else:
                    lpips_l = rgb_pred.new_zeros((), dtype=torch.float32)

                v1_diff = v1_pred.float() - video.float()
                v1_mse = v1_diff.square().mean()
                v1_charb = charbonnier_loss(v1_diff)

                # Temporal seam & gate supervision across GOP boundary
                nc = (~cuts).float().view(b, 1, 1, 1)
                t_idx = VIDEO_GOP_FRAMES
                s_err = (
                    (rgb_pred[:, :, t_idx].float() - rgb_pred[:, :, t_idx - 1].float())
                    - (video[:, :, t_idx].float() - video[:, :, t_idx - 1].float())
                ).abs()
                loss_seam = (s_err * nc).mean()

                gl = gates_lat[1].mean(dim=(1, 2, 3))
                gp = gates_px[1].mean(dim=(1, 2, 3, 4))
                tgt = (~cuts).float() * rx_mask_g1.squeeze(1)
                w_cut = torch.where(cuts, torch.full_like(tgt, 4.0), torch.ones_like(tgt))
                loss_gate = 0.5 * (((gl - tgt).abs() + (gp - tgt).abs()) * w_cut).mean()

                d_l1, bnd_a_l1 = temporal_losses(rgb_pred.float(), video.float(), VIDEO_GOP_FRAMES)

                total_loss = (
                    args.mse_weight * mse
                    + 0.12 * log_mse
                    + 1.0 * charb
                    + 0.25 * ssim_l
                    + 0.03 * grad
                    + 0.06 * dwt
                    + args.vgg_weight * vgg
                    + args.lpips_weight * lpips_l
                    + 0.35 * d_l1
                    + 1.50 * loss_seam
                    + 0.35 * bnd_a_l1
                    + 0.10 * loss_gate
                    + 0.02 * loss_z0
                    + 0.02 * loss_pwr
                    + 0.02 * (15.0 * v1_mse + 0.5 * v1_charb)
                )

            if not torch.isfinite(total_loss):
                print(f"WARNING: non-finite loss at step {step}, skipping", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            (total_loss / args.accum).backward()
            if step % args.accum == 0:
                all_finite = True
                for grp in param_groups:
                    gn = torch.nn.utils.clip_grad_norm_(grp, max_norm=1.0)
                    if not torch.isfinite(gn):
                        all_finite = False
                if all_finite:
                    optimizer.step()
                    opt_count += 1
                    d_ema = min(args.ema_decay, 1.0 - 1.0 / float(25 + opt_count))
                    with torch.no_grad():
                        for k, p in model.named_parameters():
                            if k in ema_cpu:
                                ema_cpu[k].mul_(d_ema).add_(p.detach().cpu().float(), alpha=1.0 - d_ema)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            psnr_val = 10.0 * math.log10(1.0 / max(float(mse.item()), 1e-10))
            acc["loss"] += float(total_loss.item())
            acc["psnr"] += psnr_val
            acc["lpips"] += float(lpips_l.item())
            acc["pwr_err"] += float(loss_pwr.item())
            acc["n"] += 1

            if step % args.log_every == 0:
                dt = time.time() - t0
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                l_avg = acc["loss"] / acc["n"]
                p_avg = acc["psnr"] / acc["n"]
                lp_avg = acc["lpips"] / acc["n"]
                pe_avg = acc["pwr_err"] / acc["n"]
                lr_now = optimizer.param_groups[0]["lr"]
                st_str = f" {streamer.stats()}" if streamer is not None else ""
                print(
                    f"step={step:4d}/{args.steps} loss={l_avg:.4f} psnr={p_avg:.2f}dB lp={lp_avg:.4f} "
                    f"pwr_err={pe_avg:.4f} lr={lr_now:.2e} vram={vram_gb:.2f}GB ({dt:.1f}s){st_str}",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as fp:
                    fp.write(
                        json.dumps(
                            {
                                "event": "train",
                                "step": step,
                                "loss": round(l_avg, 5),
                                "psnr": round(p_avg, 3),
                                "lpips": round(lp_avg, 4),
                                "pwr_err": round(pe_avg, 5),
                                "lr": lr_now,
                                "vram_gb": round(vram_gb, 2),
                            }
                        )
                        + "\n"
                    )
                acc = {"loss": 0.0, "psnr": 0.0, "lpips": 0.0, "pwr_err": 0.0, "n": 0}
                t0 = time.time()

            if step % args.eval_every == 0 or step == args.steps:
                metrics = evaluate_real_hf_modem(
                    model, ema_cpu, eval_clips, device, args.profile, lpips_fn=lpips_loss_fn
                )
                save_adapter_checkpoint(
                    args.out / "latest_ema.pt",
                    model,
                    step,
                    vars(args),
                    state_override={**model.adapter_state_dict(bf16=False), **ema_cpu},
                )
                is_best = metrics["score"] > best_score
                if is_best:
                    best_score = metrics["score"]
                    save_adapter_checkpoint(
                        args.out / "best_ema.pt",
                        model,
                        step,
                        vars(args),
                        state_override={**model.adapter_state_dict(bf16=False), **ema_cpu},
                    )
                with log_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps({"event": "eval", "step": step, "is_best": is_best, **metrics}) + "\n")
                print(
                    f"[eval step={step}] score={metrics['score']:.3f} (best={best_score:.3f}, new_best={is_best}) "
                    f"wpsnr={metrics['weighted_psnr']:.2f} lp={metrics.get('mean_lpips', 0.0):.4f} | "
                    f"clean={metrics['clean_psnr']:.2f} awgn6={metrics['awgn6_psnr']:.2f} "
                    f"ota40m6={metrics['ota40m6_psnr']:.2f} mpp12={metrics['mpp12_psnr']:.2f} "
                    f"mpp6={metrics['mpp6_psnr']:.2f} mpd12={metrics['mpd12_psnr']:.2f}",
                    flush=True,
                )
    finally:
        if streamer is not None:
            streamer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
