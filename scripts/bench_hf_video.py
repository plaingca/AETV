#!/usr/bin/env python3
"""Zero-shot benchmark of H3-V2 Sharp + TFlow-RX V3-HR over Origin Band W vs HF-SC22 vs HF-SC24."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import signal
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetv import hf_channel_sim, hf_video, modem
from aetv.bbfm_video import H3BBFMCodec, VIDEO_GOP_FRAMES, VIDEO_LATENTS, load_video_codec
from aetv.h3_rx_flow import H3SDTurboTemporalRefiner, H3V2FlowExtractor
from scripts.bench_bbfm_video import DEFAULT_EVAL_CLIPS, compute_video_metrics, load_eval_clips

DEFAULT_V2_SHARP = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-sharp/best_ema.pt")
DEFAULT_TFLOW_V3_HR = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-flow-rx-v3-hr/best_ema.pt")
DEFAULT_OUT_JSON = Path(
    "/home/plaing/.gemini/antigravity/brain/52787266-c1ff-4dd0-8a97-1d57b1a791b1/scratch/hf_zeroshot_bench.json"
)

SUITE_A_AVG_SNR = [
    "clean",
    "awgn12",
    "awgn6",
    "awgn3",
    "awgn0",
    "mpg12",
    "ota40m6",
    "mpp12",
    "mpp6",
    "mpp3",
    "mpd12",
]

SUITE_B_PEP_SPECS = [
    ("pep16_awgn",   hf_channel_sim.HFChannelEvalProfile("pep16_awgn",   "PEP16 AWGN",   16.0, 0.0,  0.0)),
    ("pep12_awgn",   hf_channel_sim.HFChannelEvalProfile("pep12_awgn",   "PEP12 AWGN",   12.0, 0.0,  0.0)),
    ("pep16_mpg",    hf_channel_sim.HFChannelEvalProfile("pep16_mpg",    "PEP16 MPG",    16.0, 0.1,  0.5)),
    ("pep12_ota40m", hf_channel_sim.HFChannelEvalProfile("pep12_ota40m", "PEP12 OTA40m", 12.0, 0.24, 0.6)),
    ("pep16_mpp",    hf_channel_sim.HFChannelEvalProfile("pep16_mpp",    "PEP16 MPP",    16.0, 1.0,  2.0)),
    ("pep12_mpp",    hf_channel_sim.HFChannelEvalProfile("pep12_mpp",    "PEP12 MPP",    12.0, 1.0,  2.0)),
    ("pep16_mpd",    hf_channel_sim.HFChannelEvalProfile("pep16_mpd",    "PEP16 MPD",    16.0, 2.0,  4.0)),
]


def _measure_papr_db(tx_audio: np.ndarray, active_start: int, active_end: int) -> tuple[float, float]:
    seg = np.asarray(tx_audio[active_start:active_end], dtype=np.float64)
    env = np.abs(signal.hilbert(seg))
    env_rms = float(np.sqrt(np.mean(env ** 2)))
    papr9995 = 20.0 * np.log10(float(np.percentile(env, 99.95)) / max(env_rms, 1e-12))
    avg_watts = 100.0 * (10.0 ** (-papr9995 / 10.0))
    return papr9995, avg_watts


def _decode_gops_v2_and_tflow(
    v2_wrap: H3BBFMCodec,
    ext: H3V2FlowExtractor,
    refiner: H3SDTurboTemporalRefiner,
    gops_y: list[np.ndarray],
    gops_w: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    v2_wrap.reset()
    v2_frames = []
    fl_frames = []
    prev_z = None
    for y_rx, w_rx in zip(gops_y, gops_w):
        yv = torch.from_numpy(np.ascontiguousarray(y_rx.reshape(1, VIDEO_LATENTS))).to(v2_wrap.device, dtype=torch.float32)
        wv = torch.from_numpy(np.ascontiguousarray(w_rx.reshape(1, VIDEO_LATENTS))).to(v2_wrap.device, dtype=torch.float32)
        with torch.inference_mode():
            rb, v2_wrap._rx_state, _, _ = v2_wrap.codec.decode_gop(yv, wv, rx_state=v2_wrap._rx_state)
            wm, rf, vt = ext.pop()
            r108, _, prev_z = refiner.refine_gop(rb, wm, rf, vt, prev_z_ref=prev_z)
        v2_frames.append(rb[0].clamp(0.0, 1.0))     # (3, 4, 108, 192)
        fl_frames.append(r108[0].clamp(0.0, 1.0))   # (3, 4, 108, 192)
    return torch.cat(v2_frames, dim=1), torch.cat(fl_frames, dim=1)


def _modulate_for_waveform(wf_name: str, gops_lat: list[np.ndarray]) -> tuple[np.ndarray, int, int]:
    if wf_name == "Origin-W":
        tx = modem.modulate_gop_stream(gops_lat, mode_name="V1", callsign="VA7HF")
        p0 = 800 + 2000 + 1600
        p1 = len(tx) - 800
        return tx, p0, p1
    prof = hf_video.get_profile(wf_name)
    tx = hf_video.modulate_hf_gops(gops_lat, prof, callsign="VA7HF")
    p0 = 800 + prof.preamble_samples + prof.header_samples
    p1 = len(tx) - 800
    return tx, p0, p1


def _demodulate_for_waveform(
    wf_name: str, rx_audio: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    if wf_name == "Origin-W":
        res = modem.demodulate_gop_stream(rx_audio, band="W")
        return res.gops_latents, res.gops_weights, float(res.snr_db)
    prof = hf_video.get_profile(wf_name)
    res = hf_video.demodulate_hf_gops(rx_audio, prof)
    return res.gops_latents, res.gops_weights, float(res.snr_db)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2", type=Path, default=DEFAULT_V2_SHARP)
    ap.add_argument("--tflow", type=Path, default=DEFAULT_TFLOW_V3_HR)
    ap.add_argument("--eval-clips", type=Path, default=DEFAULT_EVAL_CLIPS)
    ap.add_argument("--max-clips", type=int, default=6)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    clips = load_eval_clips(args.eval_clips, max_clips=args.max_clips)
    v2_wrap = load_video_codec(checkpoint=args.v2, device="cuda")
    assert isinstance(v2_wrap, H3BBFMCodec)
    ext = H3V2FlowExtractor(v2_wrap.codec)
    refiner = H3SDTurboTemporalRefiner(lora_rank=32, step_scale=0.35).to_device_preserving_bf16_base("cuda").eval()
    pl = torch.load(args.tflow, map_location="cpu", weights_only=False)
    refiner.load_adapter_state_dict(pl["model_state_dict"])

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(v2_wrap.device).eval()

    # Encode all clips once and generate TX audio for each waveform
    waveforms = ["Origin-W", "HF-SC22", "HF-SC24"]
    encoded: list[dict] = []
    papr_stats: dict[str, dict[str, float]] = {wf: {"paprs": [], "watts": []} for wf in waveforms}

    for item in clips:
        vid_u8 = item["video_u8"]  # (3, 12, 108, 192)
        frames_np = vid_u8.permute(1, 2, 3, 0).numpy()
        n_gops = frames_np.shape[0] // VIDEO_GOP_FRAMES
        v2_wrap.reset()
        lats = [v2_wrap.encode_gop(frames_np[g * VIDEO_GOP_FRAMES : (g + 1) * VIDEO_GOP_FRAMES]) for g in range(n_gops)]
        tx_map = {}
        pep_map = {}
        for wf in waveforms:
            tx, p0, p1 = _modulate_for_waveform(wf, lats)
            papr_db, watts = _measure_papr_db(tx, p0, p1)
            papr_stats[wf]["paprs"].append(papr_db)
            papr_stats[wf]["watts"].append(watts)
            tx_map[wf] = tx
            pep_map[wf] = hf_channel_sim.normalize_to_pep(tx).astype(np.float32)
        encoded.append({
            "name": item["name"],
            "gt_t": vid_u8.float().to(v2_wrap.device) / 255.0,
            "n_gops": n_gops,
            "tx": tx_map,
            "tx_pep": pep_map,
        })

    wf_power = {
        wf: {
            "papr9995_db": round(float(np.mean(papr_stats[wf]["paprs"])), 2),
            "avg_watts_at_100w_pep": round(float(np.mean(papr_stats[wf]["watts"])), 1),
        }
        for wf in waveforms
    }
    print("\n=== TX Envelope PAPR (99.95%) & 100 W PEP Radiated Power ===", flush=True)
    for wf, st in wf_power.items():
        print(f"  {wf:<10s}: PAPR99.95={st['papr9995_db']:5.2f} dB -> {st['avg_watts_at_100w_pep']:5.1f} W avg / 100 W PEP", flush=True)

    # Evaluate Suites A & B
    all_scenarios: list[tuple[str, str, hf_channel_sim.HFChannelEvalProfile, bool]] = []
    for key in SUITE_A_AVG_SNR:
        all_scenarios.append(("suite_a_avg_snr", key, hf_channel_sim.HF_EVAL_PROFILES[key], False))
    for key, cfg in SUITE_B_PEP_SPECS:
        all_scenarios.append(("suite_b_equal_pep", key, cfg, True))

    results: dict[str, dict[str, dict]] = {"suite_a_avg_snr": {}, "suite_b_equal_pep": {}}

    for suite, sc_name, sc_cfg, is_pep in all_scenarios:
        results[suite][sc_name] = {}
        print(f"\n--- [{suite}] {sc_name} ---", flush=True)
        for wf in waveforms:
            v2_rows, fl_rows, snr_reports = [], [], []
            gops_ok = 0
            gops_exp = 0
            for idx, clip in enumerate(encoded):
                n_gops = clip["n_gops"]
                gops_exp += n_gops
                src_tx = clip["tx_pep"][wf] if is_pep else clip["tx"][wf]
                rx_audio = hf_channel_sim.apply_hf_channel(
                    src_tx, sc_cfg, seed=1000 + idx, equal_pep_ref=is_pep
                )
                try:
                    ys, ws, est_snr = _demodulate_for_waveform(wf, rx_audio)
                    decoded = min(len(ys), n_gops)
                    gops_ok += decoded
                    if decoded == 0:
                        continue
                    snr_reports.append(est_snr)
                    v2_rec, fl_rec = _decode_gops_v2_and_tflow(v2_wrap, ext, refiner, ys[:decoded], ws[:decoded])
                    gt_cmp = clip["gt_t"][:, : v2_rec.shape[1]]
                    v2_rows.append(compute_video_metrics(v2_rec, gt_cmp, lpips_fn, VIDEO_GOP_FRAMES))
                    fl_rows.append(compute_video_metrics(fl_rec, gt_cmp, lpips_fn, VIDEO_GOP_FRAMES))
                except Exception:
                    continue

            agg = {
                "gops_ok": gops_ok,
                "gops_exp": gops_exp,
                "acq_pct": round(100.0 * gops_ok / max(gops_exp, 1), 1),
                "est_snr_db": round(float(np.nanmean(snr_reports)) if snr_reports else float("nan"), 2),
                "v2_psnr": round(float(np.mean([r["psnr"] for r in v2_rows])) if v2_rows else 0.0, 3),
                "v2_ssim": round(float(np.mean([r["ssim"] for r in v2_rows])) if v2_rows else 0.0, 4),
                "v2_lpips": round(float(np.mean([r["lpips"] for r in v2_rows])) if v2_rows else 1.0, 4),
                "tflow_psnr": round(float(np.mean([r["psnr"] for r in fl_rows])) if fl_rows else 0.0, 3),
                "tflow_ssim": round(float(np.mean([r["ssim"] for r in fl_rows])) if fl_rows else 0.0, 4),
                "tflow_lpips": round(float(np.mean([r["lpips"] for r in fl_rows])) if fl_rows else 1.0, 4),
            }
            results[suite][sc_name][wf] = agg
            print(
                f"  {wf:<9s}: V2={agg['v2_psnr']:5.2f}dB (L={agg['v2_lpips']:.4f}) | "
                f"TFlow={agg['tflow_psnr']:5.2f}dB SSIM={agg['tflow_ssim']:.4f} LPIPS={agg['tflow_lpips']:.4f} | "
                f"SNR={agg['est_snr_db']:5.1f}dB GOP={gops_ok}/{gops_exp}",
                flush=True,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_clips": len(encoded),
        "tx_power_100w_pep": wf_power,
        "results": results,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark JSON -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
