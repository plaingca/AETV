"""Unit & GPU integration tests for 5.8 GHz Narrowband QuadRF PHY & H3-QuadRF-250k JSCC."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from aetv.quadrf_h3_jscc import (
    DEFAULT_H3_WARMSTART,
    QUADRF_H3_GOP_FRAMES,
    QUADRF_H3_HEIGHT,
    QUADRF_H3_WIDTH,
    QuadRFH3Codec,
)
from aetv.quadrf_phy import (
    QUADRF_GOP_SAMPLES,
    QUADRF_LATENTS_PER_GOP,
    QUADRF_NFFT,
    QuadRFChannel,
    QuadRFChannelConfig,
    demodulate_quadrf_gop,
    measure_iq_obw99_and_papr,
    modulate_quadrf_gop,
    quadrf_link_budget_table,
)


def test_quadrf_phy_papr_obw_and_clean_roundtrip():
    torch.manual_seed(0)
    y_raw = torch.randn(2, QUADRF_LATENTS_PER_GOP)
    y_norm = y_raw / y_raw.pow(2).mean(dim=1, keepdim=True).sqrt()

    iq_dfts, st_dfts = modulate_quadrf_gop(y_norm, waveform_mode="dfts_ofdm", return_stats=True)
    iq_ofdm, st_ofdm = modulate_quadrf_gop(y_norm, waveform_mode="ofdm", return_stats=True)
    assert iq_dfts.shape == (2, QUADRF_GOP_SAMPLES)
    assert iq_dfts.dtype == torch.complex64
    assert st_dfts["obw99_hz"] <= 200_000.0, f"Expected OBW99 <= 200 kHz, got {st_dfts['obw99_hz']:.1f}"

    # Verify DFT-s-OFDM PAPR advantage where single-carrier envelope applies (QPSK >= 1.8 dB, Uniform >= 1.1 dB)
    y_qpsk = torch.sign(torch.randn(2, QUADRF_LATENTS_PER_GOP))
    y_qpsk = y_qpsk / y_qpsk.pow(2).mean(dim=1, keepdim=True).sqrt()
    _, q_d = modulate_quadrf_gop(y_qpsk, waveform_mode="dfts_ofdm", return_stats=True)
    _, q_o = modulate_quadrf_gop(y_qpsk, waveform_mode="ofdm", return_stats=True)
    assert q_d["papr_db"] + 1.8 <= q_o["papr_db"], (
        f"Expected >= 1.8 dB QPSK PAPR gain: dfts={q_d['papr_db']:.2f} vs ofdm={q_o['papr_db']:.2f}"
    )

    y_unif = torch.rand(2, QUADRF_LATENTS_PER_GOP) * 2.0 - 1.0
    y_unif = y_unif / y_unif.pow(2).mean(dim=1, keepdim=True).sqrt()
    _, u_d = modulate_quadrf_gop(y_unif, waveform_mode="dfts_ofdm", return_stats=True)
    _, u_o = modulate_quadrf_gop(y_unif, waveform_mode="ofdm", return_stats=True)
    assert u_d["papr_db"] + 1.1 <= u_o["papr_db"], (
        f"Expected >= 1.1 dB Uniform PAPR gain: dfts={u_d['papr_db']:.2f} vs ofdm={u_o['papr_db']:.2f}"
    )

    # Strict DC=0 in preamble + data symbols
    spec = torch.fft.fft(iq_dfts[0, 16 : 16 + QUADRF_NFFT])
    assert spec[0].abs().item() < 1e-4

    # Clean round-trip MSE < 1e-4 for both waveforms
    for mode, iq in [("dfts_ofdm", iq_dfts), ("ofdm", iq_ofdm)]:
        y_rec, w_rec, _ = demodulate_quadrf_gop(iq, waveform_mode=mode)
        mse = (y_rec - y_norm).pow(2).mean().item()
        assert mse < 1e-4, f"{mode} clean round-trip MSE={mse:.6f}"
        assert w_rec.min().item() > 0.99

    rows = quadrf_link_budget_table()
    assert rows[0]["snr_db"] == -6.0 and rows[0]["range_km"] > 50.0


def test_quadrf_channel_4x_diversity_burst_uav_and_grad():
    torch.manual_seed(123)
    y_raw = torch.randn(1, QUADRF_LATENTS_PER_GOP)
    y_norm = y_raw / y_raw.pow(2).mean(dim=1, keepdim=True).sqrt()

    ch = QuadRFChannel(
        QuadRFChannelConfig(
            snr_db_range=(6.0, 6.0),
            p_fading=1.0,
            rician_k_db_range=(3.0, 3.0),
            doppler_spread_hz_range=(60.0, 60.0),
            cfo_hz_range=(450.0, 450.0),
            beam_jitter_deg_range=(8.0, 8.0),
            p_phase_noise=1.0,
            phase_noise_lw_hz=2.0,
            p_burst=0.0,
        ),
        waveform_mode="dfts_ofdm",
    )

    # 1. Realistic UAV Doppler (60 Hz spread) + 450 Hz bulk CFO + SE5003L Rapp PA + beam jitter at 6 dB
    y_uav, w_uav, diag_uav = ch(y_norm, snr_db=6.0, fading_mask=True, k_db=3.0, doppler_hz=60.0, cfo_hz=450.0, beam_jitter_deg=8.0, burst_mask=False, apply_pa=True, seed=7, return_diag=True)
    corr_uav = float(torch.corrcoef(torch.stack([y_norm[0], y_uav[0]]))[0, 1].item())
    assert corr_uav > 0.85, f"Expected UAV 6 dB correlation > 0.85, got {corr_uav:.3f}"
    assert abs(diag_uav["cfo_hz"] - 450.0) < 75.0, f"Expected CFO within Doppler+AWGN margin of 450 Hz, got {diag_uav['cfo_hz']:.1f}"

    # 2. Coarse CFO +-15 kHz IQ test
    _, _, diag_big_cfo = ch(y_norm, snr_db=9.0, fading_mask=False, cfo_hz=15_340.0, beam_jitter_deg=0.0, burst_mask=False, apply_pa=False, coarse_cfo=True, seed=8, return_diag=True)
    assert abs(diag_big_cfo["cfo_hz"] - 15_340.0) < 40.0, f"Expected 15.34 kHz CFO tracking, got {diag_big_cfo['cfo_hz']:.1f}"

    # 2b. Extreme-range -6 dB IQ tests (both 0 Hz and +15.34 kHz must lock within +-5 Hz and keep corr > 0.63)
    y_neg6, _, diag_neg6 = ch(y_norm, snr_db=-6.0, fading_mask=False, cfo_hz=0.0, beam_jitter_deg=0.0, burst_mask=False, apply_pa=True, coarse_cfo=True, seed=11, return_diag=True)
    corr_neg6 = float(torch.corrcoef(torch.stack([y_norm[0], y_neg6[0]]))[0, 1].item())
    assert corr_neg6 > 0.63, f"Expected -6 dB IQ correlation > 0.63, got {corr_neg6:.3f}"
    assert abs(diag_neg6["cfo_hz"]) < 5.0, f"Expected -6 dB CFO error < 5 Hz, got {diag_neg6['cfo_hz']:.1f}"

    y_neg6_cfo, _, diag_neg6_cfo = ch(y_norm, snr_db=-6.0, fading_mask=False, cfo_hz=15_340.0, beam_jitter_deg=0.0, burst_mask=False, apply_pa=True, coarse_cfo=True, seed=12, return_diag=True)
    corr_neg6_cfo = float(torch.corrcoef(torch.stack([y_norm[0], y_neg6_cfo[0]]))[0, 1].item())
    assert corr_neg6_cfo > 0.63, f"Expected -6 dB +15.34 kHz IQ correlation > 0.63, got {corr_neg6_cfo:.3f}"
    assert abs(diag_neg6_cfo["cfo_hz"] - 15_340.0) < 5.0, f"Expected -6 dB +15.34 kHz CFO tracking within 5 Hz, got {diag_neg6_cfo['cfo_hz']:.1f}"

    # 3. Severe 60 ms burst dropout (~24% of GOP wiped out) at 6 dB -> 4x time-freq interleaver recovers > 0.90!
    y_burst, w_burst, _ = ch(y_norm, snr_db=6.0, fading_mask=False, cfo_hz=0.0, beam_jitter_deg=0.0, burst_mask=True, apply_pa=True, seed=9, return_diag=True)
    corr_burst = float(torch.corrcoef(torch.stack([y_norm[0], y_burst[0]]))[0, 1].item())
    assert corr_burst > 0.90, f"Expected 60ms burst recovery corr > 0.90, got {corr_burst:.3f}"

    # 4. Full autograd differentiability back to JSCC latents
    y_req = y_norm.clone().detach().requires_grad_(True)
    y_rx, w_rx = ch(y_req, snr_db=3.0, fading_mask=True, burst_mask=True, seed=10)
    loss = (y_rx - y_norm).pow(2).mean()
    loss.backward()
    assert y_req.grad is not None and torch.isfinite(y_req.grad).all()
    assert y_req.grad.abs().sum().item() > 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available() or not Path("/pool0/aetv_h3_vae/FL2VA/video_vae").is_dir(),
    reason="Requires CUDA and local H3-VisualVAE",
)
def test_quadrf_h3_codec_warmstart_iq_and_backward_gpu():
    os.environ["HF_HOME"] = "/pool0/hf_cache"
    device = torch.device("cuda")
    codec = QuadRFH3Codec().to_device_preserving_bf16_base(device)
    if DEFAULT_H3_WARMSTART.is_file():
        loaded, skipped = codec.warmstart_from_h3_hf(DEFAULT_H3_WARMSTART)
        assert loaded > 650 and skipped == 0, f"Unexpected warmstart counts: loaded={loaded}, skipped={skipped}"

    clips = torch.load("/home/plaing/AETV/data/val_highres_clips/rick_face_intro.pt", map_location="cpu", weights_only=False)
    vid = clips["hr_video"].float()
    if vid.max() > 1.5:
        vid = vid / 255.0
    vid = torch.nn.functional.interpolate(
        vid.permute(1, 0, 2, 3), size=(QUADRF_H3_HEIGHT, QUADRF_H3_WIDTH), mode="bicubic", align_corners=False
    ).clamp(0.0, 1.0).permute(1, 0, 2, 3).unsqueeze(0).to(device)
    # Build 2 GOPs (8 frames -> duplicate last 2 of 6f sample only for smoke test shape)
    v8 = torch.cat([vid[:, :, :4], vid[:, :, 2:6]], dim=2)

    ch = QuadRFChannel(QuadRFChannelConfig(p_fading=1.0, p_burst=0.0)).to(device)
    tx_s = rx_s = None
    losses = []
    for g in range(2):
        gop = v8[:, :, g * QUADRF_H3_GOP_FRAMES : (g + 1) * QUADRF_H3_GOP_FRAMES]
        y_lat, tx_s = codec.encode_gop(gop, tx_state=tx_s)
        y_rx, w_rx = ch(y_lat, snr_db=6.0, fading_mask=True, k_db=3.0, doppler_hz=45.0, seed=100 + g)
        rgb, rx_s, _, _ = codec.decode_gop(y_rx.to(y_lat.dtype), w_rx.to(y_lat.dtype), rx_state=rx_s, detach_state=False)
        losses.append((rgb.float() - gop.float()).pow(2).mean())

    loss = sum(losses)
    loss.backward()
    psnr0 = 10.0 * torch.log10(1.0 / losses[0].clamp_min(1e-9)).item()
    assert psnr0 > 21.0, f"Expected warmstart 6dB PSNR > 21 dB, got {psnr0:.2f}"
    enc_g = sum(p.grad.abs().sum().item() for n, p in codec.named_parameters() if "encoder" in n and p.grad is not None)
    dec_g = sum(p.grad.abs().sum().item() for n, p in codec.named_parameters() if "decoder" in n and p.grad is not None)
    assert enc_g > 0.0 and dec_g > 0.0

    with torch.no_grad():
        iq, _ = codec.encode_iq(v8[:, :, :4])
        assert iq.shape == (1, QUADRF_GOP_SAMPLES)
        rgb_iq, _, diag = codec.decode_iq(iq)
        assert rgb_iq.shape == (1, 3, 4, QUADRF_H3_HEIGHT, QUADRF_H3_WIDTH)
        assert diag["mean_w_mrc"] > 0.99
