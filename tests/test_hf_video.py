"""Comprehensive unit & equivalence tests for HF-SC22 and HF-SC24 video waveforms."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal
import torch

from aetv import hf_channel_sim, hf_video


def _payload_slice(wave: np.ndarray, profile: hf_video.HFVideoProfile, lead_s: float = 0.1) -> np.ndarray:
    p0 = int(round(lead_s * profile.fs)) + profile.preamble_samples + profile.header_samples
    p1 = len(wave) - int(round(lead_s * profile.fs))
    return wave[p0:p1].astype(np.float64)


@pytest.mark.parametrize("profile_name", ["HF-SC22", "HF-SC24"])
def test_pilot_data_power_parity_and_papr_obw(profile_name: str):
    prof = hf_video.get_profile(profile_name)
    rng = np.random.default_rng(123)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(6)]
    bchips = np.ones(prof.beacon_chips_per_gop, dtype=np.float64)

    # 1. Pilot vs unclipped data symbol RMS parity
    syms = hf_video.pack_hf_gop_symbols(gops[0], bchips, prof)
    pilot_rms = float(np.sqrt(np.mean(np.abs(syms[0 :: prof.syms_per_frame]) ** 2)))
    data_idx = [i for i in range(prof.total_syms_per_gop) if i % prof.syms_per_frame != 0]
    data_rms = float(np.sqrt(np.mean(np.abs(syms[data_idx]) ** 2)))
    diff_db = 20.0 * np.log10(data_rms / pilot_rms)
    assert abs(diff_db) <= 0.20, f"Pilot-data RMS mismatch {diff_db:.3f} dB"

    # 2. Full active-stream (preamble + header + payload) 99.95% PAPR <= 5.65 dB and OOB < -45 dBc
    tx = hf_video.modulate_hf_gops(gops, prof, callsign="VA7TEST")
    lead = int(round(0.1 * prof.fs))
    active = tx[lead : len(tx) - lead].astype(np.float64)
    env_all = np.abs(signal.hilbert(active))
    env_rms_all = float(np.sqrt(np.mean(env_all ** 2)))
    papr9995_db = 20.0 * np.log10(float(np.percentile(env_all, 99.95)) / env_rms_all)
    assert papr9995_db <= 5.65, f"{profile_name} active PAPR99.95 = {papr9995_db:.2f} dB too high"

    pay = _payload_slice(tx, prof)

    # Spectral ACLR outside 200..2900 Hz (adjacent-channel emission check for 100W SSB)
    freqs, psd = signal.welch(pay, fs=prof.fs, nperseg=1024)
    inband = float(np.mean(psd[(freqs >= prof.carrier0_hz) & (freqs <= prof.carrier0_hz + (prof.carriers - 1) * prof.rs)]))
    oob_mask = ((freqs >= 30.0) & (freqs < 200.0)) | (freqs > 2900.0)
    oob = float(np.max(psd[oob_mask]))
    oob_dbc = 10.0 * np.log10(max(oob, 1e-18) / max(inband, 1e-18))
    assert oob_dbc < -45.0, f"{profile_name} OOB = {oob_dbc:.1f} dBc >= -45 dBc"


@pytest.mark.parametrize("profile_name", ["HF-SC22", "HF-SC24"])
def test_clean_loopback_and_streaming_parity(profile_name: str):
    prof = hf_video.get_profile(profile_name)
    rng = np.random.default_rng(77)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(6)]
    sig_p = float(np.mean([np.mean(g ** 2) for g in gops]))

    tx_batch = hf_video.modulate_hf_gops(gops, prof, callsign="VA7HF")
    res_b = hf_video.demodulate_hf_gops(tx_batch, prof)
    assert len(res_b.gops_latents) == 6
    assert res_b.callsign == "VA7HF"
    err_b = float(np.mean([np.mean((gops[i] - res_b.gops_latents[i] * res_b.gops_weights[i]) ** 2) for i in range(6)]))
    snr_b = 10.0 * np.log10(sig_p / err_b)
    w_mean = float(np.mean([np.mean(w) for w in res_b.gops_weights]))
    assert snr_b >= 16.5, f"{profile_name} clean batch SNR {snr_b:.2f} dB too low"
    assert w_mean >= 0.98

    # Streaming TX -> Streaming RX
    stx = hf_video.HFVideoTransmitter(prof, callsign="VA7HF")
    chunks = [stx.gop(g) for g in gops] + [stx.finish()]
    srx = hf_video.HFVideoReceiver(prof)
    out = []
    for ch in chunks:
        out.extend(srx.feed(ch))
    out.extend(srx.flush())
    assert len(out) == 6
    assert out[-1].callsign == "VA7HF"
    err_s = float(np.mean([np.mean((gops[i] - out[i].gops_latents[0] * out[i].gops_weights[0]) ** 2) for i in range(6)]))
    snr_s = 10.0 * np.log10(sig_p / err_s)
    assert abs(snr_b - snr_s) <= 0.30, f"Batch {snr_b:.2f} vs stream {snr_s:.2f}"


def test_delay_orthogonal_snr_accuracy_on_fading():
    prof = hf_video.get_profile("HF-SC22")
    rng = np.random.default_rng(99)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(5)]
    tx = hf_video.modulate_hf_gops(gops, prof, callsign="VA7HF")

    # Even under severe MPD 12 dB (2 Hz Doppler, 4 ms delay), pilot SNR must track ~12 dB within +-2.0 dB
    for key, target_snr in [("awgn12", 12.0), ("awgn6", 6.0), ("mpp12", 12.0), ("mpd12", 12.0)]:
        rx = hf_channel_sim.apply_hf_channel(tx, key, seed=17)
        res = hf_video.demodulate_hf_gops(rx, prof)
        assert abs(res.snr_db - target_snr) <= 2.2, f"{key}: est SNR={res.snr_db:.2f} vs true={target_snr}"
        # Weighted posterior (y * w) must beat or match unweighted under noise
        sig_p = float(np.mean([np.mean(g ** 2) for g in gops]))
        mmse_err = float(np.mean([np.mean((gops[i] - res.gops_latents[i] * res.gops_weights[i]) ** 2) for i in range(5)]))
        raw_err = float(np.mean([np.mean((gops[i] - res.gops_latents[i]) ** 2) for i in range(5)]))
        assert mmse_err <= raw_err + 1e-4, f"{key}: MMSE weighting degraded MSE"
        assert 10.0 * np.log10(sig_p / mmse_err) > 1.5


def test_sync_robustness_cfo_qrn_timing_weak_signal():
    prof = hf_video.get_profile("HF-SC22")
    rng = np.random.default_rng(2026)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(3)]
    tx = hf_video.modulate_hf_gops(gops, prof, callsign="VA7TEST")

    # 1. +-120 Hz CFO + random sample shift + SSB filter under MPP 12 dB
    for cfo in (-120.0, 75.0, 120.0):
        shifted = np.concatenate([np.zeros(237, dtype=np.float32), tx])
        rx = hf_channel_sim.apply_hf_channel(shifted, "mpp12", seed=31, cfo_hz=cfo)
        res = hf_video.demodulate_hf_gops(rx, prof)
        assert len(res.gops_latents) == 3
        assert abs(res.freq_offset_hz - cfo) <= 3.0, f"CFO {cfo} recovered {res.freq_offset_hz}"

    # 2. QRN impulse spike (10x peak amplitude burst) + AWGN 0 dB & MPP 3 dB
    for key in ("awgn0", "mpp3"):
        cfg = hf_channel_sim.HF_EVAL_PROFILES[key]
        qrn_cfg = hf_channel_sim.HFChannelEvalProfile(
            key=f"{key}_qrn",
            label=key,
            snr_db=cfg.snr_db,
            doppler_hz=cfg.doppler_hz,
            delay_ms=cfg.delay_ms,
            ssb_rx_filter=True,
            qrn_prob=0.002,
            qrn_amp=10.0,
        )
        rx = hf_channel_sim.apply_hf_channel(tx, qrn_cfg, seed=55)
        res = hf_video.demodulate_hf_gops(rx, prof)
        assert len(res.gops_latents) == 3, f"Failed acquisition on {key} with QRN"


def test_pytorch_differentiable_channel_equivalence_and_grad():
    prof = hf_video.get_profile("HF-SC22")
    rng = np.random.default_rng(314)
    y_np = rng.normal(0.0, 1.0, size=(2, hf_video.H3_LATENTS)).astype(np.float32)

    ch = hf_channel_sim.DifferentiableHFVideoChannel("HF-SC22").eval()
    device = torch.device("cpu")

    # 1. Gradient check through full TX CFR -> fading -> RX SSB -> LMMSE -> SC-FDE -> MRC unpacker
    y_t = torch.from_numpy(y_np).to(device).requires_grad_(True)
    y_rx, w_rx = ch(y_t, forced_regime="mpp")
    loss = (y_rx * w_rx - y_t).square().mean()
    loss.backward()
    assert y_t.grad is not None
    assert torch.all(torch.isfinite(y_t.grad))
    assert float(y_t.grad.abs().mean().item()) > 1e-5

    # 2. Exact numerical equivalence: NumPy modulator/demodulator vs PyTorch channel
    # Run identical single-GOP (wrapped with 1 guard + 1 lookahead symbol matching channel framing)
    bchips = (rng.integers(0, 2, size=prof.beacon_chips_per_gop) * 2 - 1).astype(np.float64)
    b_t = torch.from_numpy(bchips[None, :]).float()

    # Modulate exact guard + GOP + lookahead in NumPy
    syms_gop = hf_video.pack_hf_gop_symbols(y_np[0], bchips, prof)
    pilot = hf_video.zc_pilot(prof.carriers).astype(np.complex128)
    guard = np.zeros((1, prof.carriers), dtype=np.complex128)
    guard[0] = pilot
    la = pilot[None, :]
    all_syms = np.concatenate([guard, syms_gop, la], axis=0)
    raw_np = hf_video.modulate_symbols(all_syms, prof)
    mask_np = np.concatenate([np.zeros(prof.nsym), hf_video._smooth_data_mask_for_gop(prof), np.zeros(prof.nsym)])
    tx_np = hf_video._apply_batch_cfr(raw_np, mask_np, prof).astype(np.float64)

    # Identical Clean loopback (without RX SSB filter so clean TX/RX matches sample-for-sample)
    with torch.no_grad():
        y_clean_pt, w_clean_pt = ch(
            torch.from_numpy(y_np[:1]),
            forced_regime="clean",
            external_beacon=b_t,
            disable_rx_ssb_filter=True,
            disable_cfo=True,
        )
    # NumPy RX on exact tx_np starting at gop_start = prof.nsym
    z_np = hf_video.to_baseband(tx_np, prof)
    nf, spf, nc = prof.frames_per_gop, prof.syms_per_frame, prof.carriers
    rx_syms_np = np.asarray(
        [hf_video.demod_window(z_np, prof.nsym + i * prof.nsym + prof.ncp, prof) for i in range(nf * spf + 1)]
    )
    pilots_np = rx_syms_np[np.r_[np.arange(nf) * spf, nf * spf]] / pilot[None, :]
    stats_np = hf_video.HFChannelStats(prof)
    stats_np.update_profile(pilots_np)
    h_np, n0_np = hf_video.estimate_hf_gop_channels(pilots_np, 1, stats_np)
    y_clean_np, w_clean_np, _ = hf_video._equalize_gop_scfde(
        rx_syms_np[: nf * spf].reshape(nf, spf, nc), h_np[0], float(n0_np[0]), prof
    )
    snr_np = 10.0 * np.log10(np.mean(y_np[0] ** 2) / np.mean((y_np[0] - y_clean_np * w_clean_np) ** 2))
    snr_pt = 10.0 * np.log10(np.mean(y_np[0] ** 2) / np.mean((y_np[0] - y_clean_pt[0].numpy() * w_clean_pt[0].numpy()) ** 2))
    assert abs(snr_np - snr_pt) <= 0.15, f"Clean equivalence mismatch: NumPy={snr_np:.3f}, PyTorch={snr_pt:.3f}"

    # Identical Faded + Noisy loopback (same fading taps & AWGN)
    g1_np = hf_channel_sim.gaussian_watterson_taps(len(tx_np), 1.0, np.random.default_rng(11), prof.fs)
    g2_np = hf_channel_sim.gaussian_watterson_taps(len(tx_np), 1.0, np.random.default_rng(22), prof.fs)
    delay_ms = 2.0
    z_tx = signal.hilbert(tx_np)
    z_del = hf_channel_sim.fractional_delay_analytic(z_tx, delay_ms, prof.fs)
    faded_np = np.real((g1_np * z_tx + g2_np * z_del) / np.sqrt(2.0))
    noise_np = np.random.default_rng(33).normal(0.0, 0.25, size=len(tx_np))
    rx_faded_np = faded_np + noise_np

    with torch.no_grad():
        y_f_pt, w_f_pt = ch(
            torch.from_numpy(y_np[:1]),
            forced_regime="mpp",
            external_beacon=b_t,
            external_g1=torch.from_numpy(g1_np[None, :].astype(np.complex64)),
            external_g2=torch.from_numpy(g2_np[None, :].astype(np.complex64)),
            external_delay_ms=torch.tensor([delay_ms], dtype=torch.float32),
            external_noise=torch.from_numpy(noise_np[None, :].astype(np.float32)),
            disable_rx_ssb_filter=True,
            disable_cfo=True,
        )

    zf = hf_video.to_baseband(rx_faded_np, prof)
    rx_f_syms = np.asarray(
        [hf_video.demod_window(zf, prof.nsym + i * prof.nsym + prof.ncp, prof) for i in range(nf * spf + 1)]
    )
    pf = rx_f_syms[np.r_[np.arange(nf) * spf, nf * spf]] / pilot[None, :]
    sf = hf_video.HFChannelStats(prof)
    sf.update_profile(pf)
    hf_np, n0f_np = hf_video.estimate_hf_gop_channels(pf, 1, sf)
    y_f_np, w_f_np, _ = hf_video._equalize_gop_scfde(
        rx_f_syms[: nf * spf].reshape(nf, spf, nc), hf_np[0], float(n0f_np[0]), prof
    )
    snr_f_np = 10.0 * np.log10(np.mean(y_np[0] ** 2) / np.mean((y_np[0] - y_f_np * w_f_np) ** 2))
    snr_f_pt = 10.0 * np.log10(np.mean(y_np[0] ** 2) / np.mean((y_np[0] - y_f_pt[0].numpy() * w_f_pt[0].numpy()) ** 2))
    assert abs(snr_f_np - snr_f_pt) <= 0.30, f"Faded equivalence mismatch: NumPy={snr_f_np:.3f}, PyTorch={snr_f_pt:.3f}"


def test_hf_sc22_streaming_modulate_chunks_and_carrier_drop_reacquisition():
    rng = np.random.default_rng(20261218)
    # Beacon superframe is 181 chips; at 48 chips/GOP, 4 GOPs (192 chips) guarantees full superframe lock.
    gops1 = [rng.standard_normal(hf_video.H3_LATENTS).astype(np.float32) for _ in range(4)]
    gops2 = [rng.standard_normal(hf_video.H3_LATENTS).astype(np.float32) for _ in range(4)]

    chunks1 = list(hf_video.modulate_hf_video_chunks(iter(gops1), "HF-SC22", callsign="VA7HF1", total_gops=None))
    chunks2 = list(hf_video.modulate_hf_video_chunks(iter(gops2), "HF-SC22", callsign="VA7HF2", total_gops=4))
    assert len(chunks1) == 4
    assert len(chunks2) == 4
    assert all(chunk.dtype == np.float32 and float(np.max(np.abs(chunk))) > 0.05 for chunk in chunks1 + chunks2)

    rx = hf_video.HFVideoReceiver("HF-SC22")
    decoded_tx1 = []
    for c in chunks1:
        decoded_tx1.extend(rx.feed(c))
    decoded_tx1.extend(rx.flush())
    assert len(decoded_tx1) == 4
    assert decoded_tx1[0].fresh_acquisition is True
    assert all(not r.fresh_acquisition for r in decoded_tx1[1:])
    assert any(r.callsign == "VA7HF1" for r in decoded_tx1)

    # Inject 3.0 seconds of low-level AWGN carrier-drop noise between transmissions
    noise = rng.normal(0.0, 0.02, size=3 * hf_video.HF_FS).astype(np.float32)
    noise_results = []
    for start in range(0, len(noise), 800):
        noise_results.extend(rx.feed(noise[start : start + 800]))
    assert len(noise_results) == 0, f"Unexpected false GOPs during carrier-drop noise: {len(noise_results)}"

    # Second transmission should cleanly reacquire with fresh_acquisition=True and new callsign
    decoded_tx2 = []
    for c in chunks2:
        decoded_tx2.extend(rx.feed(c))
    decoded_tx2.extend(rx.flush())
    assert len(decoded_tx2) == 4
    assert decoded_tx2[0].fresh_acquisition is True
    assert all(not r.fresh_acquisition for r in decoded_tx2[1:])
    assert any(r.callsign == "VA7HF2" for r in decoded_tx2)


def test_hf_sc22_station_emulated_loopback_end_to_end():
    from aetv.config import AETV_MODES
    from aetv.settings import StationSettings
    from aetv.station import Station, TxEngine

    class StubHFSC22Codec:
        def __init__(self):
            self.mode = AETV_MODES["HF-SC22"]
            self.device = "cpu"
            self.tx_resets = 0
            self.rx_resets = 0
            self._rng = np.random.default_rng(77)

        def reset_tx_state(self):
            self.tx_resets += 1

        def reset_rx_state(self):
            self.rx_resets += 1

        def encode_gop(self, frames):
            assert frames.shape == (4, 108, 192, 3)
            return self._rng.standard_normal(hf_video.H3_LATENTS).astype(np.float32)

        def decode_gop(self, latents, weights=None):
            assert latents.shape == (hf_video.H3_LATENTS,)
            return np.zeros((4, 216, 384, 3), dtype=np.uint8)

    settings = StationSettings(
        callsign="VA7HF",
        mode="HF-SC22",
        gops=4,
        tx_channel_profile="clean",
        debug_capture=False,
    )
    station = Station(settings)
    codec = StubHFSC22Codec()
    station.codec = codec
    delivered = []
    engine = TxEngine(station, on_loopback=lambda video, state: delivered.append((video.shape, state)))

    latents = [codec.encode_gop(np.zeros((4, 108, 192, 3), dtype=np.uint8)) for _ in range(4)]
    chunks = hf_video.modulate_hf_video_chunks(latents, "HF-SC22", callsign="VA7HF", total_gops=4)
    ok = engine._emulated_send_stream(chunks, hf_video.HF_FS, 4, codec, "clean")
    assert ok is True
    assert codec.rx_resets >= 1
    assert len(delivered) == 4
    assert all(shape == (4, 216, 384, 3) for shape, _ in delivered)
    assert any(state.callsign == "VA7HF" for _, state in delivered)


def test_hf_sc22_aetv_codec_local_onnx_bundle():
    from pathlib import Path
    from aetv.codec import AETVCodec

    manifest = Path("/pool0/aetv_h3_runs/hf-sc22-onnx/hf-sc22.runtime.json")
    if not manifest.is_file():
        pytest.skip("Local HF-SC22 ONNX bundle not present")

    codec = AETVCodec(checkpoint=manifest, device="cpu", mode="HF-SC22", allow_download=False)
    assert codec.mode.name == "HF-SC22"
    assert codec.hf_h3_v2 is True
    frames = np.zeros((4, 108, 192, 3), dtype=np.uint8)
    z = codec.encode_gop(frames)
    assert z.shape == (2816,) and np.isfinite(z).all()
    rec = codec.decode_gop(z, np.ones_like(z))
    assert rec.shape == (4, 216, 384, 3) and rec.dtype == np.uint8


def test_preamble_acquisition_resists_strong_cw_birdie_and_wide_cfo():
    prof = hf_video.get_profile("HF-SC22")
    rng = np.random.default_rng(20261219)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(3)]
    tx = hf_video.modulate_hf_gops(gops, prof, callsign="VA7CW")
    sig_rms = float(np.sqrt(np.mean(tx ** 2)))

    # 1.0 s lead-in containing a strong in-band CW birdie (0 dB relative to signal!)
    t_lead = np.arange(prof.fs, dtype=np.float64) / prof.fs
    birdie = (np.sqrt(2.0) * sig_rms * np.sin(2.0 * np.pi * 1234.0 * t_lead)).astype(np.float32)
    tx_with_birdie = np.concatenate([birdie, tx])

    mpp7 = hf_channel_sim.HFChannelEvalProfile(
        key="mpp7", label="MPP 7dB", snr_db=7.0, doppler_hz=0.5, delay_ms=1.5, ssb_rx_filter=True
    )
    for cfo in (-180.0, 180.0):
        rx = hf_channel_sim.apply_hf_channel(tx_with_birdie, mpp7, seed=41, cfo_hz=cfo)
        acq = hf_video.acquire_hf(rx, prof)
        assert acq.header_score >= 0.25, f"Low header_score {acq.header_score:.3f} at CFO {cfo}"
        assert abs(acq.freq_offset - cfo) <= 3.0, f"CFO {cfo}: recovered {acq.freq_offset:.2f}"
        res = hf_video.demodulate_hf_gops(rx, prof, acquisition=acq)
        assert len(res.gops_latents) == 3


def test_blind_mid_broadcast_join_at_arbitrary_gop_phase_7db():
    prof = hf_video.get_profile("HF-SC22")
    rng = np.random.default_rng(20261220)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(10)]
    tx = hf_video.modulate_hf_gops(gops, prof, callsign="VA7OTA", leadin_s=0.1, leadout_s=0.2)

    mpp75 = hf_channel_sim.HFChannelEvalProfile(
        key="mpp75", label="MPP 7.5dB", snr_db=7.5, doppler_hz=0.5, delay_ms=1.5, ssb_rx_filter=True
    )
    rx_full = hf_channel_sim.apply_hf_channel(tx, mpp75, seed=88, cfo_hz=65.0)

    # Drop preamble, header, GOP 0, and 5 frames of GOP 1 (joining mid-broadcast!)
    cut = int(round(0.1 * prof.fs)) + prof.preamble_samples + prof.header_samples + prof.gop_samples + 5 * prof.frame_samples
    rx_late = rx_full[cut:]

    events = []
    srx = hf_video.HFVideoReceiver(prof, on_debug=events.append)
    decoded = []
    step = prof.fs // 10  # 100 ms live chunks
    for pos in range(0, len(rx_late), step):
        decoded.extend(srx.feed(rx_late[pos : pos + step]))
    decoded.extend(srx.flush())

    assert any(ev.get("blind") for ev in events if ev.get("event") == "gop_accepted"), (
        f"Expected blind mid-broadcast acquisition; events={[e.get('event') for e in events]}"
    )
    assert len(decoded) >= 2, f"Expected >=2 decoded GOPs after blind join, got {len(decoded)}"
    assert any(r.callsign == "VA7OTA" for r in decoded)
    assert float(np.mean([r.snr_db for r in decoded])) > 5.0


def test_continuous_timing_drift_tracking_and_qsb_fade_coasting():
    prof = hf_video.get_profile("HF-SC22")
    rng = np.random.default_rng(20261221)

    # 1. +80 ppm sample-clock error across 12 GOPs (~9.2 samples drift)
    gops_drift = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(12)]
    tx_drift = hf_video.modulate_hf_gops(gops_drift, prof, callsign="VA7DRF", leadin_s=0.1, leadout_s=0.2)
    # Resample by +80 ppm (signal arrives slightly longer / slower clock -> positive drift)
    src_idx = np.arange(len(tx_drift), dtype=np.float64)
    dst_len = int(round(len(tx_drift) * (1.0 + 80e-6)))
    dst_idx = np.linspace(0.0, len(tx_drift) - 1.0, dst_len)
    rx_drift = np.interp(dst_idx, src_idx, tx_drift).astype(np.float32)

    srx_drift = hf_video.HFVideoReceiver(prof)
    out_drift = []
    for pos in range(0, len(rx_drift), 1600):
        out_drift.extend(srx_drift.feed(rx_drift[pos : pos + 1600]))
    out_drift.extend(srx_drift.flush())
    assert len(out_drift) == 12, f"Expected 12 GOPs tracked under +80 ppm drift, got {len(out_drift)}"
    assert out_drift[0].fresh_acquisition is True
    assert all(not r.fresh_acquisition for r in out_drift[1:])

    # 2. 1-GOP deep QSB fade (1.2 s noise/drop) inside an 8-GOP broadcast -> coasts without unlocking
    gops_qsb = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(8)]
    tx_qsb = hf_video.modulate_hf_gops(gops_qsb, prof, callsign="VA7QSB", leadin_s=0.1, leadout_s=0.2)
    f0 = int(round(0.1 * prof.fs)) + prof.preamble_samples + prof.header_samples + 3 * prof.gop_samples
    f1 = f0 + prof.gop_samples
    tx_qsb_faded = tx_qsb.copy()
    tx_qsb_faded[f0:f1] = rng.normal(0.0, 0.01, size=f1 - f0).astype(np.float32)

    srx_qsb = hf_video.HFVideoReceiver(prof)
    out_qsb = []
    for pos in range(0, len(tx_qsb_faded), 1600):
        out_qsb.extend(srx_qsb.feed(tx_qsb_faded[pos : pos + 1600]))
    out_qsb.extend(srx_qsb.flush())
    assert len(out_qsb) == 7, f"Expected 7 decoded GOPs (coasting over 1 faded GOP), got {len(out_qsb)}"
    assert out_qsb[0].fresh_acquisition is True
    assert all(not r.fresh_acquisition for r in out_qsb[1:]), "Should not have dropped lock on a 1-GOP QSB fade"


def test_receiver_rejects_hf_false_locks():
    prof = hf_video.get_profile("HF-SC22")
    fs = prof.fs
    rng = np.random.default_rng(20261222)
    n_sig = 12 * fs
    t = np.arange(n_sig, dtype=np.float64) / fs
    bp_ssb = signal.firwin(129, [300.0, 2700.0], fs=fs, pass_zero=False)

    # (a) 50 Hz OTH radar chirp + SSB noise
    radar = np.zeros(n_sig, dtype=np.float64)
    chirp = signal.chirp(np.arange(160) / fs, f0=400.0, t1=160 / fs, f1=2600.0)
    for i in range(0, n_sig - 160, 160):
        radar[i : i + 160] = chirp
    radar += 0.3 * signal.lfilter(bp_ssb, [1.0], rng.normal(0.0, 1.0, n_sig))

    # (b) 50 Hz SMPS harmonic comb + SSB noise
    buzz = np.zeros(n_sig, dtype=np.float64)
    for h in range(6, 52):
        buzz += np.cos(2.0 * np.pi * (h * 50.0) * t + rng.uniform(0.0, 2.0 * np.pi))
    buzz = signal.lfilter(bp_ssb, [1.0], buzz) + 0.3 * signal.lfilter(bp_ssb, [1.0], rng.normal(0.0, 1.0, n_sig))

    # (c) Multi-tone FT8-like QRM + SSB noise
    ft8 = 0.3 * signal.lfilter(bp_ssb, [1.0], rng.normal(0.0, 1.0, n_sig))
    hop = int(0.16 * fs)
    for i in range(0, n_sig - hop, hop):
        tt = np.arange(hop) / fs
        for base in (700.0, 1200.0, 1750.0, 2100.0):
            f = base + rng.integers(0, 8) * 6.25
            ft8[i : i + hop] += 0.35 * np.sin(2.0 * np.pi * f * tt + rng.uniform(0.0, 2.0 * np.pi))

    # (d) Wrong-mode HF-SC24 broadcast fed into HF-SC22 receiver
    prof24 = hf_video.get_profile("HF-SC24")
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(10)]
    tx24 = hf_video.modulate_hf_gops(gops, prof24, callsign="VA7SC24")

    for name, sig in [
        ("oth_50hz_chirp", radar),
        ("smps_50hz_comb", buzz),
        ("ft8_multitone", ft8),
        ("wrong_mode_sc24", tx24),
    ]:
        events = []
        rx = hf_video.HFVideoReceiver(prof, on_debug=events.append)
        out = []
        step = fs // 5
        for pos in range(0, len(sig), step):
            out.extend(rx.feed(sig[pos : pos + step]))
        locks = [e for e in events if e.get("event") == "gop_accepted"]
        assert len(locks) == 0, f"False lock on {name}: {locks}"
        assert len(out) == 0, f"Decoded {len(out)} false GOPs on {name}"


def test_blind_acquire_robust_across_real_hf_degradations():
    prof = hf_video.get_profile("HF-SC22")
    fs = prof.fs
    rng = np.random.default_rng(20261223)
    gops = [rng.normal(0.0, 1.0, size=hf_video.H3_LATENTS).astype(np.float32) for _ in range(16)]
    tx_base = hf_video.modulate_hf_gops(gops, prof, callsign="VA7BLD", leadin_s=0.1, leadout_s=0.2)
    p0 = int(round(0.1 * fs)) + prof.preamble_samples + prof.header_samples

    cases = [
        ("mpp7_delay3ms", dict(snr_db=7.0, doppler=0.5, delay_ms=3.0, cfo_hz=65.0)),
        ("mpp8_cw_0db", dict(snr_db=8.0, doppler=0.5, delay_ms=1.5, cfo_hz=50.0, cw_db=0.0)),
        ("mpp7_oob_qrm", dict(snr_db=7.0, doppler=0.5, delay_ms=1.5, cfo_hz=50.0, oob_qrm=True)),
        ("mpp7_drift0.3hzs", dict(snr_db=7.0, doppler=0.5, delay_ms=1.5, cfo_hz=50.0, drift_hz_s=0.3)),
        ("mpp20_strong", dict(snr_db=20.0, doppler=0.5, delay_ms=1.5, cfo_hz=55.0)),
    ]

    for idx, (name, kw) in enumerate(cases):
        cfg = hf_channel_sim.HFChannelEvalProfile("t", "t", kw["snr_db"], kw["doppler"], kw["delay_ms"], True)
        rx = hf_channel_sim.apply_hf_channel(tx_base, cfg, seed=300 + idx, cfo_hz=kw["cfo_hz"]).astype(np.float64)
        t = np.arange(len(rx), dtype=np.float64) / fs
        drift_hz_s = kw.get("drift_hz_s", 0.0)
        if drift_hz_s != 0.0:
            z = signal.hilbert(rx)
            rx = np.real(z * np.exp(1j * np.pi * drift_hz_s * (t ** 2)))
        if kw.get("oob_qrm", False):
            sig_rms = float(np.sqrt(np.mean(rx ** 2)))
            rx = rx + 1.2 * sig_rms * np.sin(2.0 * np.pi * 120.0 * t) + 1.5 * sig_rms * np.sin(2.0 * np.pi * 3100.0 * t)
        if "cw_db" in kw:
            sig_rms = float(np.sqrt(np.mean(rx ** 2)))
            rx = rx + np.sqrt(2.0) * sig_rms * (10.0 ** (kw["cw_db"] / 20.0)) * np.sin(2.0 * np.pi * 1347.0 * t)

        f_cut = (idx * 3 + 5) % prof.frames_per_gop
        cut = p0 + prof.gop_samples + f_cut * prof.frame_samples + ((idx + 1) * 43) % prof.nsym
        seg = rx[cut : cut + 14 * fs]
        res = hf_video.blind_acquire_hf(seg, prof)
        assert res.beacon.callsign == "VA7BLD", f"{name}: wrong callsign {res.beacon.callsign}"
        t_end = (cut + res.payload_start) / float(fs) + 0.5 * prof.gop_duration_s
        expected_cfo = kw["cfo_hz"] + drift_hz_s * t_end
        assert abs(res.freq_offset - expected_cfo) <= 4.0, (
            f"{name}: CFO {res.freq_offset:.2f} vs expected {expected_cfo:.2f}"
        )
