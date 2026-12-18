"""Comprehensive test suite for AETV (Autoencoder Television)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aetv import (
    AETV_MODES,
    AETV_MODES_BY_INDEX,
    RELEASE_MODES,
    BAND_M,
    BAND_N,
    BAND_U,
    BAND_W,
    DATA_SYMS_PER_FRAME,
    FRAME_SAMPLES,
    FRAMES_PER_GOP,
    FS,
    LATENTS_PER_GOP_N,
    LATENTS_PER_GOP_U,
    LATENTS_PER_GOP_W,
    M,
    NCP,
    NSYM,
    RS,
    SYMS_PER_FRAME,
    AETVAutoencoder,
    AETVChannelConfig,
    AETVLatentChannel,
    AETVSyntheticVideoDataset,
    AETVWaveformChannel,
    demodulate_gop_stream,
    modulate_gop_stream,
)
from aetv import beacon, framing, ofdm
from aetv.sync import SyncError
from aetv.audio_io import StreamingIQToMono, iq_chunk_stream
from aetv.config import PROTOCOL_VERSION, reference_noise_bandwidth_scale
from aetv.hfchannel import (
    CHANNEL_PROFILES,
    FADING_PRESETS,
    StreamingChannelEmulator,
    awgn,
    emulate,
    freq_shift,
)
from aetv.modem import (
    StreamingDemodulator,
    modulate_continuous_chunks,
    modulate_gop_chunks,
)
from aetv.modem import (
    _interpolate_channel_phase_aware,
    _interpolate_payload_channel,
    _denoise_pilot_channels,
    blind_acquire_continuous_payload,
    _payload_wave,
    _payload_noise_variances,
    _equalize_payload_symbol,
    _estimate_snr_db,
    _pilot_temporal_diagnostics,
    _header_candidates,
    _header_carriers,
    _pilot_coherence,
    _pilot_occupancy,
    decode_header,
    demodulate_tracked_gop,
    encode_header,
)


def test_operator_channel_profiles_are_repeatable_and_clean_is_exact():
    tone = np.sin(2 * np.pi * 1000 * np.arange(8000) / 8000).astype(np.float32)
    assert np.array_equal(emulate(tone, "clean", fs=8000), tone)
    first = emulate(tone, "awgn6", fs=8000)
    second = emulate(tone, CHANNEL_PROFILES["awgn6"], fs=8000)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, tone)


def test_reference_snr_uses_real_nyquist_noise_bandwidth():
    assert reference_noise_bandwidth_scale(8000) == pytest.approx(1.6)
    assert reference_noise_bandwidth_scale(24000) == pytest.approx(4.8)

    tone = np.sin(2 * np.pi * 1000 * np.arange(240000) / 24000)
    noisy = emulate(tone, "awgn12", seed=7, fs=24000)
    noise = noisy - tone
    expected = (
        np.mean(tone**2)
        * reference_noise_bandwidth_scale(24000)
        / 10 ** (12.0 / 10.0)
    )
    assert np.var(noise) == pytest.approx(expected, rel=0.02)


def test_streaming_channel_profiles_are_repeatable_across_gop_chunks():
    tone = np.sin(2 * np.pi * 1000 * np.arange(16000) / 8000).astype(np.float32)
    for profile in ("clean", "awgn6", "mpp6"):
        first = StreamingChannelEmulator(profile, fs=8000)
        second = StreamingChannelEmulator(profile, fs=8000)
        got = np.concatenate([first.process(tone[:8000]), first.process(tone[8000:])])
        repeated = np.concatenate(
            [second.process(tone[:8000]), second.process(tone[8000:])]
        )
        assert np.array_equal(got, repeated)
        assert np.isfinite(got).all()
    clean = StreamingChannelEmulator("clean", fs=8000)
    assert np.array_equal(clean.process(tone), tone)


def test_aetv_numerology():
    assert FS == 8000
    assert RS == 50
    assert M == 160
    assert NCP == 40
    assert NSYM == 200
    assert SYMS_PER_FRAME == 5
    assert DATA_SYMS_PER_FRAME == 4
    assert FRAME_SAMPLES == 1000  # 125 ms = 8 frames/s
    assert FRAMES_PER_GOP == 8  # exactly 1.000 s per GOP


def test_aetv_band_geometries():
    # Narrow band (24 carriers)
    assert BAND_N.carriers == 24
    assert BAND_N.carrier0_hz == 950
    assert BAND_N.latent_carriers == 23
    assert BAND_N.beacon_carrier == 23
    assert BAND_N.latents_per_frame == 23 * 4 * 2  # 184
    assert BAND_N.latents_per_gop == 184 * 8  # 1472
    assert LATENTS_PER_GOP_N == 1472

    # Wide band (45 carriers)
    assert BAND_W.carriers == 45
    assert BAND_W.carrier0_hz == 450
    assert BAND_W.latent_carriers == 44
    assert BAND_W.beacon_carrier == 44
    assert BAND_W.latents_per_frame == 44 * 4 * 2  # 352
    assert BAND_W.latents_per_gop == 352 * 8  # 2816
    assert LATENTS_PER_GOP_W == 2816

    # Flex-8k ultra-wide (160 carriers @ 24 kHz)
    assert BAND_U.carriers == 160
    assert BAND_U.carrier0_hz == 1000
    assert BAND_U.latent_carriers == 158
    assert BAND_U.fs == 24000
    assert BAND_U.latents_per_gop == 10112
    assert LATENTS_PER_GOP_U == 10112


def test_aetv_modes_specs():
    for name in ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9"]:
        mode = AETV_MODES[name]
        assert mode.name == name
        assert mode.index in AETV_MODES_BY_INDEX
        assert mode.latents_per_gop in (1472, 2816, 4800, 10112)
        assert mode.gop_frames in (1, 6, 10, 12)
        assert mode.pixels_per_latent > 10.0
    assert AETV_MODES["V7"].band == "U"
    assert AETV_MODES["V7"].width == 256
    assert AETV_MODES["V7"].height == 144
    assert AETV_MODES["V7"].fps == 12.0
    assert AETV_MODES["V8"].band == "W"
    assert AETV_MODES["V8"].width == 192
    assert AETV_MODES["V8"].height == 108
    assert AETV_MODES["V8"].fps == 6.0
    assert AETV_MODES["V8"].geometry.tx_bandpass[1] <= 3000.0
    assert RELEASE_MODES == ("V8", "HF-SC22", "V9", "V7", "AC16", "Q250")
    assert AETV_MODES["HF-SC22"].width == 192
    assert AETV_MODES["HF-SC22"].height == 108
    assert AETV_MODES["HF-SC22"].gop_frames == 4
    assert AETV_MODES["HF-SC22"].latents_per_gop == 2816
    assert abs(AETV_MODES["HF-SC22"].fps - (4.0 / 1.2)) < 1e-6
    assert AETV_MODES["Q250"].width == 512
    assert AETV_MODES["Q250"].height == 288
    assert AETV_MODES["Q250"].fps == 16.0
    assert AETV_MODES["Q250"].latents_per_gop == 19056


def test_v8_transmit_waveform_stays_inside_nominal_3khz_channel():
    mode = AETV_MODES["V8"]
    rng = np.random.default_rng(8128)
    gops = [
        rng.standard_normal(mode.latents_per_gop).astype(np.float32)
        for _ in range(4)
    ]
    audio = np.concatenate(list(modulate_continuous_chunks(gops, "V8")))
    windowed = audio * np.hanning(len(audio))
    spectrum = np.abs(np.fft.rfft(windowed)) ** 2
    frequencies = np.fft.rfftfreq(len(windowed), 1.0 / mode.geometry.fs)
    outside = spectrum[(frequencies < 300.0) | (frequencies > 3000.0)].sum()
    # Leave 40 dB of margin for FFT leakage while enforcing the OTA mask.
    assert outside / spectrum.sum() < 1e-4


def test_v8_modem_decodes_through_stereo_iq_audio_loopback():
    mode = AETV_MODES["V8"]
    original = np.random.default_rng(918).standard_normal(
        mode.latents_per_gop
    ).astype(np.float32)
    mono = modulate_gop_stream([original], mode_name="V8", callsign="N0CALL")
    tx_chunks = list(iq_chunk_stream([mono[:5000], mono[5000:]], "iq_lr"))
    iq_receiver = StreamingIQToMono("iq_lr")
    recovered_audio = np.concatenate(
        [iq_receiver.process(chunk) for chunk in tx_chunks]
    )

    decoded = demodulate_gop_stream(
        recovered_audio, band=mode.band, drift_track="off"
    )
    assert len(decoded.gops_latents) == 1
    assert np.corrcoef(original, decoded.gops_latents[0])[0, 1] > 0.95


def test_pilot_sequence_and_papr():
    for band, geom in [("N", BAND_N), ("W", BAND_W), ("M", BAND_M), ("U", BAND_U)]:
        p = ofdm.pilot_sequence(band)
        assert len(p) == geom.carriers
        assert np.allclose(np.abs(p), 1.0)


def test_beacon_encode_decode_superframe():
    frame_counter = 42
    callsign = "W1AW/7"
    mode_idx = 2
    chips = beacon.encode_superframe(frame_counter, callsign, mode_idx)
    assert len(chips) == beacon.SUPERFRAME_LEN

    # Soft decode
    decoded = beacon.decode_superframe(chips[beacon.SYNC_LEN :])
    assert decoded is not None
    dec_counter, dec_callsign, dec_mode = decoded
    assert dec_counter == frame_counter
    assert dec_callsign == "W1AW/7"
    assert dec_mode == mode_idx


def test_beacon_sync_is_gain_independent_and_accepts_inverted_iq():
    chips = beacon.encode_superframe(17, "VE7TEST", 7)
    padded = np.concatenate([np.zeros(9), -0.12 * chips, np.zeros(4)])
    decoded = beacon.find_beacon_superframe(padded)
    assert decoded is not None
    assert decoded.callsign == "VE7TEST"


def test_streaming_modem_allows_late_entry_and_recovers_beacon():
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(12)]
    chunks = list(modulate_gop_chunks(iter(gops), "V7", "VE7TEST"))
    receiver = StreamingDemodulator(mode.band)
    decoded = []
    # Tune in partway through a GOP and use deliberately awkward callback sizes.
    audio = np.concatenate(chunks[1:])[9000:]
    for start in range(0, len(audio), 733):
        decoded.extend(receiver.feed(audio[start : start + 733]))
    assert len(decoded) >= 6
    assert decoded[-1].callsign == "VE7TEST"


def test_streaming_modem_rejects_noise_false_triggers():
    receiver = StreamingDemodulator("U")
    noise = np.random.default_rng(2026).standard_normal(120000).astype(np.float32)
    decoded = []
    for start in range(0, len(noise), 733):
        decoded.extend(receiver.feed(noise[start : start + 733]))
    assert decoded == []


def test_v7_repeated_beacon_identifies_within_seven_gops():
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(7)]
    receiver = StreamingDemodulator(mode.band)
    decoded = []
    for chunk in modulate_gop_chunks(iter(gops), "V7", "VE7TEST"):
        decoded.extend(receiver.feed(chunk))
    assert decoded[-1].callsign == "VE7TEST"


def test_streaming_demodulator_is_invariant_to_low_kiwi_level():
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(7)]
    audio = np.concatenate(list(modulate_gop_chunks(gops, "V7", "VE7TEST")))
    receiver = StreamingDemodulator(mode.band)
    decoded = []
    for start in range(0, len(audio), 733):
        decoded.extend(receiver.feed(0.001 * audio[start : start + 733]))
    assert len(decoded) == 7
    assert decoded[-1].callsign == "VE7TEST"


def test_streaming_demodulator_consumes_large_backlog_in_order():
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(7)]
    audio = np.concatenate(list(modulate_gop_chunks(gops, "V7", "VE7TEST")))
    decoded = StreamingDemodulator(mode.band).feed(audio)
    assert len(decoded) == 7
    assert decoded[-1].callsign == "VE7TEST"


def test_continuous_v7_stream_has_exact_one_second_steady_state_gops():
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(7)]
    chunks = list(modulate_continuous_chunks(gops, "V7", "VE7TEST"))
    assert [len(chunk) for chunk in chunks] == [37200, *([24000] * 5), 26400]
    assert sum(map(len, chunks)) == 7 * 24000 + 15600

    receiver = StreamingDemodulator(mode.band, continuous=True)
    decoded = []
    audio = np.concatenate(chunks)
    for start in range(0, len(audio), 733):
        decoded.extend(receiver.feed(audio[start : start + 733]))
    assert len(decoded) == 7
    assert decoded[-1].callsign == "VE7TEST"


def test_known_continuous_count_yields_first_gop_without_source_lookahead():
    mode = AETV_MODES["V8"]
    requested = []

    def source():
        for index in range(2):
            requested.append(index)
            yield np.zeros(mode.latents_per_gop, dtype=np.float32)

    chunks = modulate_continuous_chunks(
        source(), mode_name="V8", total_gops=2
    )
    first = next(chunks)
    assert requested == [0]
    assert len(first) == int(1.55 * mode.geometry.fs)

    second = next(chunks)
    assert requested == [0, 1]
    assert len(second) == int(1.10 * mode.geometry.fs)
    with pytest.raises(StopIteration):
        next(chunks)


def test_soundcard_tracking_realigns_after_endpoint_buffer_insertion():
    """A virtual-cable clock correction must not force 12-second reacquisition."""
    mode = AETV_MODES["V8"]
    rng = np.random.default_rng(20260825)
    originals = [
        rng.standard_normal(mode.latents_per_gop).astype(np.float32)
        for _ in range(7)
    ]
    chunks = list(
        modulate_continuous_chunks(originals, mode_name="V8", callsign="N0CALL")
    )
    # The measured Voicemeeter/VAC path inserted about one 50 ms WASAPI block
    # at a time. Reproduce its non-symbol-aligned 375-sample correction at a
    # clean GOP boundary.
    audio = np.concatenate(
        [*chunks[:3], np.zeros(375, dtype=np.float32), *chunks[3:]]
    )
    events = []
    receiver = StreamingDemodulator(
        "W",
        continuous=True,
        mode_name="V8",
        timing_tracking=True,
        boundary_tracking=True,
        on_debug=events.append,
    )
    recovered = []
    for start in range(0, len(audio), mode.geometry.fs // 10):
        for result in receiver.feed(
            audio[start : start + mode.geometry.fs // 10]
        ):
            recovered.extend(result.gops_latents)

    assert len(recovered) == len(originals)
    assert all(
        np.corrcoef(original, decoded)[0, 1] > 0.90
        for original, decoded in zip(originals, recovered)
    )
    realignments = [
        event for event in events if event["event"] == "tracking_realign"
    ]
    # Analytic CP timing can select a nearby point within the same safe
    # prefix; payload identity/quality above is the actual recovery gate.
    assert any(abs(event["shift_samples"] - 375) <= 4 for event in realignments)
    assert not any(event["event"] == "tracking_lost" for event in events)


def test_continuous_tx_clipping_matches_checkpoint_batch_contract():
    """The stateful FIR may add delay, but must not add extra clipping."""
    rng = np.random.default_rng(20260824)
    mode = AETV_MODES["V7"]
    latents = rng.standard_normal(mode.latents_per_gop).astype(np.float32)
    latents /= np.sqrt(np.mean(latents**2))

    batch_audio = modulate_gop_stream([latents], mode_name="V7")
    live_audio = np.concatenate(list(modulate_continuous_chunks([latents], "V7")))
    batch_latents = demodulate_gop_stream(batch_audio, band="U").gops_latents[0]
    live_latents = demodulate_gop_stream(live_audio, band="U").gops_latents[0]

    # Causal filtering shifts the preamble by its group delay; after acquisition
    # the payload distortion should be numerically the same as centered batch TX.
    assert np.mean((live_latents - batch_latents) ** 2) < 1e-8


@pytest.mark.parametrize("shift", [-32, 32])
@pytest.mark.parametrize("jump_after", [1, 4])
@pytest.mark.parametrize("timing_tracking", [False, True])
def test_boundary_tracking_repairs_small_timing_jump(shift, jump_after, timing_tracking):
    """A partial-CP jump can corrupt video without losing pilot presence."""
    mode = AETV_MODES["V8"]
    rng = np.random.default_rng(20260906)
    originals = [
        rng.standard_normal(mode.latents_per_gop).astype(np.float32)
        for _ in range(12)
    ]
    chunks = list(modulate_continuous_chunks(originals, "V8", "VE7TEST"))
    before = np.concatenate(chunks[:jump_after])
    after = np.concatenate(chunks[jump_after:])
    if shift < 0:
        audio = np.concatenate([before, after[-shift:]])
    else:
        audio = np.concatenate([before, np.zeros(shift, dtype=np.float32), after])
    events = []
    receiver = StreamingDemodulator(
        "W", continuous=True, mode_name="V8", boundary_tracking=True,
        timing_tracking=timing_tracking,
        on_debug=events.append,
    )
    decoded = []
    for start in range(0, len(audio), 800):
        decoded.extend(receiver.feed(audio[start:start + 800]))
    assert len(decoded) == len(originals)
    assert all(
        np.corrcoef(original, result.gops_latents[0])[0, 1] > 0.90
        for original, result in zip(originals[jump_after + 1:], decoded[jump_after + 1:])
    )
    assert decoded[-1].callsign == "VE7TEST"
    if not timing_tracking:
        assert all(np.isnan(result.pilot_timing_ppm) for result in decoded)
    if shift < 0:
        assert any(event["event"] == "tracking_realign" and
                   abs(event["shift_samples"] - shift) <= 2 for event in events)
    else:
        # An earlier FFT window remains inside the CP; don't move a healthy
        # boundary just because another correlation peak exists nearby.
        assert not any(event["event"] == "tracking_realign" for event in events)
    assert not any(event["event"] == "tracking_lost" for event in events)


@pytest.mark.parametrize("ppm", [-500, 500])
@pytest.mark.parametrize("mode_name", ["V0", "V8", "V7"])
def test_soundcard_clock_tracking_and_boundary_correction_work_together(ppm, mode_name):
    from scipy.signal import resample_poly

    mode = AETV_MODES[mode_name]
    rng = np.random.default_rng(519)
    originals = [rng.standard_normal(mode.latents_per_gop).astype(np.float32) for _ in range(16)]
    chunks = list(modulate_continuous_chunks(originals, mode_name, "VE7TEST"))
    up, down = (2001, 2000) if ppm > 0 else (1999, 2000)
    audio = resample_poly(np.concatenate(chunks), up, down)
    jump_after = 6
    jump_sample = round(sum(len(chunk) for chunk in chunks[:jump_after]) * up / down)
    jump_samples = round(0.004 * mode.geometry.fs)
    audio = np.concatenate([audio[:jump_sample], audio[jump_sample + jump_samples:]])
    events = []
    receiver = StreamingDemodulator(
        mode.band, continuous=True, mode_name=mode_name, timing_tracking=True,
        boundary_tracking=True, on_debug=events.append,
    )
    decoded = []
    for start in range(0, len(audio), 733):
        decoded.extend(receiver.feed(audio[start:start + 733]))
    assert len(decoded) == len(originals)
    assert all(
        np.corrcoef(original, result.gops_latents[0])[0, 1] > 0.90
        for original, result in zip(originals[jump_after + 1:], decoded[jump_after + 1:])
    )
    assert decoded[-1].callsign == "VE7TEST"
    estimates = [result.pilot_timing_ppm for result in decoded if np.isfinite(result.pilot_timing_ppm)]
    assert len(estimates) >= 8
    assert np.median(estimates) == pytest.approx(-ppm, abs=80)
    assert not any(event["event"] == "tracking_lost" for event in events)


def test_payload_equalization_is_invariant_to_receive_level():
    rng = np.random.default_rng(77)
    mode = AETV_MODES["V7"]
    latents = rng.standard_normal(mode.latents_per_gop).astype(np.float32)
    audio = modulate_gop_stream([latents], mode_name="V7")
    nominal = demodulate_gop_stream(audio, band="U")
    quiet = demodulate_gop_stream(0.001 * audio, band="U")
    assert np.allclose(nominal.gops_latents[0], quiet.gops_latents[0], atol=2e-5)
    assert np.allclose(nominal.gops_weights[0], quiet.gops_weights[0], atol=2e-5)


def test_v7_acquires_calibrated_zero_db_and_corrects_cfo():
    rng = np.random.default_rng(20260825)
    mode = AETV_MODES["V7"]
    latents = rng.standard_normal(mode.latents_per_gop).astype(np.float32)
    audio = np.concatenate(list(modulate_continuous_chunks([latents], "V7")))

    for seed in range(5):
        impaired = awgn(audio, 0.0, seed=seed, fs=mode.geometry.fs)
        results = StreamingDemodulator(
            "U", continuous=True, mode_name="V7"
        ).feed(impaired)
        assert len(results) == 1
        assert results[0].pilot_coherence > 0.09

    for offset in (-20.0, 20.0):
        shifted = freq_shift(audio, offset, fs=mode.geometry.fs)
        results = StreamingDemodulator(
            "U", continuous=True, mode_name="V7"
        ).feed(shifted)
        assert len(results) == 1
        assert results[0].freq_offset == pytest.approx(offset, abs=0.1)


def test_pilot_structure_rejects_unstructured_noise():
    rng = np.random.default_rng(9)
    noise = rng.standard_normal((8, 160)) + 1j * rng.standard_normal((8, 160))
    smooth = np.ones((8, 160), dtype=np.complex128)
    assert _pilot_coherence(noise) < 0.09
    assert _pilot_coherence(smooth) > 0.99


def test_pilot_occupancy_rejects_narrow_stable_interference():
    broad = np.ones((8, 24), dtype=np.complex128)
    narrow = np.zeros((8, 24), dtype=np.complex128)
    narrow[:, 7] = 1.0

    assert _pilot_occupancy(broad, 23) > 0.99
    assert _pilot_occupancy(narrow, 23) < 0.05


def test_continuous_soundcard_tail_does_not_emit_idle_hum_gops():
    mode = AETV_MODES["V8"]
    originals = [
        np.ones(mode.latents_per_gop, dtype=np.float32) for _ in range(3)
    ]
    transmission = np.concatenate(
        list(modulate_continuous_chunks(originals, "V8", "N0CALL"))
    )
    samples = np.arange(3 * mode.geometry.fs)
    idle_hum = (
        1e-4
        * np.sin(2.0 * np.pi * 60.0 * samples / mode.geometry.fs)
    ).astype(np.float32)
    events = []
    receiver = StreamingDemodulator(
        "W",
        continuous=True,
        mode_name="V8",
        timing_tracking=True,
        boundary_tracking=True,
        on_debug=events.append,
    )
    decoded = []
    audio = np.concatenate([transmission, idle_hum])
    for start in range(0, len(audio), mode.geometry.fs // 10):
        decoded.extend(
            receiver.feed(audio[start : start + mode.geometry.fs // 10])
        )

    assert len(decoded) == len(originals)
    assert any(
        event["event"] == "tracking_weak"
        and "occupancy" in event.get("reason", "")
        for event in events
    )


def test_pilot_snr_estimator_subtracts_noise_from_total_power():
    rng = np.random.default_rng(20260823)
    # U-band physical reference SNR is per-carrier SNR times 8000/2500.
    target_db = 0.0
    carrier_snr = 10 ** (target_db / 10.0) / (8000.0 / 2500.0)
    noise_power = 1.0 / carrier_snr
    noise = np.sqrt(noise_power / 2.0) * (
        rng.standard_normal((256, 160))
        + 1j * rng.standard_normal((256, 160))
    )
    estimate = _estimate_snr_db(1.0 + noise, band="U")
    assert estimate == pytest.approx(target_db, abs=0.7)


def test_pilot_snr_ignores_common_phase_rotation():
    rng = np.random.default_rng(20260824)
    noise = 0.08 * (
        rng.standard_normal((64, 160))
        + 1j * rng.standard_normal((64, 160))
    )
    stationary = 1.0 + noise
    rotating = stationary * np.exp(1j * 2.6 * np.arange(64))[:, None]
    assert _estimate_snr_db(rotating, band="W") == pytest.approx(
        _estimate_snr_db(stationary, band="W"), abs=0.05
    )


def test_soundcard_pilot_diagnostics_separate_timing_from_evm():
    """A fractional FFT timing walk is an equalizable channel slope, not noise."""
    geom = BAND_W
    frames = 32
    timing_ppm = 500.0
    samples_per_frame = geom.fs / 8.0
    sample_step = timing_ppm * 1e-6 * samples_per_frame
    frequencies = geom.carrier0_hz + RS * np.arange(geom.latent_carriers)
    frame_index = np.arange(frames)[:, None]
    pilots = np.exp(
        2j
        * np.pi
        * frame_index
        * frequencies[None, :]
        * sample_step
        / geom.fs
    )
    raw_snr = _estimate_snr_db(pilots, band="W")
    corrected_snr, evm_pct, measured_ppm = _pilot_temporal_diagnostics(
        pilots, band="W", remove_timing=True
    )
    assert raw_snr < 20.0
    assert corrected_snr > 100.0
    assert evm_pct < 1e-4
    assert measured_ppm == pytest.approx(timing_ppm, abs=0.01)
    untracked_noise = _payload_noise_variances(
        pilots, geom.latent_carriers
    )[0]
    tracked_noise = _payload_noise_variances(
        pilots,
        geom.latent_carriers,
        band="W",
        remove_timing=True,
    )[0]
    assert untracked_noise > 1e-3
    assert tracked_noise <= 1e-9


def test_phase_aware_channel_interpolation_preserves_rotating_gain():
    before = np.ones(16, dtype=np.complex128)
    after = np.exp(1j * 2.8) * before
    midpoint = _interpolate_channel_phase_aware(before, after, 0.5)
    assert np.abs(midpoint) == pytest.approx(np.ones(16), abs=1e-12)
    assert np.angle(midpoint) == pytest.approx(np.full(16, 1.4), abs=1e-12)


def test_payload_interpolation_preserves_common_rotation_and_selective_fades():
    before = np.ones(45, dtype=np.complex128)
    after = np.exp(2.8j) * before
    midpoint = _interpolate_payload_channel(before, after, 0.5)
    assert np.allclose(midpoint, np.exp(1.4j), atol=1e-12)
    # One carrier crosses a multipath null while the rest of the bank is stable.
    after = before.copy()
    after[20] = -1.0
    midpoint = _interpolate_payload_channel(before, after, 0.5)
    assert abs(midpoint[20]) < 1e-12
    assert np.allclose(midpoint[:20], 1.0)


@pytest.mark.parametrize("delay_ms", [0.0, 0.6, 4.0])
def test_pilot_denoising_reduces_noise_without_erasing_multipath(delay_ms):
    rng = np.random.default_rng(731)
    carriers = np.arange(45) * 50.0
    h = 1.0 + 0.7 * np.exp(-2j * np.pi * carriers * delay_ms / 1000.0)
    # Add an FFT-window phase slope, which must not cause carrier cancellation.
    h *= np.exp(0.65j * np.arange(45))
    clean = np.broadcast_to(h, (96, 45)).copy()
    noise = 0.08
    observed = clean + np.sqrt(noise / 2) * (
        rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
    )
    estimate = _denoise_pilot_channels(observed, noise)
    assert np.mean(abs(estimate - clean) ** 2) < np.mean(abs(observed - clean) ** 2)
    assert np.array_equal(_denoise_pilot_channels(clean, 1e-12), clean)


@pytest.mark.parametrize("mode_name", ["V0", "V8", "V7", "AC16"])
@pytest.mark.parametrize("offset", [0.4, -75.0, 120.0, -12.5, 12.5])
def test_blind_acquisition_corrects_cfo_on_quiet_late_entry(mode_name, offset):
    mode = AETV_MODES[mode_name]
    rng = np.random.default_rng(906)
    originals = [
        rng.standard_normal(mode.latents_per_gop).astype(np.float32)
        for _ in range(17)
    ]
    tx = np.concatenate(list(modulate_continuous_chunks(originals, mode_name, "VE7TEST")))
    shifted = freq_shift(tx, offset, fs=mode.geometry.fs)
    start = int(3.125 * mode.geometry.fs)
    audio = shifted[start:start + 12 * mode.geometry.fs] * 1e-4
    acquired = blind_acquire_continuous_payload(audio, mode)
    assert acquired.freq_offset == pytest.approx(offset, abs=0.1)
    assert acquired.beacon.callsign == "VE7TEST"
    result = demodulate_tracked_gop(
        audio[acquired.payload_start:acquired.payload_start + mode.geometry.fs],
        mode, acquired.freq_offset,
    )
    recovered = result.gops_latents[0] * result.gops_weights[0]
    assert max(np.corrcoef(recovered, original)[0, 1] for original in originals) > 0.90


def test_new_transmission_does_not_inherit_previous_beacon_identity():
    mode = AETV_MODES["V8"]
    rng = np.random.default_rng(862)
    gops = [rng.standard_normal(mode.latents_per_gop).astype(np.float32) for _ in range(7)]
    first = np.concatenate(list(modulate_continuous_chunks(gops, "V8", "VE7OLD")))
    second = np.concatenate(list(modulate_continuous_chunks(gops[:2], "V8", "VE7NEW")))
    rx = StreamingDemodulator("W", continuous=True, mode_name="V8", boundary_tracking=True)
    identified = rx.feed(first)
    assert identified[-1].callsign == "VE7OLD"
    rx.feed(np.zeros(4 * mode.geometry.fs, dtype=np.float32))
    received = []
    for start in range(0, len(second), 800):
        received.extend(rx.feed(second[start:start + 800]))
    assert len(received) == 2
    assert all(result.callsign == "" and result.beacon is None for result in received)


def test_strong_wrong_mode_header_cannot_feed_selected_model():
    mode = AETV_MODES["V1"]
    rng = np.random.default_rng(18)
    latents = rng.standard_normal(mode.latents_per_gop).astype(np.float32)
    tx = np.concatenate(list(modulate_continuous_chunks([latents], "V1", "VE7TEST")))
    with pytest.raises(SyncError, match="mode header identifies V1, expected V8"):
        demodulate_gop_stream(tx, band="W", expected_mode=AETV_MODES["V8"])


def test_noisy_pilots_do_not_report_a_spurious_sample_clock():
    rng = np.random.default_rng(612)
    pilots = np.ones((8, BAND_W.carriers), dtype=complex)
    pilots += 1.5 * (rng.standard_normal(pilots.shape) + 1j * rng.standard_normal(pilots.shape))
    raw_snr, _, _ = _pilot_temporal_diagnostics(pilots, band="W")
    corrected_snr, _, ppm = _pilot_temporal_diagnostics(pilots, band="W", remove_timing=True)
    assert np.isnan(ppm)
    assert corrected_snr == pytest.approx(raw_snr)


def test_tracked_gop_refines_stale_frequency_offset_from_pilots():
    rng = np.random.default_rng(20260825)
    mode = AETV_MODES["V8"]
    original = rng.standard_normal(mode.latents_per_gop).astype(np.float32)
    chips = beacon.generate_beacon_chips(
        n_frames=FRAMES_PER_GOP,
        callsign="N0CALL",
        mode_index=mode.index,
    )
    payload = _payload_wave(original, chips, mode, interleave=True)
    actual_offset = 1.1
    shifted = freq_shift(payload, actual_offset, fs=mode.geometry.fs)
    result = demodulate_tracked_gop(shifted, mode, freq_offset=4.4)
    assert result.freq_offset == pytest.approx(actual_offset, abs=0.03)
    assert np.corrcoef(original, result.gops_latents[0])[0, 1] > 0.99


def test_payload_confidence_tracks_pilot_noise_power():
    received = np.ones(16, dtype=np.complex128)
    channel = np.ones(16, dtype=np.complex128)
    _, clean_weights = _equalize_payload_symbol(received, channel, 0.01)
    _, noisy_weights = _equalize_payload_symbol(received, channel, 10.0)
    assert np.mean(clean_weights) > 0.98
    assert np.mean(noisy_weights) < 0.10


def test_continuous_v7_receiver_can_join_after_initial_header():
    mode = AETV_MODES["V7"]
    rng = np.random.default_rng(20260826)
    # Real encoder latents occupy the payload carriers. All-zero payloads form
    # an artificial sequence of mostly empty OFDM symbols that can correlate
    # with a repeated pilot and are not representative of a transmitted GOP.
    gops = [
        rng.standard_normal(mode.latents_per_gop).astype(np.float32)
        for _ in range(18)
    ]
    audio = np.concatenate(list(modulate_continuous_chunks(gops, "V7", "VE7TEST")))
    # Enter at an arbitrary point well after the only RF preamble/header.
    audio = audio[42000:]
    events = []
    receiver = StreamingDemodulator(mode.band, continuous=True, on_debug=events.append)
    decoded = []
    for start in range(0, len(audio), 733):
        decoded.extend(receiver.feed(audio[start : start + 733]))
    assert decoded
    assert decoded[-1].callsign == "VE7TEST"
    assert any(
        event["event"] in {"blind_acquired", "preamble_candidate"}
        for event in events
    )


@pytest.mark.parametrize("boundary_tracking", [False, True])
def test_continuous_v8_receiver_defers_false_preamble_and_blind_joins_with_audio(
    boundary_tracking,
):
    """A late V8 join must not let background audio pin a weak payload peak."""
    mode = AETV_MODES["V8"]
    rng = np.random.default_rng(20260827)
    gops = [
        rng.standard_normal(mode.latents_per_gop).astype(np.float32)
        for _ in range(16)
    ]
    transmission = np.concatenate(
        list(
            modulate_continuous_chunks(
                gops, "V8", "N0CALL", total_gops=len(gops)
            )
        )
    )
    # Enter well after the only preamble/header and mix in quiet, speech-like
    # non-bin-aligned tones. Continuous OFDM payload plus this audio produces
    # weak accidental preamble/header scores before the blind window matures.
    mixed = transmission[25000:].copy()
    samples = np.arange(len(mixed))
    background = 0.05 * (
        0.55 * np.sin(2 * np.pi * 733 * samples / mode.geometry.fs)
        + 0.30 * np.sin(2 * np.pi * 1191 * samples / mode.geometry.fs)
        + 0.15 * np.sin(2 * np.pi * 2017 * samples / mode.geometry.fs)
    )
    mixed += background.astype(np.float32)

    events = []
    receiver = StreamingDemodulator(
        "W",
        continuous=True,
        mode_name="V8",
        timing_tracking=not boundary_tracking,
        boundary_tracking=boundary_tracking,
        on_debug=events.append,
    )
    decoded = []
    for start in range(0, len(mixed), mode.geometry.fs // 10):
        decoded.extend(
            receiver.feed(mixed[start : start + mode.geometry.fs // 10])
        )

    assert decoded
    assert decoded[-1].callsign == "N0CALL"
    assert any(event["event"] == "blind_acquired" for event in events)
    assert any(
        event["event"] == "candidate_rejected"
        and "jointly ambiguous" in event.get("reason", "")
        for event in events
    )
    assert all(result.pilot_coherence > 0.90 for result in decoded)
    assert all(np.mean(result.gops_weights[0]) > 0.90 for result in decoded)


def test_continuous_v7_receiver_keeps_looking_when_started_before_tx():
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(7)]
    transmission = np.concatenate(
        list(modulate_continuous_chunks(gops, "V7", "VE7TEST"))
    )
    # Starting reception in quiet/noisy spectrum used to put the state machine
    # permanently into blind-acquisition mode before the one-time preamble
    # arrived. Keep the prefix below the 12-second late-join observation time
    # so this specifically exercises continued startup-preamble searching.
    audio = np.concatenate(
        [np.zeros(2 * mode.geometry.fs, dtype=np.float32), transmission]
    )
    events = []
    receiver = StreamingDemodulator(
        mode.band, continuous=True, on_debug=events.append
    )
    decoded = []
    # Match the GUI's default two-second polling cadence. Acquisition must be
    # invariant to a preamble landing anywhere inside a large callback batch.
    batch = 2 * mode.geometry.fs
    for start in range(0, len(audio), batch):
        decoded.extend(receiver.feed(audio[start : start + batch]))

    assert len(decoded) == 7
    assert decoded[-1].callsign == "VE7TEST"
    assert not any(event["event"] == "blind_acquired" for event in events)


@pytest.mark.parametrize("boundary_tracking", [False, True])
def test_continuous_v7_tracking_stops_at_post_transmission_noise(boundary_tracking):
    mode = AETV_MODES["V7"]
    gops = [np.zeros(mode.latents_per_gop, dtype=np.float32) for _ in range(7)]
    transmission = np.concatenate(
        list(modulate_continuous_chunks(gops, "V7", "VE7TEST"))
    )
    noise = np.random.default_rng(7).standard_normal(
        3 * mode.geometry.fs
    ).astype(np.float32)
    events = []
    receiver = StreamingDemodulator(
        mode.band, continuous=True, on_debug=events.append,
        boundary_tracking=boundary_tracking,
    )
    decoded = []
    audio = np.concatenate([transmission, noise])
    for start in range(0, len(audio), 4096):
        decoded.extend(receiver.feed(audio[start : start + 4096]))

    assert len(decoded) == 7
    assert decoded[-1].callsign == "VE7TEST"
    assert any(event["event"] == "tracking_lost" for event in events)


def test_v7_header_repetition_survives_loss_of_legacy_carriers():
    chips = encode_header(AETV_MODES["V7"].index)
    carriers = _header_carriers(chips, AETV_MODES["V7"].geometry.carriers)
    # Simulate a deep fade over the legacy first copy. The copies elsewhere in
    # the 8 kHz channel still identify the protocol and mode.
    carriers[:24] = 0.0
    legacy, combined = _header_candidates(carriers)
    assert decode_header(legacy) != (AETV_MODES["V7"].index, PROTOCOL_VERSION)
    assert decode_header(combined) == (AETV_MODES["V7"].index, PROTOCOL_VERSION)


def test_gop_framing_and_interleaving():
    for band, geom in [("N", BAND_N), ("W", BAND_W), ("M", BAND_M), ("U", BAND_U)]:
        latents = np.random.randn(geom.latents_per_gop).astype(np.float32)
        beacon_chips = np.ones(32, dtype=np.float32)

        packed = framing.pack_gop_symbols(latents, beacon_chips, band=band, interleave=True)
        assert packed.shape == (32, geom.carriers)
        if band == "U":
            assert np.all(packed[:, geom.latent_carriers] == 1.0 + 1.0j)
            assert np.all(packed[:, geom.beacon_carrier] == 1.0 + 1.0j)

        unpacked_lat, weights = framing.unpack_gop_symbols(
            packed, np.ones((32, geom.carriers), dtype=np.float32), band=band, interleave=True
        )
        assert np.allclose(unpacked_lat, latents, atol=1e-5)


@pytest.mark.parametrize("mode_name", ["V0", "V1", "V2", "V3", "V4", "V5", "V8"])
def test_aetv_autoencoder_forward_backward(mode_name):
    mode_spec = AETV_MODES[mode_name]
    model = AETVAutoencoder(mode=mode_spec, width=32, causal=mode_spec.causal)
    
    # Input video tensor (B, 3, T, H, W)
    b = 1
    video = torch.rand(b, 3, mode_spec.gop_frames, mode_spec.height, mode_spec.width, requires_grad=True)
    
    # Encoder produces unit-RMS latents
    latents = model.encoder(video)
    assert latents.shape == (b, mode_spec.latents_per_gop)
    rms = latents.square().mean().sqrt().item()
    assert rms == pytest.approx(1.0, abs=1e-2)

    # Decoder reconstructs video
    recon = model.decoder(latents, torch.ones_like(latents), output_shape=(mode_spec.gop_frames, mode_spec.height, mode_spec.width))
    assert recon.shape == video.shape
    
    # Backpropagation gradient flow
    loss = F.mse_loss(recon, video)
    loss.backward()
    assert video.grad is not None
    assert torch.isfinite(video.grad).all()


def test_v8_compact_preserves_frame_axis_and_latent_order():
    mode = AETV_MODES["V8"]
    model = AETVAutoencoder(
        mode=mode, width=32, latent_channels=6, compact=True,
        causal=mode.causal,
    )
    video = torch.rand(1, 3, mode.gop_frames, mode.height, mode.width)

    grid = model.encoder.encoder(video)
    assert grid.shape == (1, 6, 6, 7, 12)
    assert model.decoder._get_grid_shape(video.shape[-3:]) == (6, 7, 12)

    latents = model.encoder(video)
    recon = model.decoder(latents, torch.ones_like(latents))
    assert recon.shape == video.shape


def test_aetv_latent_channel_stage1():
    channel = AETVLatentChannel()
    z = torch.randn(2, 2816, requires_grad=True)
    noisy_z, weights = channel(z)
    assert noisy_z.shape == z.shape
    assert weights.shape == z.shape
    loss = (noisy_z * weights).sum()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_aetv_channel_ota_focus_mixture_can_override_broad_range():
    generator = torch.Generator().manual_seed(7)
    channel = AETVLatentChannel(
        AETVChannelConfig(
            snr_db_range=(-20.0, -20.0),
            snr_focus_range=(20.0, 20.0),
            p_snr_focus=1.0,
        )
    )
    z = torch.zeros(8, 4096)
    noisy, _ = channel(z, generator=generator)
    # 20 dB amplitude SNR produces sigma=0.1 and variance ~=0.01. Sampling
    # the broad -20 dB range instead would produce variance ~=100.
    assert noisy.square().mean().item() == pytest.approx(0.01, rel=0.08)


def test_measured_40m_training_mixture_matches_ota_delay_and_doppler():
    cfg = AETVChannelConfig(
        p_fading=1.0,
        p_measured_path=1.0,
        measured_doppler_range_hz=(0.235, 0.235),
        measured_delay_range_ms=(0.6, 0.6),
        measured_echo_power_db_range=(0.0, 0.0),
    )
    channel = AETVWaveformChannel("W", cfg=cfg)

    # Across random tap phases, the new sum-of-sinusoids generator preserves
    # the Jakes correlation at the capture's fitted 0.235 Hz Doppler. The old
    # smoothed-noise implementation collapsed this to roughly 0.22.
    doppler = torch.full((2048,), 0.235)
    taps = channel._smooth_gains(
        len(doppler),
        doppler,
        torch.device("cpu"),
        torch.Generator().manual_seed(23),
    )
    correlation = (taps[:, 0] * taps[:, -1].conj()).mean()
    normalization = torch.sqrt(
        taps[:, 0].abs().square().mean()
        * taps[:, -1].abs().square().mean()
    )
    correlation /= normalization
    assert correlation.real.item() == pytest.approx(0.545, abs=0.06)
    assert correlation.imag.item() == pytest.approx(0.0, abs=0.06)

    transfer, measured = channel._fading(
        128, torch.device("cpu"), torch.Generator().manual_seed(24)
    )
    assert measured.all()
    carrier_power = transfer.abs().square()
    carrier_power -= carrier_power.mean(dim=2, keepdim=True)
    delays_ms = torch.linspace(0.2, 1.2, 101)
    delay_phasors = torch.exp(
        2j
        * np.pi
        * channel.carrier_freqs[:, None]
        * delays_ms[None, :]
        * 1e-3
    )
    delay_score = torch.abs(
        torch.einsum(
            "bsc,ct->bst", carrier_power.to(torch.complex64), delay_phasors
        )
    ).mean(dim=(0, 1))
    fitted_delay_ms = delays_ms[delay_score.argmax()].item()
    assert fitted_delay_ms == pytest.approx(0.6, abs=0.05)

    assert FADING_PRESETS["ota40m"].delay_ms == pytest.approx(0.6)
    assert FADING_PRESETS["ota40m"].doppler_hz == pytest.approx(0.24)


def test_aetv_waveform_channel_stage2():
    torch.manual_seed(0)
    for band in ["N", "W"]:
        channel = AETVWaveformChannel(
            band=band,
            cfg=AETVChannelConfig(snr_db_range=(30.0, 30.0), p_fading=0.0),
        )
        n_latents = channel.N_LATENTS
        z = torch.randn(1, n_latents, requires_grad=True)
        noisy_z, weights = channel(z)
        assert noisy_z.shape == z.shape
        assert weights.shape == z.shape
        
        # High SNR should give low error
        err = F.mse_loss(noisy_z, z)
        assert err.item() < 0.1
        
        # Gradient flow through differentiable OFDM waveform
        err.backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()


def test_aetv_end_to_end_modem_clean_loopback():
    rng = np.random.default_rng(0)
    for mode_name, band, geom in [
        ("V0", "N", BAND_N),
        ("V1", "W", BAND_W),
        ("V8", "W", BAND_W),
        ("V9", "M", BAND_M),
        ("V7", "U", BAND_U),
    ]:
        gop_lat = rng.standard_normal(geom.latents_per_gop).astype(np.float32)
        audio = modulate_gop_stream([gop_lat], mode_name=mode_name, callsign="N0CALL")
        assert len(audio) > 0
        demod_res = demodulate_gop_stream(audio, band=band, drift_track="off")
        assert demod_res.frames_received >= 8
        assert len(demod_res.gops_latents) >= 1
        recovered_lat = demod_res.gops_latents[0]
        corr = np.corrcoef(gop_lat, recovered_lat)[0, 1]
        assert corr > 0.95, f"{mode_name}: expected high correlation on clean loopback, got {corr:.3f}"


def test_v7_tracked_gops_match_continuous_batch_equalization():
    """Later streaming GOPs must not be level-shrunk by synthetic sync audio."""
    rng = np.random.default_rng(20260823)
    originals = [
        rng.standard_normal(BAND_U.latents_per_gop).astype(np.float32)
        for _ in range(2)
    ]
    audio = np.concatenate(
        list(modulate_continuous_chunks(originals, mode_name="V7", callsign="N0CALL"))
    )
    batch = demodulate_gop_stream(audio, band="U", drift_track="off")
    streaming = StreamingDemodulator("U", continuous=True, mode_name="V7")
    tracked = []
    for start in range(0, len(audio), BAND_U.fs // 10):
        for result in streaming.feed(audio[start : start + BAND_U.fs // 10]):
            tracked.extend(result.gops_latents)

    assert len(tracked) == len(batch.gops_latents) == 2
    for original, expected, recovered in zip(originals, batch.gops_latents, tracked):
        relative_difference = np.mean((recovered - expected) ** 2) / np.mean(original**2)
        # The batch LMMSE estimate also sees the neighbouring GOP's pilots and
        # whole-transmission statistics; a level shrink would be ~1e-2.
        assert relative_difference < 1e-3
