"""Regression tests for the experimental V8 beacon transport on QuadRF."""

import numpy as np
import pytest
import torch

from aetv.beacon import encode_superframe
from aetv.quadrf_phy import (
    QUADRF_ACTIVE_BINS,
    QUADRF_FS,
    QUADRF_GOP_SAMPLES,
    QUADRF_LATENTS_PER_GOP,
    QUADRF_NCP,
    QUADRF_NSYM,
    QUADRF_TOTAL_SYMS,
    modulate_quadrf_gop,
)
from aetv.quadrf_sync import (
    QUADRF_ACQUISITION_WORD,
    QuadRFLockError,
    acquire_quadrf_bookends,
    acquire_quadrf_timing,
    add_quadrf_beacons,
    decode_quadrf_beacons,
    estimate_quadrf_inband_snr,
    _match_quadrf_beacon_codebook,
)


@pytest.mark.parametrize("size", [1, 255, 256, 517, 131072])
def test_carrier_mix_matches_sample_clock_across_blocks(size):
    from aetv.quadrf_receive import _mix

    rate, offset = 512000, -109321.25
    iq = np.full((4, size), 0.75 + 0.5j, np.complex64)
    reference = np.exp((-2j * np.pi * offset / rate) * np.arange(size))
    np.testing.assert_allclose(_mix(iq, offset, rate), iq * reference, rtol=2e-6, atol=1e-7)


def test_live_q250_recovers_a_short_burst_after_idle_searches():
    from scipy import signal
    from aetv.q250_live import BASE_RATE, LiveQ250, make_burst

    rng = np.random.default_rng(43)
    latents = rng.standard_normal((3, QUADRF_LATENTS_PER_GOP), dtype=np.float32)
    body = signal.resample_poly(make_burst(latents, "QRF", 0.6, preroll=True), 2, 1)
    # The burst arrives between scans on an already-running receiver.
    idle = np.exp(2j * np.pi * 38000 / BASE_RATE * np.arange(2 * BASE_RATE + 19357))
    iq = np.concatenate((0.015 * idle, body, np.zeros(BASE_RATE // 2))).astype(np.complex64)
    receiver = LiveQ250(1)
    recovered = [
        gop.counter for start in range(0, len(iq), 32768)
        for gop in receiver.feed(iq[None, start:start + 32768]) if gop.callsign == "QRF"
    ]
    assert recovered[-3:] == [0, 1, 2]


@pytest.mark.parametrize("offset", [-111500, -10000, 124000])
def test_auto_correction_uses_nominal_rf_even_with_a_saved_manual_offset(monkeypatch, offset):
    from contextlib import contextmanager
    from threading import Event
    from scipy import signal
    from aetv import q250_live as live
    from aetv.config import AETV_MODES
    from aetv.sdr import IQPreview
    from aetv.settings import StationSettings

    rng = np.random.default_rng(32)
    payload = rng.normal(size=(4, QUADRF_LATENTS_PER_GOP)).astype(np.float32)
    burst = live.make_burst(payload, "QRF", 0.6, preroll=True)
    raw = signal.resample_poly(burst, 4, 1)
    raw *= np.exp(2j * np.pi * (live.RX_IF + offset) * np.arange(len(raw)) / live.RX_RATE)
    if offset == -111500:
        # A stationary line at nominal RF can dominate the nearby on-air guard.
        raw += 0.5 * np.exp(2j * np.pi * live.RX_IF * np.arange(len(raw)) / live.RX_RATE)

    @contextmanager
    def hardware(settings, cancel):
        yield (raw[None, i:i+32768] for i in range(0, len(raw), 32768)), live.RX_RATE, live.RX_IF

    monkeypatch.setattr(live, "receive_iq", hardware)
    cfg = StationSettings(mode="Q250", rx_source="pluto", sdr_rx_correction_hz=111000)
    preview = IQPreview(live.RX_RATE, 5.8e9, AETV_MODES["Q250"])
    results = []
    live.capture_q250(cfg, Event(), results.append, preview, {})
    assert [r.counter for r in results] == list(range(len(payload)))
    assert all(r.callsign == "QRF" and abs(r.freq_offset - offset) < 30 for r in results)
    assert preview.frequency_hz - preview.lo_hz == live.RX_IF
    for gop, expected in zip(results, payload):
        actual, _ = live.demodulate_quadrf_rx(gop.iq)
        assert np.corrcoef(actual, expected)[0, 1] > 0.97


def test_q250_decodes_rtl_byte_stream_at_70_cm(monkeypatch):
    from contextlib import contextmanager
    from io import BytesIO
    from threading import Event
    from types import SimpleNamespace
    from scipy import signal
    from aetv import q250_live as live
    from aetv.config import AETV_MODES
    from aetv.sdr import IQPreview
    from aetv.settings import StationSettings

    rng = np.random.default_rng(42)
    payload = rng.standard_normal((4, QUADRF_LATENTS_PER_GOP), dtype=np.float32)
    burst = live.make_burst(payload, "QRF", 0.6)
    raw = signal.resample_poly(burst, 4, 1)
    raw *= np.exp(2j * np.pi * (live.RX_IF + 1250) * np.arange(len(raw)) / live.RX_RATE)
    samples = np.rint(127.5 + 128 * raw.view(np.float32)).clip(0, 255).astype(np.uint8)

    @contextmanager
    def radio(settings, tune, rate, *, stderr):
        assert settings.rtl_serial == "1002"
        assert tune == 441394000
        assert rate == 1024000
        yield SimpleNamespace(stdout=BytesIO(samples.tobytes()), poll=lambda: 0)

    monkeypatch.setattr(live, "start_rtl_iq", radio)
    settings = StationSettings(mode="Q250", rx_source="rtlsdr", rtl_serial="1002", sdr_frequency_mhz=441.65)
    preview = IQPreview(live.RX_RATE, 441650000, AETV_MODES["Q250"])
    results = []
    with pytest.raises(RuntimeError, match="RTL-SDR 1002 stopped producing I/Q"):
        live.capture_q250(settings, Event(), results.append, preview, {"source_discontinuities": 0})

    assert [gop.counter for gop in results] == list(range(len(payload)))
    assert all(gop.callsign == "QRF" and abs(gop.freq_offset - 1250) < 30 for gop in results)
    assert preview.lo_hz == 441394000
    for gop, expected in zip(results, payload):
        actual, _ = live.demodulate_quadrf_rx(gop.iq)
        assert np.corrcoef(actual, expected)[0, 1] > 0.97


def test_q250_receive_tuning_keeps_dc_outside_the_waterfall_and_video_band():
    from aetv.config import AETV_MODES
    from aetv.q250_live import PILOT_HZ, RX_IF, RX_RATE
    from aetv.sdr import IQPreview
    from aetv.settings import StationSettings

    preview = IQPreview(RX_RATE, 5.8e9, AETV_MODES["Q250"])
    correction = StationSettings(mode="Q250").rx_correction_limit_hz
    assert RX_IF - correction - 96000 > 20000
    assert RX_IF + correction + PILOT_HZ < RX_RATE / 2
    assert preview.display_span_hz / 2 < min(RX_IF, RX_RATE / 2 - RX_IF)


def test_q250_tx_places_video_at_requested_rf_away_from_transmitter_dc():
    from aetv import q250_live as live

    rf = 5_800_123_000
    lo = live._quadrf_lo(rf, live.RADIO_IF)
    shift = rf - lo
    assert lo % 10000 == 0 and abs(shift - live.RADIO_IF) <= 5000
    rng = np.random.default_rng(43)
    latent = rng.normal(size=(1, QUADRF_LATENTS_PER_GOP)).astype(np.float32)
    iq = live.make_burst(latent, "QRF", 0.7)
    samples = np.concatenate(list(live._radio_blocks([iq], live.RADIO_RATE, shift, 32768)))
    segment = samples[200000:200000+65536]
    power = abs(np.fft.fft(segment * np.hanning(len(segment))))**2
    hz = np.fft.fftfreq(len(segment), 1 / live.RADIO_RATE)
    assert abs(lo + hz[np.argmax(power)] - (rf + live.PILOT_HZ)) < 40
    assert power[abs(hz) < 8000].mean() < 1e-5 * power[abs(hz - shift) < 96000].mean()


def test_live_q250_recovers_verified_payload_before_a_late_lock(monkeypatch):
    from scipy import signal
    from aetv import q250_live

    rng = np.random.default_rng(44)
    latents = rng.standard_normal((12, QUADRF_LATENTS_PER_GOP), dtype=np.float32)
    iq = signal.resample_poly(q250_live.make_burst(latents, "QRF", 0.6, preroll=True), 2, 1)
    seconds = np.arange(len(iq)) / q250_live.BASE_RATE
    iq *= np.exp(2j * np.pi * (2500 * seconds + 175 * seconds**2)).astype(np.complex64)
    receiver = q250_live.LiveQ250(1)
    acquire = q250_live.acquire_quadrf_timing

    def delayed_lock(*args):
        if start < 3 * q250_live.BASE_RATE:
            raise QuadRFLockError("timing not yet verified")
        return acquire(*args)

    monkeypatch.setattr(q250_live, "acquire_quadrf_timing", delayed_lock)
    recovered = []
    for start in range(0, len(iq), 32768):
        recovered.extend(receiver.feed(iq[None, start:start + 32768]))
    payload = [gop for gop in recovered if gop.counter < len(latents)]
    assert [gop.counter for gop in payload] == list(range(len(latents)))
    for gop, expected in zip(payload, latents):
        actual, _ = q250_live.demodulate_quadrf_rx(gop.iq)
        assert np.corrcoef(expected, actual)[0, 1] > 0.97


def test_q250_radio_blocks_preserve_the_sample_clock_across_uneven_chunks():
    from aetv.q250_live import RADIO_RATE, _radio_blocks
    from scipy import signal

    rng = np.random.default_rng(22)
    iq = (rng.normal(size=3500) + 1j * rng.normal(size=3500)).astype(np.complex64)
    offset = 350123.42
    blocks = list(_radio_blocks(np.split(iq, [1, 27, 2050, 3125]), RADIO_RATE, offset, 1024))
    actual = np.concatenate(blocks)
    taps = 8 * signal.firwin(161, 1 / 8, window=("kaiser", 5))
    expected = signal.upfirdn(taps, iq, up=8)[:len(iq) * 8]
    expected *= np.exp(2j * np.pi * offset * np.arange(len(expected)) / RADIO_RATE)
    assert all(len(block) == 1024 for block in blocks)
    np.testing.assert_allclose(actual[:len(expected)], expected, atol=2e-6)
    assert not np.any(actual[len(expected):])


def test_open_ended_q250_keys_before_source_finishes_and_cancels_cleanly(monkeypatch):
    from contextlib import contextmanager
    from threading import Event
    from types import SimpleNamespace
    from aetv import q250_live as live
    from aetv.settings import StationSettings

    stopped, closed = Event(), Event()
    power = SimpleNamespace(value="1")
    writes = []

    def frames():
        try:
            while not stopped.is_set():
                yield np.ones(QUADRF_LATENTS_PER_GOP, np.float32)
        finally:
            closed.set()

    def write(block):
        assert power.value == "0" and not closed.is_set()
        writes.append(len(block))
        if len(writes) == 16:
            stopped.set()

    @contextmanager
    def radio(settings, receive):
        try:
            control = SimpleNamespace(find_channel=lambda *_: SimpleNamespace(attrs={"powerdown": power}))
            yield SimpleNamespace(tx=write, sample_rate=live.RADIO_RATE, tx_lo=5.8e9-live.RADIO_IF, _ctrl=control)
        finally:
            power.value = "1"

    monkeypatch.setattr(live, "_pluto", radio)
    settings = StationSettings(mode="Q250", tx_backend="pluto", sdr_frequency_mhz=5800)
    assert not live.transmit_q250(frames(), settings, stopped, lambda _: None)
    assert len(writes) == 16 and power.value == "1" and closed.is_set()


def test_packaged_quadrf_receiver_acquires_four_channel_capture():
    from aetv.quadrf_smoke import quadrf_receive_smoke

    report = quadrf_receive_smoke()
    assert report["verified_gops"] == 3
    assert report["latent_correlation"] > 0.99


def test_quadrf_beacon_preserves_payload_and_recovers_gop_counters():
    generator = torch.Generator().manual_seed(19)
    gops = modulate_quadrf_gop(
        torch.randn((4, QUADRF_LATENTS_PER_GOP), generator=generator),
        waveform_mode="dfts_ofdm",
    ).numpy()
    beacon = add_quadrf_beacons(gops)

    def payload(gops):
        symbols = gops[:, :QUADRF_TOTAL_SYMS * QUADRF_NSYM].reshape(4, QUADRF_TOTAL_SYMS, QUADRF_NSYM)
        return np.fft.fft(symbols[:, :, QUADRF_NCP:], axis=-1)[:, :, QUADRF_ACTIVE_BINS]

    np.testing.assert_allclose(payload(beacon), payload(gops), atol=3e-6)
    assert decode_quadrf_beacons(beacon) == [
        {"gop": i, "counter": i, "callsign": "QRF"} for i in range(4)
    ]
    assert decode_quadrf_beacons(gops) == []


def test_quadrf_timing_checks_pilot_train_and_sample_clock():
    generator = torch.Generator().manual_seed(37)
    gops = modulate_quadrf_gop(
        torch.randn((5, QUADRF_LATENTS_PER_GOP), generator=generator),
        waveform_mode="dfts_ofdm",
    ).numpy()
    start_offset = 4013
    period = QUADRF_GOP_SAMPLES + 3
    burst = np.pad(np.pad(gops, ((0, 0), (0, 3))).ravel(), (start_offset, 3022))
    noise = np.random.default_rng(22).standard_normal((4, len(burst), 2), dtype=np.float32)
    noise_iq = (noise[..., 0] + 1j * noise[..., 1]) / np.sqrt(2)
    start, fs, _, _ = acquire_quadrf_timing(burst[None, :] + noise_iq, len(gops))
    assert start == pytest.approx(start_offset, abs=1)
    assert fs == pytest.approx(QUADRF_FS * period / QUADRF_GOP_SAMPLES, abs=1)
    with pytest.raises(QuadRFLockError):
        acquire_quadrf_timing(noise_iq, len(gops))


def test_quadrf_occupied_snr_estimate_under_awgn():
    generator = torch.Generator().manual_seed(85)
    gops = modulate_quadrf_gop(
        torch.randn((12, QUADRF_LATENTS_PER_GOP), generator=generator),
        waveform_mode="dfts_ofdm",
    ).numpy()
    preamble = gops[:, QUADRF_NCP:QUADRF_NSYM]
    pilot_power = np.mean(np.abs(np.fft.fft(preamble, axis=-1)[:, QUADRF_ACTIVE_BINS]) ** 2)
    noise_power = pilot_power / ((QUADRF_NSYM - QUADRF_NCP) * 10 ** (-6 / 10))
    noise = np.random.default_rng(67).standard_normal((*gops.shape, 2), dtype=np.float32)
    noisy = gops + (noise[..., 0] + 1j * noise[..., 1]) * np.sqrt(noise_power / 2)
    assert estimate_quadrf_inband_snr(noisy) == pytest.approx(-6, abs=0.7)
    rotated = noisy.copy()
    rotated[:, QUADRF_NSYM:2 * QUADRF_NSYM] *= -1
    assert estimate_quadrf_inband_snr(rotated) == pytest.approx(estimate_quadrf_inband_snr(noisy), abs=0.01)


def test_quadrf_diverse_beacon_recovers_when_dc_is_erased():
    generator = torch.Generator().manual_seed(19)
    gops = modulate_quadrf_gop(
        torch.randn((4, QUADRF_LATENTS_PER_GOP), generator=generator),
        waveform_mode="dfts_ofdm",
    ).numpy()
    beacon = add_quadrf_beacons(gops, diversity=True)
    waveform_len = QUADRF_TOTAL_SYMS * QUADRF_NSYM
    original = gops[:, :waveform_len].reshape(4, QUADRF_TOTAL_SYMS, QUADRF_NSYM)
    symbols = beacon[:, :waveform_len].reshape(original.shape)
    occupied = QUADRF_ACTIVE_BINS
    original_grid = np.fft.fft(original[:, :, QUADRF_NCP:], axis=-1)
    augmented_grid = np.fft.fft(symbols[:, :, QUADRF_NCP:], axis=-1)
    np.testing.assert_allclose(augmented_grid[..., occupied], original_grid[..., occupied], atol=5e-6)
    symbols -= symbols[:, :, QUADRF_NCP:].mean(axis=-1, keepdims=True)
    assert decode_quadrf_beacons(beacon) == []
    assert [b["counter"] for b in decode_quadrf_beacons(beacon, diversity=True)] == [0, 1, 2, 3]


def test_quadrf_coded_bookends_recover_timing_in_negative_snr():
    word = QUADRF_ACQUISITION_WORD
    gap = 3 * QUADRF_GOP_SAMPLES + len(word)
    first, last = 912, 912 + gap - 9
    signal = np.zeros(last + len(word) + 927, dtype=np.complex64)
    signal[first:first + len(word)] = word
    signal[last:last + len(word)] = word
    rng = np.random.default_rng(42)
    noise = (rng.normal(size=signal.size) + 1j * rng.normal(size=signal.size)).astype(np.complex64)
    start, fs, _, _ = acquire_quadrf_bookends((signal + 2.8 * noise)[None, :], 3)
    assert start == pytest.approx(first + len(word), abs=1)
    assert fs == pytest.approx(QUADRF_FS * (last - first) / gap, abs=1)
    with pytest.raises(QuadRFLockError):
        acquire_quadrf_bookends(noise[None, :], 3)


def test_quadrf_codebook_checks_independent_counter_positions():
    frames = np.stack([encode_superframe(i, "QRF", 15) for i in range(4)])
    rng = np.random.default_rng(29)
    soft = frames + rng.normal(size=frames.shape)
    found = _match_quadrf_beacon_codebook(soft, [])
    assert [r["counter"] for r in found] == [0, 1, 2, 3]
    assert _match_quadrf_beacon_codebook(soft[::-1], []) == []
    assert _match_quadrf_beacon_codebook(rng.normal(size=frames.shape), []) == []


def test_quadrf_balanced_bookends_reject_an_unpaired_strong_word():
    word = QUADRF_ACQUISITION_WORD
    n_gops = 3
    gap = n_gops * QUADRF_GOP_SAMPLES + len(word)
    start = 21_000
    iq = np.zeros((4, start + gap + len(word) + 10_000), dtype=np.complex64)
    iq[:, start:start + len(word)] = word
    iq[:, start + gap:start + gap + len(word)] = word
    iq[:, 1350:1350 + len(word)] = 8 * word
    rng = np.random.default_rng(611)
    iq += 1.2 * (rng.standard_normal(iq.shape) + 1j * rng.standard_normal(iq.shape))
    found, rate, scores, _ = acquire_quadrf_bookends(iq, n_gops, balanced=True)
    assert found == pytest.approx(start + len(word), abs=1)
    assert rate == pytest.approx(QUADRF_FS, abs=1)
    assert min(scores) >= 2


def test_quadrf_fine_carrier_uses_guard_without_reestimating_gop_cfo():
    from scripts.ota_pluto_to_quadrf import TRACKING_PILOT_HZ, refine_quadrf_carrier

    generator = torch.Generator().manual_seed(37)
    ref = modulate_quadrf_gop(
        torch.randn((2, QUADRF_LATENTS_PER_GOP), generator=generator),
        waveform_mode="dfts_ofdm",
    ).numpy()
    start = QUADRF_FS // 8
    tx = np.pad(add_quadrf_beacons(ref, diversity=True).ravel(), (start, start))
    t = np.arange(tx.size) / QUADRF_FS
    pilot_end = start + ref.size + QUADRF_FS // 16
    pilot_start = start - QUADRF_FS // 16
    tx[pilot_start:pilot_end] += .5 * np.exp(2j * np.pi * TRACKING_PILOT_HZ * t[pilot_start:pilot_end])
    cfo = -2381.0
    phase = 2 * np.pi * cfo * t + .62 * np.sin(2 * np.pi * 521 * t) + .34 * np.sin(2 * np.pi * 1173 * t)
    spatial = np.exp(1j * np.array([0., .71, 1.89, -2.3])).astype(np.complex64) / 2
    received = spatial[:, None] * (tx * np.exp(1j * phase)).astype(np.complex64)
    rng = np.random.default_rng(25)
    received += .35 * (rng.standard_normal(received.shape) + 1j * rng.standard_normal(received.shape))

    info = {
        "fs_in_nom": QUADRF_FS, "fs_in_emp": QUADRF_FS, "t_gop0_in": start,
        "f_cfo_init_hz": cfo + 43.0,
    }
    meta, combined = refine_quadrf_carrier(received, info, len(ref), torch.device("cpu"))
    assert meta["guard_peak_hz"] == pytest.approx(TRACKING_PILOT_HZ + cfo, abs=12)
    assert meta["mean_cfo_hz"] == pytest.approx(cfo, abs=2)
    assert all(row["cfo_hz"] == 0 for row in combined["per_gop"])
    assert [b["counter"] for b in decode_quadrf_beacons(combined["iq_4ch_comb"], diversity=True)] == [0, 1]


def test_quadrf_clock_bounded_chirps_need_both_markers():
    from scripts.ota_pluto_to_quadrf import _detect_sync_once, build_sync_marker

    marker = build_sync_marker()
    gap = round(1.5 * QUADRF_FS)
    start = 86_400
    end = start + gap - 19
    decoy = 2300
    capture = np.zeros((4, end + len(marker) + 8000), dtype=np.complex64)
    capture[:, start:start + len(marker)] = marker
    capture[:, end:end + len(marker)] = marker
    capture[:, decoy:decoy + len(marker)] = 6 * marker
    rng = np.random.default_rng(711)
    capture += 1.1 * (rng.standard_normal(capture.shape) + 1j * rng.standard_normal(capture.shape))

    sync = _detect_sync_once(capture, QUADRF_FS, 1.5, torch.device("cpu"), 0., clock_limit_ppm=250.)
    assert sync["t_start_nom"] == pytest.approx(start, abs=2)
    assert sync["t_end_nom"] == pytest.approx(end, abs=2)
    assert sync["clock_ppm"] == pytest.approx(-19 / gap * 1e6, abs=7)
