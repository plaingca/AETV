import numpy as np
import pytest
from scipy import signal

from aetv import bbfm


@pytest.mark.parametrize("erased", range(bbfm.FRAMES))
def test_every_wire_frame_is_recoverable_as_a_known_erasure(erased):
    coords = np.random.default_rng(25).normal(0, .5, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    wire = bbfm.pack_block(coords)[:, bbfm.DATA_INDEX]
    weights = np.ones_like(wire)
    wire[erased] = 0
    weights[erased] = 0
    recovered = bbfm.recover_block(wire, weights, ridge=0)
    without_parity = bbfm.recover_block(wire, weights, ridge=0, parity=False)
    np.testing.assert_allclose(recovered, coords, atol=1e-6)
    assert np.mean((coords - without_parity) ** 2) > .03


@pytest.mark.parametrize("erased", range(bbfm.FRAMES))
@pytest.mark.parametrize("pairs", [(), (0, 2)])
def test_unequal_gain_and_parity_still_recover_each_erased_frame(erased, pairs):
    coords = np.random.default_rng(91).normal(0, .52, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    gain = np.r_[np.tile(np.r_[np.full(16, 1.34), np.full(48, .86)], 2), np.ones(32)]
    checks = np.broadcast_to(np.array([.65, .28, -.65, -.28])[:, None], (4, 32))
    reordering = np.r_[np.arange(64), 64 + np.roll(np.arange(32), 16), np.arange(96, 128)]
    basis = np.array([[1, 1], [1, -1]]) / np.sqrt(2) if pairs else None
    profile = bbfm.Protection(gain, checks, order=reordering, mixed_lanes=pairs, basis=basis)
    wire = bbfm.pack_block(coords, profile)[:, bbfm.DATA_INDEX]
    weights = np.ones_like(wire)
    wire[erased] = 0
    weights[erased] = 0
    decoded = bbfm.recover_block(wire, weights, ridge=0, protection=profile)
    np.testing.assert_allclose(decoded, coords, atol=1e-6)


def test_spectral_transform_preserves_energy_and_reduces_low_band_noise():
    raw = np.random.default_rng(85).normal(size=(bbfm.FRAMES, 160))
    profile = bbfm.SPECTRAL_PROTECTION
    mixed = profile.transform_wire(raw)
    np.testing.assert_allclose(np.sum(mixed**2, axis=-1), np.sum(raw**2, axis=-1), atol=1e-12)
    np.testing.assert_allclose(profile.transform_wire(mixed, inverse=True), raw, atol=1e-12)
    factors = profile.noise_factors()
    assert factors[:8].max() < factors[24:32].min()
    np.testing.assert_allclose(factors[128:], 1.)


@pytest.mark.parametrize("preset, drive", [("equal", .62), ("spectral", .62), ("spectral-tight", .90)])
def test_wire_formats_only_acquire_with_the_matching_preset(preset, drive):
    from aetv.bbfm_cli import PROTECTION_PRESETS

    coords = np.random.default_rng(51).normal(0, .58, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter(drive, protection=PROTECTION_PRESETS[preset])
    wire = bytes(800) + b"".join(tx.block(coords) for _ in range(4)) + tx.finish() + bytes(800)
    for name, protection in PROTECTION_PRESETS.items():
        receiver = bbfm.AdaptiveReceiver(protection=protection)
        received = [group for i in range(0, len(wire), 800) for group in receiver.push(wire[i:i + 800])]
        if name == preset:
            assert receiver.stats.ends == 1
            assert len(received) == 4
            assert np.mean((received - coords) ** 2) < .004
        else:
            assert not received


def test_voice_shelf_preserves_burst_lengths_and_resets_at_a_gap():
    from aetv.bbfm_cli import VOICE_RATE, _voice_shelf

    rng = np.random.default_rng(419)
    first = rng.normal(0, .2, 2634).astype(np.float32)
    second = rng.normal(0, .2, 91).astype(np.float32)
    delayed = VOICE_RATE // 100
    taps = signal.firwin2(2 * delayed + 1, [0, 165, 450, VOICE_RATE / 2], [.25, .25, 1, 1], fs=VOICE_RATE)
    output = np.concatenate(list(_voice_shelf([first[:100], first[100:], None, second])))
    expected = np.concatenate([signal.convolve(part, taps, mode="same") for part in (first, second)])
    np.testing.assert_allclose(output, expected, atol=1e-6)


def test_passband_receiver_reselects_after_gap_without_losing_stats():
    profile = bbfm.SPECTRAL_TIGHT_PROTECTION
    coords = np.random.default_rng(217).normal(0, .66, (4, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter(.90, protection=profile)
    burst = bytes(800) + b"".join(tx.block(group) for group in coords) + tx.finish() + bytes(800)
    flat = np.frombuffer(burst, dtype=np.int8).astype(float) * .75
    sos = np.concatenate([signal.butter(1, hz, kind, fs=bbfm.RATE, output="sos")
                          for hz, kind in ((300, "highpass"), (2200, "lowpass"))])
    limited = signal.sosfilt(sos, flat)
    receiver = bbfm.PassbandReceiver(protection=profile)

    def decode(samples):
        raw = np.rint(samples).astype(np.int8).tobytes()
        return [group for i in range(0, len(raw), 800) for group in receiver.push(raw[i:i + 800])]

    assert np.mean((decode(limited) - coords)**2) < .02
    assert receiver.passband_corner_hz == 2200
    receiver.gap()
    assert np.mean((decode(flat) - coords)**2) < .004
    assert receiver.passband_corner_hz == 0
    assert receiver.stats == bbfm.BBFMStats(locks=2, frames=40, blocks=8, cable_gaps=1, ends=2)


def test_pilot_detector_bypasses_clean_audio_and_corrects_a_bad_passband():
    from aetv.bbfm_pilot_eq import PilotEqualizer

    profile = bbfm.SPECTRAL_TIGHT_PROTECTION
    coords = np.random.default_rng(39469).normal(0, .72, (6, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter(.90, protection=profile)
    burst = bytes(800) + b"".join(tx.block(group) for group in coords) + tx.finish() + bytes(800)
    flat = np.frombuffer(burst, dtype=np.int8).astype(float)
    lowpass = signal.butter(2, 1700, fs=bbfm.RATE, output="sos")

    def decode(samples, equalizer):
        raw = np.rint(samples * .79).astype(np.int8).tobytes()
        rx = bbfm.PassbandReceiver(protection=profile, pilot_equalizer=equalizer)
        groups = [group for i in range(0, len(raw), 800) for group in rx.push(raw[i:i + 800])]
        assert rx.stats == bbfm.BBFMStats(locks=1, frames=30, blocks=6, ends=1)
        return np.stack(groups)

    equalizer = PilotEqualizer()
    np.testing.assert_array_equal(decode(flat, None), decode(flat, equalizer))
    limited = signal.sosfilt(lowpass, flat)
    assert np.mean((decode(limited, equalizer)-coords)**2) < np.mean((decode(limited, None)-coords)**2)


@pytest.mark.parametrize("ppm", [0, -200, 200])
def test_stream_acquisition_drift_erasure_and_end_marker(ppm):
    rng = np.random.default_rng(41)
    coords = rng.normal(0, .62, (22, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter()
    lead = rng.integers(-7, 7, 919, dtype=np.int8).tobytes()
    burst = lead + b"".join(tx.block(group) for group in coords) + tx.finish() + bytes(691)
    samples = np.frombuffer(burst, np.int8).astype(float)
    frame = len(lead) + 11 * bbfm.BLOCK_SAMPLES + 2 * bbfm.FRAME_SAMPLES
    samples[frame:frame + bbfm.FRAME_SAMPLES] = 0
    t = np.arange(len(samples)) * (1 + ppm / 1e6)
    stream = np.rint(np.interp(t, np.arange(len(samples)), samples)).astype(np.int8).tobytes()
    rx = bbfm.Receiver()
    groups = [group for i in range(0, len(stream), 731) for group in rx.push(stream[i:i + 731])]
    assert rx.stats == bbfm.BBFMStats(locks=1, frames=109, erased=1, blocks=22, ends=1)
    assert np.mean((np.array(groups) - coords) ** 2) < .011
    assert np.mean((groups[11] - coords[11]) ** 2) < .05


def test_stream_reacquires_after_cable_gap():
    coords = np.random.default_rng(9).normal(0, .5, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter()
    burst = tx.block(coords) + tx.finish() + bytes(500)
    rx = bbfm.Receiver()
    assert not list(rx.push(burst[:500]))
    rx.gap()
    recovered, = rx.push(burst)
    assert rx.stats == bbfm.BBFMStats(locks=1, frames=5, blocks=1, cable_gaps=1, ends=1)
    assert np.mean((recovered - coords) ** 2) < .004


@pytest.mark.parametrize("corner", [0, 100, 300])
def test_audio_path_correction_is_selected_from_pilots(corner):
    rng = np.random.default_rng(51)
    coordinates = rng.normal(0, .7, (6, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter()
    wire = bytes(800) + b"".join(tx.block(group) for group in coordinates) + tx.finish() + bytes(800)
    pcm = np.frombuffer(wire, np.int8)
    if corner:
        highpass = signal.butter(1, corner, "highpass", fs=bbfm.RATE, output="sos")
        pcm = np.rint(signal.sosfilt(highpass, pcm)).clip(-128, 127).astype(np.int8)
    wire = pcm.tobytes()

    flat, corrected = bbfm.Receiver(), bbfm.AdaptiveReceiver()
    original, adaptive = (
        np.array([group for i in range(0, len(wire), 800) for group in rx.push(wire[i:i + 800])])
        for rx in (flat, corrected)
    )
    assert corrected.stats == bbfm.BBFMStats(locks=1, frames=30, blocks=6, ends=1)
    assert adaptive.dtype == np.float32
    if corner:
        assert abs(corrected.audio_corner_hz - corner) <= 30
        assert np.mean((adaptive - coordinates) ** 2) < .45 * np.mean((original - coordinates) ** 2)
    else:
        assert corrected.audio_corner_hz == 0
        np.testing.assert_array_equal(adaptive, original)


def test_soft_latent_estimate_uses_redundancy_with_noisy_and_erased_amplitudes():
    rng = np.random.default_rng(21)
    original, soft = [], []
    variance = .03
    for _ in range(12):
        coords = rng.normal(0, 1, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
        wire = bbfm.pack_block(coords)[:, bbfm.DATA_INDEX]
        wire += rng.normal(0, variance**.5, wire.shape)
        wire[1] = 0
        weights = np.ones_like(wire)
        weights[1] = 0
        noise = np.full_like(wire, variance)
        noise[1] = np.inf
        original.append(np.mean((bbfm.recover_block(wire, weights) - coords)**2))
        soft.append(np.mean((bbfm._recover_noisy_block(wire, noise) - coords)**2))
    assert np.mean(soft) < .8 * np.mean(original)


def test_audio_path_is_estimated_again_on_the_next_over():
    source = np.random.default_rng(62).normal(0, .7, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    rx = bbfm.AdaptiveReceiver()
    for corner in (100, 0):
        tx = bbfm.Transmitter()
        wire = bytes(800) + tx.block(source) + tx.finish() + bytes(800)
        if corner:
            highpass = signal.butter(1, corner, "highpass", fs=bbfm.RATE, output="sos")
            wire = np.rint(signal.sosfilt(highpass, np.frombuffer(wire, np.int8))).astype(np.int8).tobytes()
        recovered, = [group for i in range(0, len(wire), 800) for group in rx.push(wire[i:i + 800])]
        assert np.mean((recovered - source) ** 2) < .01
        assert abs(rx.audio_corner_hz - corner) <= 20
    assert rx.stats == bbfm.BBFMStats(locks=2, frames=10, blocks=2, ends=2)


@pytest.mark.parametrize("phase", [0, 2])
def test_end_pilot_in_a_payload_frame_does_not_end_the_burst(phase):
    coords = np.random.default_rng(33).normal(0, 1, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    frames = bbfm.pack_block(coords)
    frames[phase, bbfm.PILOT_INDEX] = bbfm.PILOTS[bbfm.FRAMES]
    tx = bbfm.Transmitter()
    data = bytes(800) + tx.block(coords) + tx._shape(frames) + tx.block(coords) + tx.finish() + bytes(800)
    rx = bbfm.AdaptiveReceiver()
    decoded = [group for offset in range(0, len(data), 800) for group in rx.push(data[offset:offset + 800])]
    assert len(decoded) == 3
    assert rx.stats == bbfm.BBFMStats(locks=1, frames=14, erased=1, blocks=3, ends=1)


def test_noise_marks_coordinates_in_the_erased_wire_frame():
    coords = np.random.default_rng(18).normal(0, .7, (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter()
    data = bytearray(bytes(800) + tx.block(coords) + tx.block(coords) + tx.finish() + bytes(800))
    erased = 800 + bbfm.BLOCK_SAMPLES + 2 * bbfm.FRAME_SAMPLES
    data[erased:erased + bbfm.FRAME_SAMPLES] = bytes(bbfm.FRAME_SAMPLES)
    rx = bbfm.AdaptiveReceiver()
    clean, damaged = [block for i in range(0, len(data), 800) for block in rx.push_blocks(data[i:i + 800])]
    assert clean.noise.max() < .01
    erasures = damaged.noise == .5
    expected = np.zeros((5, 160))
    expected[2] = 1
    expected = bbfm._interleave(expected, inverse=True)[:, :128].reshape(bbfm.LATENT_FRAMES, bbfm.LATENT_DIM)
    np.testing.assert_array_equal(erasures, expected.astype(bool))


def test_bundled_refiner_preserves_clean_coordinates():
    torch = pytest.importorskip("torch")
    from aetv.bbfm_refine import DEFAULT_CHECKPOINT, WINDOW, load_refiner

    refiner = load_refiner(DEFAULT_CHECKPOINT, "cpu", transform=DEFAULT_CHECKPOINT.with_name("bbfm_latents.npz"))
    coords = torch.linspace(-2, 2, WINDOW * bbfm.LATENT_DIM).reshape(1, WINDOW, bbfm.LATENT_DIM)
    noise = torch.zeros_like(coords)
    noise[:, 10:20] = .03
    with torch.inference_mode():
        refined = refiner(coords, noise)
    assert torch.equal(refined[noise == 0], coords[noise == 0])
    assert not torch.equal(refined[noise > 0], coords[noise > 0])


def test_longer_refiner_history_waits_for_only_one_future_group(monkeypatch):
    torch = pytest.importorskip("torch")
    from aetv import bbfm_audio, bbfm_refine

    class Decoder:
        def __init__(self, *_):
            pass

        def decode(self, latent):
            return latent.new_zeros((1, 3 * bbfm_audio.GROUP))

    class Refiner:
        history_groups = 3
        center = slice(30, 40)

        def __init__(self):
            self.windows = []

        def __call__(self, received, reliability):
            self.windows.append(received[0, ::bbfm.LATENT_FRAMES, 0].tolist())
            return received

    refiner = Refiner()
    monkeypatch.setattr(bbfm_audio, "MonoKVAE", Decoder)
    monkeypatch.setattr(bbfm_refine, "load_refiner", lambda *a, **kw: refiner)
    codec = bbfm_audio.KVAEStream("cpu", refiner="stub.pt")
    shape = (bbfm.LATENT_FRAMES, bbfm.LATENT_DIM)
    noisy = np.full(shape, .03, np.float32)

    def push(value):
        return codec.push(np.full(shape, value, np.float32), noisy)

    assert push(1) is None
    assert len(push(2)) == bbfm_audio.GROUP
    assert len(push(3)) == bbfm_audio.GROUP
    assert len(codec.finish()) == bbfm_audio.GROUP
    assert push(4) is None
    assert len(push(5)) == bbfm_audio.GROUP
    assert refiner.windows == [
        [0, 0, 0, 1, 2],
        [0, 0, 1, 2, 3],
        [0, 1, 2, 3, 0],
        [0, 0, 0, 4, 5],
    ]
