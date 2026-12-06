import numpy as np
from scipy import signal

from aetv import bbfm
from aetv.bbfm_pilot_mmse import PilotMMSE, compensate_dm32_deemphasis


def test_dm32_acquisition_filter_is_chunk_invariant_and_resets_on_gap():
    samples = np.arange(61, dtype=np.int8).tobytes()
    whole, = compensate_dm32_deemphasis([samples])
    splits = [samples[:7], b"", samples[7:31], samples[31:]]
    assert b"".join(compensate_dm32_deemphasis(splits)) == whole
    assert list(compensate_dm32_deemphasis([samples, None, samples])) == [whole, None, whole]


def test_pilot_mmse_recovers_distinct_payload_and_bypasses_flat_path():
    profile = bbfm.SPECTRAL_TIGHT_PROTECTION
    sync = profile.sync
    pilots = profile.pilot_sign * bbfm.PILOTS[2]
    wire = np.random.default_rng(167).uniform(-.8, .8, bbfm.FRAME_SYMBOLS)
    wire[:len(sync)] = sync
    wire[bbfm.PILOT_INDEX] = pilots

    def equalize(symbols):
        position = 40
        ticks = position + bbfm.TICKS
        waveform = np.interp(np.arange(ticks[-1] + 40), ticks, symbols, left=0, right=0)
        offset = symbols[bbfm.KNOWN].mean()
        known = np.r_[sync, pilots]
        gain = (symbols[bbfm.KNOWN] - offset) @ known / (known @ known)
        bypass = (symbols[bbfm.DATA_INDEX] - offset) / gain
        result, ratio = PilotMMSE().correct(waveform, position, sync, pilots, 0, bypass, .1)
        return bypass, result, ratio

    observed = np.convolve(wire, [-.27, 1., .58], mode="same")
    bypass, result, ratio = equalize(observed)
    wanted = wire[bbfm.DATA_INDEX]
    assert np.mean((result - wanted)**2) < .4 * np.mean((bypass - wanted)**2)
    assert .4 <= ratio < 1.
    bypass, result, ratio = equalize(wire)
    np.testing.assert_array_equal(result, bypass)
    assert ratio == 1.


def test_embedded_sync_and_pilots_equalize_an_unseen_burst():
    profile = bbfm.SPECTRAL_TIGHT_PROTECTION
    latents = np.random.default_rng(24090).normal(0., .45, (10, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    tx = bbfm.Transmitter(drive=.85, protection=profile)
    wire = b"".join([bytes(800), *(tx.block(block) for block in latents), tx.finish(), bytes(720)])
    pcm = np.frombuffer(wire, np.int8).astype(float)
    smeared = signal.lfilter([1., 0., 0., .42], [1.], pcm)
    pole = np.exp(-2 * np.pi * 180 / bbfm.RATE)
    received = signal.lfilter([1 - pole], [1., -pole], smeared)
    quantized = np.rint(np.clip(received, -128, 127)).astype(np.int8).tobytes()

    def decode(equalizer):
        rx = bbfm.PassbandReceiver(protection=profile, pilot_equalizer=equalizer)
        packets = (quantized[i:i + 313] for i in range(0, len(quantized), 313))
        decoded = [block for packet in compensate_dm32_deemphasis(packets) for block in rx.push(packet)]
        assert rx.stats.frames == len(latents) * bbfm.FRAMES
        assert rx.stats.erased == 0
        return np.mean((np.asarray(decoded) - latents)**2)

    assert decode(PilotMMSE()) < .5 * decode(None)
