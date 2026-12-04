from types import SimpleNamespace

import numpy as np
from scipy import signal

from aetv.q250_audio import AUDIO_RATE, Q250AudioReceiver, pair_q250_gops
from aetv.q250_live import BASE_RATE, LiveQ250, make_burst
from aetv.quadrf_receive import demodulate_q250_av
from aetv.quadrf_sync import decode_quadrf_beacons
from aetv.quadrf_waveform import Q250_AUDIO_VALUES, QUADRF_GOP_SAMPLES, QUADRF_LATENTS_PER_GOP


def test_split_audio_recovers_both_payloads_after_blind_acquisition():
    rng = np.random.default_rng(333)
    video = rng.standard_normal((8, QUADRF_LATENTS_PER_GOP), dtype=np.float32)
    audio = rng.standard_normal((8, Q250_AUDIO_VALUES), dtype=np.float32)
    burst = make_burst(zip(video, audio), "VA7EET", .66, audio=True, preroll=True)
    first_program = 16_000 + 4 * QUADRF_GOP_SAMPLES
    gop = burst[first_program:first_program + QUADRF_GOP_SAMPLES]
    assert not decode_quadrf_beacons(gop[None], diversity=True)
    iq = signal.resample_poly(burst, 2, 1)
    iq *= np.exp(2j * np.pi * 5320 * np.arange(len(iq)) / BASE_RATE).astype(np.complex64)
    receiver = LiveQ250(1, audio=True)
    recovered = [gop for block in np.array_split(iq, 80) for gop in receiver.feed(block[None])]
    program = [gop for gop in recovered if gop.counter < len(video)]
    assert [gop.counter for gop in program] == list(range(len(video)))
    assert {gop.callsign for gop in program} == {"VA7EET"}
    for gop in program:
        picture, _, pcm, weights = demodulate_q250_av(gop.iq)
        assert np.corrcoef(picture, video[gop.counter])[0, 1] > .95
        assert np.corrcoef(pcm, audio[gop.counter])[0, 1] > .95
        assert np.median(weights) > .8


class _WordCodec:
    def encode(self, samples):
        self.window = samples.copy()
        return np.arange(4 * Q250_AUDIO_VALUES, dtype=np.float32)

    def decode_symbols(self, symbols, weights):
        return np.full((128, 50), symbols[0], np.float32)

    def synthesize(self, window):
        return np.full((AUDIO_RATE, 2), window[0, 10], np.float32)


def test_words_pad_the_final_picture_quarter_and_keep_stereo():
    codec = _WordCodec()
    paired = list(pair_q250_gops(range(5), lambda n: np.ones((n, 2)), codec, lambda: False))
    assert [picture for picture, _ in paired] == [0, 1, 2, 3, 4, 4, 4, 4]
    assert paired[3][1][0] == 3 * Q250_AUDIO_VALUES
    assert codec.window.shape == (67_200, 2)
    assert not np.any(codec.window[-9600:])


def test_word_assembly_masks_missing_quarters_and_still_flushes():
    rx = Q250AudioReceiver(_WordCodec())
    pictures = np.zeros((4, 2, 2, 3), np.uint8)
    out = []
    for index in [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]:
        gop = SimpleNamespace(counter=index, callsign="VA7EET")
        values = np.full(Q250_AUDIO_VALUES, index, np.float32)
        out.extend(rx.push(gop, pictures, values, np.ones_like(values)))
    out.extend(rx.flush())
    assert [result.counter for result, _, _ in out] == [3, 7, 11]
    assert [int(pcm[0, 0]) for _, _, pcm in out] == [0, 4, 8]
    assert rx.missing == 1
    assert rx.dropped == 0
    assert all(len(pictures) == 16 and pcm.shape == (48_000, 2) for _, pictures, pcm in out)
