from collections import deque
from itertools import chain

import numpy as np
import pytest

from aetv import bbfm
from aetv.bbfm_inference import select_provider
from aetv.bbfm_station import FMDiscriminator, IQ_RATE, TUNE_OFFSET


def test_discriminator_recovers_modem_across_unaligned_usb_reads():
    rng = np.random.default_rng(14)
    latents = rng.normal(0, .32, size=(6, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    profile = bbfm.SPECTRAL_TIGHT_PROTECTION
    transmitter = bbfm.Transmitter(drive=.82, protection=profile)
    source = b"".join(chain((bytes(800),), map(transmitter.block, latents),
                            (transmitter.finish(), bytes(800))))
    # The test waveform uses the frequency deviation represented by a
    # typical pulse train received through the DM32 TX RAM path.
    audio = np.frombuffer(source, np.int8).astype(np.float64) / 127
    time = np.arange(audio.size * 128)
    deviation = 3500 * np.interp(time / 128, np.arange(audio.size), audio)
    angle = 2 * np.pi / IQ_RATE * np.cumsum(deviation + TUNE_OFFSET)
    iq = np.empty(2 * len(time), np.uint8)
    iq[0::2] = np.rint(127.5 + 95 * np.cos(angle)).astype(np.uint8)
    iq[1::2] = np.rint(127.5 + 95 * np.sin(angle)).astype(np.uint8)

    detector = FMDiscriminator()
    receiver = bbfm.PassbandReceiver(protection=profile)
    decoded = deque(maxlen=len(latents))
    for start in range(0, len(iq), 31_306):
        pcm = detector.feed(iq[start:start + 31_306].tobytes())
        decoded.extend(block.coordinates for block in receiver.push_blocks(pcm))
    assert receiver.stats.frames == len(latents) * bbfm.FRAMES
    assert receiver.stats.erased == 0
    assert len(decoded) == len(latents)
    assert np.mean((np.asarray(decoded) - latents) ** 2) < .02


def test_provider_preference_and_explicit_failure():
    providers = ["CPUExecutionProvider", "DmlExecutionProvider"]
    ort = type("ORT", (), {"get_available_providers": staticmethod(lambda: providers)})
    assert select_provider(ort, "auto") == "DmlExecutionProvider"
    assert select_provider(ort, "cpu") == "CPUExecutionProvider"
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider is unavailable"):
        select_provider(ort, "cuda")


def test_rtl_transfer_stall_retries_in_sync_and_marks_discontinuity(monkeypatch):
    from aetv import bbfm_station as station

    routes = []

    def stream(settings, stopped, notify, *, synchronous):
        routes.append(synchronous)
        if not synchronous:
            yield b"earlier samples"
            raise station._RTLStall()
        yield b"samples after retry"

    monkeypatch.setattr(station, "_rtl_stream", stream)
    messages = []
    assert list(station._rtl_pcm(None, lambda: False, messages.append)) == [
        b"earlier samples", None, b"samples after retry",
    ]
    assert routes == [False, True]
    assert "synchronous" in messages[0]


def test_tx_refusal_explains_matching_channel_and_low_power(monkeypatch):
    from contextlib import nullcontext

    import serial

    from aetv import bbfm_station as station
    from aetv.bbfm_serial import OPEN_TIMED, StatusError

    monkeypatch.setattr(serial, "Serial", lambda *_args, **_kw: nullcontext(object()))
    monkeypatch.setattr(station, "Cable", lambda _port: object())
    with pytest.raises(OSError, match="wide FM simplex, the exact frequency, and lowest power"):
        with station.open_cable("test"):
            raise StatusError(OPEN_TIMED, 7)
