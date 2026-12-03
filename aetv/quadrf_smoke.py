"""Hardware-free Q250 test for the packaged receive runtime."""

from pathlib import Path
import tempfile

import numpy as np
from scipy import signal

from .quadrf_receive import acquire_capture, demodulate_quadrf_rx, modulate_q250
from .quadrf_sync import add_quadrf_beacons
from .quadrf_waveform import (
    QUADRF_FS,
    QUADRF_LATENTS_PER_GOP,
)


def quadrf_receive_smoke() -> dict:
    """Acquire signed four-antenna IQ and compare recovered latents to the source."""
    n_gops = 3
    rng = np.random.default_rng(43)
    latents = rng.standard_normal((n_gops, QUADRF_LATENTS_PER_GOP), dtype=np.float32)
    latents /= np.sqrt(np.mean(latents**2, axis=-1, keepdims=True))
    framed = modulate_q250(latents)
    signal_iq = add_quadrf_beacons(framed, diversity=True, counter_offset=7).ravel()
    signal_iq = signal.resample_poly(np.pad(signal_iq, (6000, 4000)), 2, 1)
    rate = 2 * QUADRF_FS
    cfo_hz = -2100
    signal_iq *= np.exp(2j * np.pi * cfo_hz / rate * np.arange(signal_iq.size))
    gains = np.array([0.3, 0.9j, -0.5, 0.7 - 0.2j])
    noise = rng.standard_normal((signal_iq.size, 4, 2), dtype=np.float32) * 0.03
    capture = signal_iq[:, None] * gains + noise[..., 0] + 1j * noise[..., 1]
    cs16 = np.stack([capture.real, capture.imag], axis=-1) * (32000 / np.max(np.abs(capture)))

    with tempfile.TemporaryDirectory(prefix="aetv-quadrf-") as directory:
        path = Path(directory) / "rx.cs16"
        cs16.astype("<i2").tofile(path)
        aligned, verified = acquire_capture(
            path, n_gops=n_gops, start=0, seconds=1, sample_rate=rate, cfo_hz=cfo_hz,
        )
    recovered, reliability = zip(*(demodulate_quadrf_rx(iq) for iq in aligned), strict=True)
    correlation = min(float(np.corrcoef(expected, actual)[0, 1]) for expected, actual in zip(latents, recovered, strict=True))
    if verified != list(range(n_gops)) or not correlation > 0.97:
        raise RuntimeError(f"Q250 receive smoke failed: beacon GOPs {verified}, latent correlation {correlation:.4f}")
    from .q250_live import BASE_RATE, LiveQ250, make_burst

    live_latents = np.concatenate((latents, latents))
    baseband = signal.resample_poly(make_burst(live_latents, "N0CALL", 0.55), 2, 1)
    live_results = {}
    seconds = np.arange(baseband.size) / BASE_RATE
    for channels, carrier_offset in ((1, 105_000), (4, -105_000)):
        receiver = LiveQ250(channels)
        phase = 2 * np.pi * (carrier_offset * seconds + 175 * seconds**2)
        shifted = baseband * np.exp(1j * phase).astype(np.complex64)
        live_iq = shifted[None] * gains[:channels, None]
        decoded = []
        for start in range(0, live_iq.shape[-1], 8192):
            decoded.extend(receiver.feed(live_iq[:, start:start + 8192]))
        if [gop.counter for gop in decoded] != list(range(len(live_latents))) or any(
            gop.callsign != "N0CALL" for gop in decoded
        ):
            raise RuntimeError(
                f"Live Q250 synchronization failed with {channels} channels at {carrier_offset} Hz offset"
            )
        recovered = [demodulate_quadrf_rx(gop.iq)[0] for gop in decoded]
        accuracy = min(
            float(np.corrcoef(expected, actual)[0, 1])
            for expected, actual in zip(live_latents, recovered, strict=True)
        )
        if accuracy <= 0.97:
            raise RuntimeError(f"Live Q250 latent correlation at {carrier_offset} Hz offset was {accuracy:.4f}")
        live_results[str(channels)] = len(decoded)
    return {
        "verified_gops": len(verified), "latent_correlation": correlation,
        "mean_reliability": float(np.mean(reliability)), "live_verified_gops": live_results,
    }
