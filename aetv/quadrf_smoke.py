"""Hardware-free Q250 test for the packaged receive runtime."""

from pathlib import Path
import tempfile

import numpy as np
from scipy import fft, signal

from .quadrf_receive import acquire_capture, demodulate_quadrf_rx
from .quadrf_sync import add_quadrf_beacons
from .quadrf_waveform import (
    QUADRF_ACTIVE_BINS,
    QUADRF_FS,
    QUADRF_GOP_SAMPLES,
    QUADRF_LATENTS_PER_GOP,
    QUADRF_NACTIVE,
    QUADRF_NCP,
    QUADRF_NFFT,
    QUADRF_TOTAL_SYMS,
    _LAYOUT,
)


def quadrf_receive_smoke() -> dict:
    """Acquire signed four-antenna IQ and compare recovered latents to the source."""
    n_gops = 3
    rng = np.random.default_rng(43)
    latents = rng.standard_normal((n_gops, QUADRF_LATENTS_PER_GOP), dtype=np.float32)
    latents /= np.sqrt(np.mean(latents**2, axis=-1, keepdims=True))
    pairs = (latents[:, ::2] + 1j * latents[:, 1::2]) / np.sqrt(2)
    spread = np.empty((n_gops, _LAYOUT["re_map"].size), dtype=np.complex64)
    spread[:, _LAYOUT["re_map"]] = pairs[:, None, :] * _LAYOUT["re_sign"]

    grid = np.zeros((n_gops, QUADRF_TOTAL_SYMS, QUADRF_NFFT), dtype=np.complex64)
    grid[:, :2, QUADRF_ACTIVE_BINS] = _LAYOUT["zc"]
    grid[:, _LAYOUT["pilot_pos"][:, None], QUADRF_ACTIVE_BINS] = _LAYOUT["zc"]
    data = spread.reshape(n_gops, -1, QUADRF_NACTIVE)
    grid[:, _LAYOUT["data_pos"][:, None], QUADRF_ACTIVE_BINS] = fft.fftshift(
        fft.fft(data, axis=-1, norm="ortho"), axes=-1,
    )
    body = fft.ifft(grid, axis=-1, norm="ortho")
    framed = np.concatenate([body[..., -QUADRF_NCP:], body], axis=-1).reshape(n_gops, -1)
    framed = np.pad(framed, ((0, 0), (0, QUADRF_GOP_SAMPLES - framed.shape[1])))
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
    return {"verified_gops": len(verified), "latent_correlation": correlation, "mean_reliability": float(np.mean(reliability))}
