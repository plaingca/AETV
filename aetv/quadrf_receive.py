"""Receive Q250 video from four coherent QuadRF IQ channels without PyTorch."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, signal
from scipy.interpolate import CubicSpline

from .beacon import MAX_FRAME_COUNTER
from .codec import AETVCodec
from .quadrf_sync import BEACON_CALLSIGN, QuadRFLockError, acquire_quadrf_timing, decode_quadrf_beacons
from .quadrf_waveform import (
    QUADRF_ACTIVE_BINS,
    QUADRF_FS,
    QUADRF_GOP_SAMPLES,
    QUADRF_LATENTS_PER_GOP,
    QUADRF_NACTIVE,
    QUADRF_NCP,
    QUADRF_NFFT,
    QUADRF_NOISE_BINS,
    QUADRF_NSYM,
    QUADRF_TOTAL_SYMS,
    _LAYOUT,
)
from .source import write_mp4

_PILOTS = _LAYOUT["pilot_pos"]
_DATA = _LAYOUT["data_pos"]
_PILOT_PHASE = _LAYOUT["zc"].conj()
_GOP_BODY = QUADRF_TOTAL_SYMS * QUADRF_NSYM
_TRACKING_PILOT_HZ = 110_000
_IQ_BYTES_PER_SAMPLE = 4 * 2 * 2


def modulate_q250(latents: np.ndarray, *, audio: np.ndarray | None = None) -> np.ndarray:
    """Generate Q250 DFT-s-OFDM I/Q for the portable transmitter."""
    latents = np.asarray(latents, dtype=np.float32).reshape(-1, QUADRF_LATENTS_PER_GOP)
    latents = latents / np.sqrt(np.mean(latents**2, axis=-1, keepdims=True) + 1e-8)
    pairs = (latents[:, ::2] + 1j * latents[:, 1::2]) / np.sqrt(2)
    spread = np.empty((len(latents), _LAYOUT["re_map"].size), dtype=np.complex64)
    spread[:, _LAYOUT["re_map"]] = pairs[:, None, :] * _LAYOUT["re_sign"]

    grid = np.zeros((len(latents), QUADRF_TOTAL_SYMS, QUADRF_NFFT), dtype=np.complex64)
    grid[:, :2, QUADRF_ACTIVE_BINS] = _LAYOUT["zc"]
    grid[:, _LAYOUT["pilot_pos"][:, None], QUADRF_ACTIVE_BINS] = _LAYOUT["zc"]
    data = spread.reshape(len(latents), -1, QUADRF_NACTIVE)
    grid[:, _LAYOUT["data_pos"][:, None], QUADRF_ACTIVE_BINS] = fft.fftshift(
        fft.fft(data, axis=-1, norm="ortho"), axes=-1,
    )
    if audio is not None:
        from .q250_audio_phy import fill_audio_grid

        fill_audio_grid(grid, audio)
    body = fft.ifft(grid, axis=-1, norm="ortho")
    framed = np.concatenate([body[..., -QUADRF_NCP:], body], axis=-1).reshape(len(latents), -1)
    framed = np.pad(framed, ((0, 0), (0, QUADRF_GOP_SAMPLES - framed.shape[1])))
    return framed / np.sqrt(np.mean(np.abs(framed)**2, axis=-1, keepdims=True) + 1e-8)


def _capture_rate(path: Path, sample_rate: float | None) -> float:
    sidecar = path.with_name(path.name + ".json")
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        for key in ("read_errors", "overflows", "queue_drops"):
            if metadata.get(key, 0):
                raise ValueError(f"QuadRF reported {key}: {metadata[key]}")
        if "samples_out" in metadata and metadata["samples_out"] * _IQ_BYTES_PER_SAMPLE != path.stat().st_size:
            raise ValueError("QuadRF capture size differs from its metadata")
        if sample_rate is None:
            sample_rate = metadata.get("fs_out_nom")
    if sample_rate is None or not math.isfinite(sample_rate) or sample_rate < QUADRF_FS:
        raise ValueError("Provide a capture sample rate of at least 256000 Hz or a QuadRF capture sidecar")
    return sample_rate


def _mix(iq: np.ndarray, offset_hz: float, rate: float) -> np.ndarray:
    # A carrier's phase separates into the start of a block and the sample
    # within it. Long acquisition sweeps only need one exponential per block.
    size = iq.shape[-1]
    width = 256
    step = -2j * np.pi * offset_hz / rate
    within = np.exp(step * np.arange(min(width, size)))
    starts = np.exp(step * np.arange(0, size, width))
    carrier = (starts[:, None] * within).ravel()[:size].astype(np.complex64)
    return iq * carrier


def _pilot_correct(iq: np.ndarray, rate: float, pilot_hz: int = _TRACKING_PILOT_HZ) -> np.ndarray:
    """Remove common phase noise when a coherent upper-guard pilot is present."""
    reference = _mix(iq, pilot_hz, rate)
    taps = signal.firwin(2049, 900, fs=rate).astype(np.float32)
    tracked = signal.oaconvolve(reference, taps[None, :], mode="same", axes=-1)
    decimation = max(1, round(rate / 4000))
    short = tracked[:, ::decimation]
    eigenvalues, vectors = np.linalg.eigh(short @ short.conj().T)
    if len(eigenvalues) > 1 and eigenvalues[-1] <= 2 * eigenvalues[-2]:
        return iq
    pilot = vectors[:, -1].conj() @ tracked
    amplitude = np.abs(pilot)
    if np.median(amplitude) < 0.015 * np.sqrt(np.mean(np.abs(iq) ** 2)):
        return iq
    # Low-pilot intervals still have the DMRS phase reference below.
    normalized = np.full_like(pilot, 1)
    np.divide(pilot.conj(), amplitude, out=normalized, where=amplitude > 0.1 * np.median(amplitude))
    return iq * normalized


def _grid(iq: np.ndarray) -> np.ndarray:
    symbols = iq[..., :_GOP_BODY].reshape(*iq.shape[:-1], QUADRF_TOTAL_SYMS, QUADRF_NSYM)
    return fft.fft(symbols[..., QUADRF_NCP:], axis=-1, norm="ortho")


def combine_quadrf_channels(iq: np.ndarray, *, noise_bins=QUADRF_NOISE_BINS) -> np.ndarray:
    """Coherently sum four aligned antennas, with pilot phase and noise weights."""
    grid = _grid(iq)
    noise = np.median(np.mean(np.abs(grid[..., noise_bins]) ** 2, axis=-1), axis=-1).clip(1e-9)
    pilots = grid[:, _PILOTS][:, :, QUADRF_ACTIVE_BINS] * _PILOT_PHASE
    # The first lane is unnecessary as a phase reference. Use the aggregate
    # phase change between pilots so a fade on one antenna cannot break lock.
    cross = np.sum(pilots[:, :-1].conj() * pilots[:, 1:] / noise[:, None, None], axis=(0, 2))
    phase = np.r_[0, np.cumsum(np.angle(cross))]
    correction = np.exp(-1j * np.interp(np.arange(QUADRF_TOTAL_SYMS), _PILOTS, phase)).astype(np.complex64)
    channel = (pilots * correction[_PILOTS][None, :, None]).mean(axis=(1, 2))
    steering = channel / noise
    combined = np.sum(iq * steering.conj()[:, None], axis=0)
    combined[:_GOP_BODY] *= np.repeat(correction, QUADRF_NSYM)
    return combined / max(1e-9, np.sqrt(np.mean(np.abs(combined) ** 2)))


def demodulate_quadrf_rx(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover DFT-s-OFDM latents and reliability from a combined Q250 GOP."""
    return _recover_video(*_prepare_grid(iq, False))


def demodulate_q250_av(iq: np.ndarray):
    """Recover the unchanged picture payload and a quarter of a stereo word."""
    from .q250_audio_phy import recover_audio_grid

    grid, noise = _prepare_grid(iq, True)
    return (*_recover_video(grid, noise), *recover_audio_grid(grid, noise))


def _prepare_grid(iq, audio):
    from .quadrf_waveform import Q250_AUDIO_BINS, Q250_AUDIO_GAIN, Q250_AV_NOISE_BINS

    active_power = QUADRF_NACTIVE + (len(Q250_AUDIO_BINS) * Q250_AUDIO_GAIN**2 if audio else 0)
    scale = math.sqrt(active_power / QUADRF_NFFT * _GOP_BODY / QUADRF_GOP_SAMPLES)
    grid = _grid(iq) * scale
    bins = Q250_AV_NOISE_BINS if audio else QUADRF_NOISE_BINS
    noise = np.mean(np.abs(grid[:, bins]) ** 2, axis=-1)[2:].clip(1e-7)
    median = np.partition(noise, (len(noise) - 1) // 2)[(len(noise) - 1) // 2]
    return grid, .7 * median + .3 * noise[_DATA - 2, None]


def _recover_video(grid, noise):

    pilots = grid[_PILOTS][:, QUADRF_ACTIVE_BINS] * _PILOT_PHASE
    pilots = ndimage.convolve1d(pilots, [0.06, 0.12, 0.20, 0.24, 0.20, 0.12, 0.06], axis=1, mode="nearest")
    pilots = ndimage.convolve1d(pilots, [0.15, 0.70, 0.15], axis=0, mode="nearest")
    right = _LAYOUT["w_right"][:, None]
    channel = (1 - right) * pilots[_LAYOUT["p_left"]] + right * pilots[_LAYOUT["p_right"]]
    power = np.abs(channel) ** 2
    denominator = power + noise + 1e-6
    equalized = grid[_DATA][:, QUADRF_ACTIVE_BINS] * channel.conj() / denominator
    alpha = np.clip(power / denominator, 1e-4, 0.9999).mean(axis=-1, keepdims=True)
    despread = fft.ifft(fft.ifftshift(equalized, axes=-1), axis=-1, norm="ortho") / alpha.clip(0.05)
    precision = np.clip(alpha / (1 - alpha + 1e-5), 1e-4, 1e4)
    mapping = _LAYOUT["re_map"]
    branches = despread.ravel()[mapping] * _LAYOUT["re_sign"]
    observations = np.stack([branches.real, branches.imag], axis=-1) * math.sqrt(2)
    precision = precision[:, 0][mapping // QUADRF_NACTIVE, None]
    noisy = precision / (1 + precision) < 0.98
    precision = precision * np.where(noisy, np.minimum(20.25 / (observations**2 + 1e-6), 1), 1)
    observations = np.where(noisy, np.clip(observations, -4.5, 4.5), observations)
    total = precision.sum(axis=0)
    latents = (observations * precision).sum(axis=0) / (total + 1e-4)
    reliability = total / (1 + total)
    return latents.ravel().astype(np.float32), reliability.ravel().astype(np.float32)


def acquire_capture(
    path: Path, *, n_gops: int, start: float, seconds: float, sample_rate: float | None, cfo_hz: float,
) -> tuple[list[np.ndarray], list[int]]:
    """Align a bounded IQ capture and verify a sequence of independent Q250 beacons."""
    rate = _capture_rate(path, sample_rate)
    byte_count = path.stat().st_size
    if byte_count % _IQ_BYTES_PER_SAMPLE or byte_count == 0:
        raise ValueError("Expected interleaved four-channel little-endian CS16 IQ")
    if not math.isfinite(cfo_hz) or abs(cfo_hz) + 96_000 >= rate / 2:
        raise ValueError("The requested carrier offset puts Q250 outside the capture bandwidth")
    if not math.isfinite(start) or start < 0 or not math.isfinite(seconds) or not 0 < seconds <= 30 or n_gops < 3:
        raise ValueError("Choose a nonnegative start, a window up to 30 seconds and at least three GOPs")
    first = round(start * rate)
    samples = min(round(seconds * rate), byte_count // _IQ_BYTES_PER_SAMPLE - first)
    if samples < round(n_gops * rate / 4):
        raise ValueError("Capture window is too short for the requested number of GOPs")
    raw = np.memmap(path, mode="r", dtype="<i2", offset=first * _IQ_BYTES_PER_SAMPLE, shape=(samples, 4, 2))
    iq = (raw[:, :, 0].T.astype(np.float32) + 1j * raw[:, :, 1].T.astype(np.float32)) / 32768
    del raw
    iq = _mix(iq, cfo_hz, rate) if cfo_hz else iq
    # Use an oversampled buffer for fractional timing interpolation. The
    # nominal-rate view feeds the same acquisition code as the OTA receiver.
    ratio = Fraction(2 * QUADRF_FS / rate).limit_denominator(4096)
    corrected = _pilot_correct(iq, rate) if rate > 2 * (_TRACKING_PILOT_HZ + 900) else iq
    for candidate in (corrected, iq) if corrected is not iq else (iq,):
        base = signal.resample_poly(candidate, ratio.numerator, ratio.denominator, axis=-1)
        try:
            offset, estimated_rate, _, _ = acquire_quadrf_timing(base[:, ::2], n_gops)
        except QuadRFLockError:
            continue
        positions = 2 * (offset + np.arange(n_gops * QUADRF_GOP_SAMPLES) * estimated_rate / QUADRF_FS)
        if positions[0] < -0.5 or positions[-1] >= base.shape[-1]:
            continue
        combined = []
        for gop_positions in np.split(positions, n_gops):
            lo = max(0, int(gop_positions[0]) - 2)
            hi = min(base.shape[-1], math.ceil(gop_positions[-1]) + 3)
            interpolator = CubicSpline(np.arange(lo, hi), base[:, lo:hi], axis=-1)
            combined.append(combine_quadrf_channels(interpolator(gop_positions).astype(np.complex64)))
        aligned = np.stack(combined)
        beacons = decode_quadrf_beacons(aligned, diversity=True)
        offsets = Counter(
            (int(b["counter"]) - int(b["gop"])) & MAX_FRAME_COUNTER
            for b in beacons if b["callsign"] == BEACON_CALLSIGN
        )
        if offsets:
            offset, _ = offsets.most_common(1)[0]
            if offset:
                beacons = decode_quadrf_beacons(aligned, diversity=True, counter_offset=offset)
        else:
            offset = 0
        verified = {
            int(b["gop"]) for b in beacons
            if b["callsign"] == BEACON_CALLSIGN and int(b["counter"]) == ((offset + int(b["gop"])) & MAX_FRAME_COUNTER)
        }
        if len(verified) >= 2:
            return combined, sorted(verified)
    raise QuadRFLockError("Could not verify two Q250 beacon counters. Check the capture window and carrier offset.")


def add_receive_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("capture", type=Path, help="four-channel QuadRF CS16 capture")
    parser.add_argument("--sample-rate", type=float, help="IQ rate in Hz, defaults to the capture sidecar")
    parser.add_argument("--start", type=float, default=0, help="seconds to skip in the capture")
    parser.add_argument("--seconds", type=float, default=5, help="capture window in seconds, up to 30")
    parser.add_argument("--gops", type=int, default=3, help="consecutive video GOPs to decode, at least 3")
    parser.add_argument("--cfo-hz", type=float, default=0, help="approximate Q250 carrier offset in the capture")
    parser.add_argument("--checkpoint", type=Path, help="use a local Q250 runtime manifest")
    parser.add_argument("--device", default="auto", help="inference device, e.g. cuda, dml or cpu")
    parser.add_argument("--out", type=Path, default=Path("quadrf.mp4"), help="decoded video path")


def receive_command(args: argparse.Namespace) -> int:
    combined, verified = acquire_capture(
        args.capture, n_gops=args.gops, start=args.start, seconds=args.seconds,
        sample_rate=args.sample_rate, cfo_hz=args.cfo_hz,
    )
    codec = AETVCodec(args.checkpoint, device=args.device, mode="Q250")
    frames = [codec.decode_gop(*demodulate_quadrf_rx(iq)) for iq in combined]
    write_mp4(np.concatenate(frames, axis=0), args.out, codec.mode.fps)
    print(json.dumps({
        "output": str(args.out), "frames": sum(len(gop) for gop in frames),
        "verified_beacon_gops": verified, "device": str(codec.device),
    }))
    return 0
