"""Beacon and pilot acquisition for the H3-QuadRF burst receiver."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage, signal

from .beacon import (
    BEACON_CALLSIGN_BITS,
    BEACON_COUNTER_BITS,
    BEACON_MODE_BITS,
    MAX_FRAME_COUNTER,
    SUPERFRAME_LEN,
    SYNC,
    SYNC_LEN,
    _payload_candidates,
    decode_superframe,
    encode_superframe,
)
from .quadrf_waveform import (
    QUADRF_ACTIVE_BINS,
    QUADRF_FS,
    QUADRF_GOP_SAMPLES,
    QUADRF_NCP,
    QUADRF_NFFT,
    QUADRF_NSYM,
    QUADRF_TOTAL_SYMS,
    _LAYOUT,
)

# Experimental QuadRF beacon using V8's Golay and CRC format.
BEACON_MODE = 15
Q250_AV_BEACON_MODE = 14
BEACON_CALLSIGN = "QRF"
BEACON_AMPLITUDE = 0.27
_BEACON_POS = _LAYOUT["data_pos"][: 2 * SUPERFRAME_LEN]
_DIVERSITY_BINS = np.array([-50, -49, 49, 50]) % QUADRF_NFFT
_DIVERSITY_AMPLITUDE = 0.20
_PILOT_POS = _LAYOUT["pilot_pos"]
# Different chip permutations turn a time-selective fade or a narrow spur
# into different soft errors on each copy.
_DIVERSITY_POS = np.stack([
    _BEACON_POS[(np.arange(len(_BEACON_POS)) * stride + shift) % len(_BEACON_POS)]
    for stride, shift in ((3, 0), (5, 47), (7, 101), (11, 163))
], axis=1)
_DIVERSITY_REF = (1j ** np.arange(4)).astype(np.complex64)
_DIVERSITY_CARRIERS = (
    np.exp(2j * np.pi * np.arange(-QUADRF_NCP, QUADRF_NFFT)[:, None] * _DIVERSITY_BINS / QUADRF_NFFT)
    * _DIVERSITY_REF
).astype(np.complex64)


_ACQUISITION_SYMBOLS = 24
_rng = np.random.default_rng(32127)
_acquisition_grid = np.zeros((_ACQUISITION_SYMBOLS, QUADRF_NFFT), np.complex64)
_acquisition_grid[:, QUADRF_ACTIVE_BINS] = (1j ** _rng.integers(
    0, 4, size=(_ACQUISITION_SYMBOLS, len(QUADRF_ACTIVE_BINS)),
)).astype(np.complex64)
_acquisition_body = np.fft.ifft(_acquisition_grid, axis=-1) * QUADRF_NFFT / np.sqrt(len(QUADRF_ACTIVE_BINS))
QUADRF_ACQUISITION_WORD = np.c_[_acquisition_body[:, -QUADRF_NCP:], _acquisition_body].ravel().astype(np.complex64)


def acquire_quadrf_bookends(
    iq: np.ndarray, n_gops: int, *, balanced: bool = False,
) -> tuple[float, float, list[float], np.ndarray]:
    """Find the two coded words immediately adjacent to the payload."""
    word = QUADRF_ACQUISITION_WORD
    size = iq.shape[-1] - len(word) + 1
    gap = n_gops * QUADRF_GOP_SAMPLES + len(word)
    max_drift = 16 * (n_gops + 1)
    if size <= gap + max_drift:
        raise QuadRFLockError("Capture too short for QuadRF acquisition words")
    metric = np.zeros(size, dtype=np.float32)
    # Coherently integrate pairs of symbols, then combine their energies
    # across the word. Carrier phase need only hold for 1.125 ms at a time.
    span = 2 * QUADRF_NSYM
    for offset in range(0, len(word), span):
        section = word[offset:offset + span]
        corr = signal.oaconvolve(
            iq[:, offset:offset + len(metric) + span - 1], section[None, ::-1].conj(), axes=-1, mode="valid",
        )
        metric += np.sum(corr.real ** 2 + corr.imag ** 2, axis=0)
    end_peak = ndimage.maximum_filter1d(metric, size=2 * max_drift + 1)
    # A balanced score stops a single very large correlation peak from
    # winning with a weak, unrelated peak at the other end of the burst.
    first = int(np.argmax(metric[:-gap] * end_peak[gap:] if balanced else metric[:-gap] + end_peak[gap:]))
    lo = max(first + gap - max_drift, 0)
    hi = min(first + gap + max_drift + 1, len(metric))
    last = lo + int(np.argmax(metric[lo:hi]))
    floor = max(float(np.median(metric)), 1e-15)
    scores = [float(metric[k] / floor) for k in (first, last)]
    if min(scores) < 2.0:
        raise QuadRFLockError("QuadRF coded acquisition words failed verification")
    rate = (last - first) / gap
    return first + len(word) * rate, QUADRF_FS * rate, scores, metric


_AV_BEACON_BINS = np.array([-49, 49]) % QUADRF_NFFT
_AV_BEACON_REF = _DIVERSITY_REF[:2]
_AV_BEACON_CARRIERS = (
    np.exp(2j * np.pi * np.arange(-QUADRF_NCP, QUADRF_NFFT)[:, None] * _AV_BEACON_BINS / QUADRF_NFFT)
    * _AV_BEACON_REF
).astype(np.complex64)


def add_quadrf_beacons(
    gops: np.ndarray, *, diversity: bool = False, counter_offset: int = 0, callsign: str = BEACON_CALLSIGN,
    audio: bool = False,
) -> np.ndarray:
    """Place two copies of the V8 beacon on the spare DC resource element."""
    frames = gops.copy()
    symbols = frames[:, :QUADRF_TOTAL_SYMS * QUADRF_NSYM].reshape(
        len(frames), QUADRF_TOTAL_SYMS, QUADRF_NSYM
    )
    mode = Q250_AV_BEACON_MODE if audio else BEACON_MODE
    carriers = _AV_BEACON_CARRIERS if audio else _DIVERSITY_CARRIERS
    for i, frame in enumerate(symbols):
        chips = encode_superframe((counter_offset + i) & MAX_FRAME_COUNTER, callsign, mode)
        copies = np.tile(chips, 2).astype(np.float32)
        frame[_BEACON_POS] += (BEACON_AMPLITUDE * copies)[:, None]
        if diversity:
            frame[_PILOT_POS] += _DIVERSITY_AMPLITUDE * carriers.sum(axis=1)
            for positions, carrier in zip(_DIVERSITY_POS[:, :carriers.shape[1]].T, carriers.T, strict=True):
                frame[positions] += (_DIVERSITY_AMPLITUDE * copies)[:, None] * carrier
    return frames


def decode_quadrf_beacons(
    gops: np.ndarray, *, diversity: bool = False, counter_offset: int = 0, audio: bool = False,
) -> list[dict[str, int | str]]:
    """Equalize soft DC chips from adjacent DMRS estimates and check the V8 CRC."""
    symbols = gops[:, :QUADRF_TOTAL_SYMS * QUADRF_NSYM].reshape(
        len(gops), QUADRF_TOTAL_SYMS, QUADRF_NSYM
    )
    grids = np.fft.fft(symbols[:, :, QUADRF_NCP:], axis=-1)
    pilot_pos = _LAYOUT["pilot_pos"]
    # The nearby occupied bins bracket DC. Their interpolated complex
    # response supplies a phase reference to the in-band beacon at bin zero.
    adjacent = np.flatnonzero((QUADRF_ACTIVE_BINS >= QUADRF_NFFT - 6) | (QUADRF_ACTIVE_BINS <= 6))
    pilot_ref = _LAYOUT["zc"][adjacent].conj()
    found = []
    observations = []
    mode = Q250_AV_BEACON_MODE if audio else BEACON_MODE
    bins, ref = (_AV_BEACON_BINS, _AV_BEACON_REF) if audio else (_DIVERSITY_BINS, _DIVERSITY_REF)
    positions = _DIVERSITY_POS[:, :len(bins)]
    for g, grid in enumerate(grids):
        chan = (grid[pilot_pos][:, QUADRF_ACTIVE_BINS[adjacent]] * pilot_ref).mean(axis=1)
        h = np.interp(_BEACON_POS, pilot_pos, chan)
        chips = (grid[_BEACON_POS, 0] * h.conj()).real.reshape(2, SUPERFRAME_LEN)
        # A known pilot phase lets the two observations combine as soft bits.
        soft = chips.sum(axis=0)
        if diversity:
            pilots = grid[pilot_pos[:, None], bins] * ref.conj()
            # Average neighboring DMRS observations to avoid fitting noise
            # independently on each edge carrier.
            tracked = ndimage.uniform_filter1d(pilots, size=5, axis=0)
            h_edge = np.stack([
                np.interp(pos, pilot_pos, ref) for pos, ref in zip(positions.T, tracked.T, strict=True)
            ], axis=1)
            edge = grid[positions, bins] * ref.conj()
            noise = np.mean(np.abs(pilots - tracked) ** 2, axis=0).clip(min=1e-9)
            edge_soft = ((edge * h_edge.conj()).real / noise).sum(axis=1)
            # DC channel estimates use the standard ZC pilot amplitude.
            scale = BEACON_AMPLITUDE * QUADRF_NFFT / np.sqrt(QUADRF_NFFT)
            dc_noise = np.mean(np.abs(pilots - tracked) ** 2).clip(min=1e-9)
            soft = (scale * soft / dc_noise) + edge_soft.reshape(2, SUPERFRAME_LEN).sum(axis=0)
        if diversity:
            observations.append(soft)
        obs = decode_superframe(soft[SYNC_LEN:], expected_mode=mode)
        if obs is not None:
            counter, callsign, _ = obs
            found.append({"gop": g, "counter": counter, "callsign": callsign})
    if diversity and observations and sum(
        r["counter"] == ((counter_offset + r["gop"]) & MAX_FRAME_COUNTER) for r in found
    ) < 2:
        return _combine_quadrf_beacon_observations(np.stack(observations), found, counter_offset, mode)
    return found


def _combine_quadrf_beacon_observations(
    observations: np.ndarray, decoded: list[dict[str, int | str]], counter_offset: int = 0, mode: int = BEACON_MODE,
) -> list[dict[str, int | str]]:
    # Repeat only complete Golay words that describe the station and mode.
    # Each GOP still needs its own observed counter, CRC and sync chips.
    first = -(-BEACON_COUNTER_BITS // 12) * 24
    last = ((BEACON_COUNTER_BITS + BEACON_CALLSIGN_BITS + BEACON_MODE_BITS) // 12) * 24
    normalization = np.linalg.norm(observations, axis=1).clip(min=1e-12)
    soft = observations / normalization[:, None]
    sync = soft[:, :SYNC_LEN]
    expected = (sync @ SYNC) / (np.linalg.norm(sync, axis=1) * np.linalg.norm(SYNC)).clip(min=1e-12)
    good = np.flatnonzero(expected >= 0.35)
    if len(good) < 2:
        return _match_quadrf_beacon_codebook(soft, decoded, counter_offset, mode)
    payload = soft[:, SYNC_LEN:].copy()
    payload[good, first:last] = payload[good, first:last].sum(axis=0)
    observations_by_station = {}
    for g in good:
        candidates = _payload_candidates(payload[g], mode, budget=256)
        for counter, callsign, _ in candidates:
            if counter == ((counter_offset + g) & MAX_FRAME_COUNTER):
                observations_by_station.setdefault(callsign, {})[int(g)] = {
                    "gop": int(g), "counter": counter, "callsign": callsign,
                }
    verified = [station for station in observations_by_station.values() if len(station) >= 2]
    if len(verified) == 1:
        verified_station = next(iter(verified[0].values()))["callsign"]
        merged = {r["gop"]: r for r in decoded if r["callsign"] == verified_station}
        merged.update(verified[0])
        return [merged[g] for g in sorted(merged)]
    return _match_quadrf_beacon_codebook(soft, decoded, counter_offset, mode)


@lru_cache(maxsize=2)
def _quadrf_counter_codebook(mode: int = BEACON_MODE) -> tuple[np.ndarray, np.ndarray]:
    # Diversity mode transmits a fixed station and mode. Every valid counter
    # maps to a distinct complete V8 codeword including the CRC parity.
    code = np.stack([
        encode_superframe(counter, BEACON_CALLSIGN, mode)
        for counter in range(MAX_FRAME_COUNTER + 1)
    ])
    varying = np.flatnonzero(np.any(code != code[:1], axis=0))
    return code[:, varying], varying


def _match_quadrf_beacon_codebook(
    soft: np.ndarray, decoded: list[dict[str, int | str]], counter_offset: int = 0, mode: int = BEACON_MODE,
) -> list[dict[str, int | str]]:
    code, varying = _quadrf_counter_codebook(mode)
    observations = soft[:, varying]
    scores = observations @ code.T
    scores /= (np.linalg.norm(observations, axis=1) * np.sqrt(len(varying))).clip(min=1e-12)[:, None]
    decision = scores.argmax(axis=1)
    matched = decision == ((counter_offset + np.arange(len(soft))) & MAX_FRAME_COUNTER)
    confidence = scores.max(axis=1)
    best_alternative = np.partition(scores, -2, axis=1)[:, -2]
    verified = np.flatnonzero(matched & (confidence >= 0.34) & (confidence - best_alternative >= 0.025))
    if len(verified) < 2:
        return decoded
    return [{
        "gop": int(g), "counter": int(decision[g]), "callsign": BEACON_CALLSIGN, "method": "codebook",
    } for g in verified]


def estimate_quadrf_inband_snr(gops: np.ndarray) -> float:
    """Estimate effective SNR from the three repeated pilots on occupied bins."""
    repeated = gops[:, :3 * QUADRF_NSYM].reshape(len(gops), 3, QUADRF_NSYM)
    occupied = np.fft.fft(repeated[:, :, QUADRF_NCP:], axis=-1)[:, :, QUADRF_ACTIVE_BINS]
    # Independent oscillators can rotate the common phase between pilots
    # even after the carrier is acquired. Average over occupied bins before
    # taking the magnitude so that rotation does not erase signal power.
    coherent_power = float(np.abs(np.mean(occupied[:, :-1].conj() * occupied[:, 1:], axis=-1)).mean())
    residual_power = float(np.mean(np.abs(occupied) ** 2)) - coherent_power
    return float(10.0 * np.log10(max(coherent_power, 1e-12) / max(residual_power, 1e-12)))


class QuadRFLockError(RuntimeError):
    """The expected pilot train or beacon could not be verified."""


class QuadRFBeaconError(QuadRFLockError):
    """Timing was found, but too few independent beacon counters matched."""


def acquire_quadrf_timing(
    iq: np.ndarray, n_gops: int, *, min_confidence: float = 3.5,
) -> tuple[float, float, list[float], np.ndarray]:
    """Use the repeated ZC pilot pattern for burst timing and track sample drift."""
    metric = quadrf_timing_metric(iq)
    size = len(metric)
    floor = max(float(np.median(metric)), 1e-15)
    smooth = ndimage.maximum_filter1d(metric, size=5)
    max_start = min(size - 1, len(iq[0]) - n_gops * (QUADRF_GOP_SAMPLES - 16))
    if max_start < 0 or n_gops < 3:
        raise RuntimeError("Need three fully captured QuadRF GOPs for pilot timing")
    trial_gops = min(n_gops, 12)
    salience = np.log1p(smooth / floor)
    best = (-np.inf, 0, QUADRF_GOP_SAMPLES)
    for step in range(QUADRF_GOP_SAMPLES - 16, QUADRF_GOP_SAMPLES + 17):
        width = min(max_start + 1, size - (trial_gops - 1) * step)
        if width <= 0:
            continue
        sums = np.zeros(width, np.float32)
        for i in range(trial_gops):
            begin = i * step
            sums += salience[begin:begin + width]
        offset = int(np.argmax(sums))
        if sums[offset] > best[0]:
            best = (float(sums[offset]), offset, step)

    _, start, step = best
    times, confidence = [], []
    for g in range(n_gops):
        guess = round(start + step * g)
        lo, hi = max(0, guess - 8), min(size, guess + 9)
        if hi <= lo:
            raise QuadRFLockError("Incomplete QuadRF pilot sequence")
        k = lo + int(np.argmax(metric[lo:hi]))
        score = float(metric[k] / floor)
        confidence.append(score)
        times.append(float(k))
        # Continuous timing fit from reliable preambles, like the V8 pilot servo.
        good = np.flatnonzero(np.asarray(confidence) >= min_confidence)
        if len(good) >= 2:
            fit_step, fit_start = np.polyfit(good, np.asarray(times)[good], 1)
            if abs(fit_step - QUADRF_GOP_SAMPLES) <= 16:
                start, step = float(fit_start), float(fit_step)

    good = np.flatnonzero(np.asarray(confidence) >= min_confidence)
    if len(good) < max(3, (n_gops + 1) // 2) or np.median(confidence) < min_confidence + 0.5:
        raise QuadRFLockError("QuadRF GOP pilot spacing failed verification")
    residual = np.asarray(times)[good] - (start + step * good)
    if np.median(np.abs(residual)) > 3.0:
        raise QuadRFLockError("QuadRF GOP pilots disagree with the sample-clock fit")
    return start, step * QUADRF_FS / QUADRF_GOP_SAMPLES, confidence, metric


def quadrf_timing_metric(iq: np.ndarray) -> np.ndarray:
    """Correlate the repeated preamble and first staggered pilots."""
    ref = np.zeros(QUADRF_NFFT, np.complex64)
    ref[QUADRF_ACTIVE_BINS] = _LAYOUT["zc"]
    ref = np.fft.ifft(ref).astype(np.complex64)
    ref = np.r_[ref[-QUADRF_NCP:], ref]
    corr = signal.oaconvolve(iq, ref[None, ::-1].conj(), axes=-1, mode="valid")
    power = np.sum(np.abs(corr) ** 2, axis=0)
    # Match the two preamble symbols and the first eight DMRS symbols.
    # The unequal pilot spacings disambiguate the GOP boundary, and summing
    # power lets pilots contribute even when their residual phases differ.
    offsets = np.r_[0, 1, _PILOT_POS[:8]] * QUADRF_NSYM
    size = len(power) - int(offsets[-1])
    if size <= 0:
        raise RuntimeError("Capture too short for QuadRF pilot timing")
    metric = np.zeros(size, np.float32)
    for offset in offsets:
        metric += power[offset:offset + size]
    return metric
