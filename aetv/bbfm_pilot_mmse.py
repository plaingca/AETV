"""Pilot-derived equalization for the DM32's 8 kHz receive audio."""

import numpy as np
from scipy import signal

from .bbfm import DATA_INDEX, PILOT_INDEX, RATE, SPS, TICKS


def compensate_dm32_deemphasis(chunks):
    """Apply a first-order correction before BBFM timing acquisition."""
    slope = RATE / (2 * np.pi * 180)
    taps = [1 + slope, -slope]
    state = np.zeros(1)
    for chunk in chunks:
        if chunk is None:
            state.fill(0)
            yield None
        elif not chunk:
            yield chunk
        else:
            pcm = np.frombuffer(chunk, np.int8).astype(float)
            corrected, state = signal.lfilter(taps, [1.], pcm, zi=state)
            yield np.rint(np.clip(corrected, -128, 127)).astype(np.int8).tobytes()


class PilotMMSE:
    """Estimate remaining ISI from sync and validate the correction on the pilots."""

    _channel_radius = 3
    _equalizer_radius = 4
    _offsets = SPS * np.arange(-_equalizer_radius, _equalizer_radius + 1)
    lookaround_ticks = int(_offsets[-1])

    def correct(self, waveform, position, sync, pilot, _audio_corner_hz, payload, _variance):
        positions = position + TICKS[:, None] + self._offsets
        samples = np.interp(positions, np.arange(len(waveform)), waveform)
        center = samples[:len(sync), self._equalizer_radius]
        offset = center.mean()
        gain = (center - offset) @ sync / (sync @ sync)
        if abs(gain) < 1e-8:
            return payload, 1.
        samples = (samples - offset) / gain

        # Stay inside the known sync word so unknown payload symbols cannot
        # become targets for the channel estimate.
        radius = self._channel_radius
        known = np.lib.stride_tricks.sliding_window_view(sync, 2 * radius + 1)
        observed = samples[radius:len(sync) - radius, self._equalizer_radius]
        h = np.linalg.solve(known.T @ known + .10 * np.eye(known.shape[1]), known.T @ observed)
        noise = np.mean((observed - known @ h)**2)

        # Linear MMSE under a unit-power symbol prior. Diagonal loading
        # limits noise amplification when the channel has a spectral null.
        n = len(self._offsets)
        channel = np.zeros((n, n + len(h) - 1))
        for tap, row in enumerate(channel):
            row[tap:tap + len(h)] = h
        cross = channel[:, self._equalizer_radius + radius]
        covariance = channel @ channel.T + (.10 + noise) * np.eye(n)
        weights = np.linalg.solve(covariance, cross)
        equalized = samples @ weights
        eq_offset = equalized[:len(sync)].mean()
        eq_gain = (equalized[:len(sync)] - eq_offset) @ sync / (sync @ sync)
        if eq_gain < .25:
            return payload, 1.
        equalized = (equalized - eq_offset) / eq_gain

        # These transmitted pilots were excluded from the fit. Use their
        # residuals to gate the correction and bound the soft-noise update.
        previous = np.mean((samples[PILOT_INDEX, self._equalizer_radius] - pilot)**2)
        error = np.mean((equalized[PILOT_INDEX] - pilot)**2)
        if previous < 1e-9 or error >= .98 * previous:
            return payload, 1.
        ratio = error / previous
        return equalized[DATA_INDEX], float(np.clip(ratio, .4, 1.))
