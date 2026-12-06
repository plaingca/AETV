"""Bounded learned symbol correction driven by the BBFM sync and pilots."""

from pathlib import Path

import numpy as np

from .bbfm import DATA_INDEX, KNOWN, TICKS, SPECTRAL_TIGHT_PROTECTION

CHECKPOINT = Path(__file__).with_name("bbfm_pilot_eq.npz")
OFFSETS = np.array([-10, -7, -5, -3, -2, 0, 2, 3, 5, 7, 10])
CENTER = 5
SYNC_INVERSE = np.linalg.pinv(
    np.lib.stride_tricks.sliding_window_view(SPECTRAL_TIGHT_PROTECTION.sync, 7)
)


class PilotEqualizer:
    """Estimate amplitude corrections and relative observation variances on CPU."""

    def __init__(self, path=CHECKPOINT):
        with np.load(path, allow_pickle=False) as data:
            self.weights = [data[f"w{i}"] for i in range(3)]
            self.biases = [data[f"b{i}"] for i in range(3)]
            self.center = data["center"]
            self.scale = data["scale"]

    def correct(self, waveform, position, sync, pilot, audio_corner_hz, payload, variance):
        if variance <= .026:
            return payload, 1.
        ticks = position + TICKS[:, None] + OFFSETS
        samples = np.interp(ticks, np.arange(len(waveform)), waveform)
        known = np.r_[sync, pilot]
        observed = samples[KNOWN, CENTER]
        offset = observed.mean()
        gain = (observed - offset) @ known / (known @ known)
        samples = np.clip((samples - offset) / gain, -3, 3)
        taps = SYNC_INVERSE @ samples[3:21, CENTER]
        side_energy = np.linalg.norm(np.r_[taps[:3], taps[4:]])
        strength = np.clip((variance - .026) / .020, 0, 1) * np.clip((side_energy - .15) / .065, 0, 1)
        if strength == 0:
            return payload, 1.

        pilot_residual = samples[KNOWN[len(sync):], CENTER] - pilot
        context = np.r_[taps, np.log1p(35 * variance), audio_corner_hz / 420,
                        np.sqrt(np.mean(pilot_residual**2))]
        features = np.column_stack((samples[DATA_INDEX], np.broadcast_to(context, (len(DATA_INDEX), len(context)))))
        features = np.clip((features.astype(np.float32) - self.center) / self.scale, -7, 7)
        for weight, bias in zip(self.weights[:2], self.biases[:2]):
            features = np.maximum(features @ weight + bias, 0)
        mean, log_ratio = (features @ self.weights[2] + self.biases[2]).T
        correction = .28 * np.tanh(mean)
        # Preserve the received amplitude scale for the analog parity decoder.
        correction -= payload * ((correction @ payload) / (payload @ payload + 1e-8))
        trust = strength * np.clip((.115 - variance) / .050, 0, 1)
        ratio = 1 + trust * (np.sqrt(np.clip(np.exp(np.clip(log_ratio, -2, 2)), .30, 2.)) - 1)
        return payload + .65 * strength * correction, ratio
