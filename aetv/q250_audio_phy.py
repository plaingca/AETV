"""Split-edge Q250 audio waveform used by the trained JSCC decoder."""

import numpy as np
from scipy import ndimage

from .quadrf_waveform import (
    _LAYOUT,
    QUADRF_DATA_SYMS,
    Q250_AUDIO_BINS,
    Q250_AUDIO_GAIN,
    Q250_AUDIO_VALUES,
)


def _mapping():
    rng = np.random.default_rng(20261204)
    grid = np.arange(QUADRF_DATA_SYMS * len(Q250_AUDIO_BINS)).reshape(QUADRF_DATA_SYMS, -1)
    copies = []
    for half in np.array_split(grid, 2):
        lower = rng.permutation(half[:, :12].ravel())
        upper = rng.permutation(half[:, 12:].ravel())
        spill = Q250_AUDIO_VALUES // 2 - len(lower)
        copies.extend((rng.permutation(np.r_[lower, upper[:spill]]),
                       upper[spill:spill + Q250_AUDIO_VALUES // 2]))
    return np.stack(copies)


_MAP = _mapping()
_N = np.arange(len(Q250_AUDIO_BINS))
_PILOT = np.exp(-1j * np.pi * 3 * _N * (_N + 1) / len(_N)).astype(np.complex64)
_DATA = _LAYOUT["data_pos"]
_DMRS = _LAYOUT["pilot_pos"]


def fill_audio_grid(grid, audio):
    audio = np.asarray(audio, dtype=np.float32).reshape(len(grid), Q250_AUDIO_VALUES)
    values = (audio[:, ::2] + 1j * audio[:, 1::2]) * (Q250_AUDIO_GAIN / np.sqrt(2))
    spread = np.zeros((len(grid), QUADRF_DATA_SYMS * len(_N)), np.complex64)
    spread[:, _MAP] = values[:, None, :]
    grid[:, :2, Q250_AUDIO_BINS] = _PILOT * Q250_AUDIO_GAIN
    grid[:, _DMRS[:, None], Q250_AUDIO_BINS] = _PILOT * Q250_AUDIO_GAIN
    grid[:, _DATA[:, None], Q250_AUDIO_BINS] = spread.reshape(-1, QUADRF_DATA_SYMS, len(_N))


def recover_audio_grid(grid, noise):
    pilots = grid[_DMRS][:, Q250_AUDIO_BINS] * _PILOT.conj()
    halves = [
        ndimage.convolve1d(band, [.25, .50, .25], axis=1, mode="nearest")
        for band in (pilots[:, :12], pilots[:, 12:])
    ]
    pilots = ndimage.convolve1d(np.concatenate(halves, axis=1), [.15, .70, .15], axis=0, mode="nearest")
    right = _LAYOUT["w_right"][:, None]
    channel = (1 - right) * pilots[_LAYOUT["p_left"]] + right * pilots[_LAYOUT["p_right"]]
    precision = (np.abs(channel)**2 / noise).ravel()[_MAP].sum(axis=0)
    matched = (grid[_DATA][:, Q250_AUDIO_BINS] * channel.conj() / noise).ravel()[_MAP].sum(axis=0)
    values = matched / np.maximum(precision, .05 * (precision + 1))
    received = np.stack((values.real, values.imag), axis=-1).ravel() * np.sqrt(2)
    weights = np.repeat(precision / (precision + 1), 2)
    return received.astype(np.float32), weights.astype(np.float32)
