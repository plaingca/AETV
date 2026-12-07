"""Pilot acquisition and frame-clock holdover for real RADE discriminator PCM."""

import numpy as np
from scipy import signal

from .audio_io import StreamResampler


_SYMBOL_SAMPLES = 4
_FRAME_SAMPLES = 384
_ACQUIRE = .74
_TRACK = .67
_HEALTHY = .54
_HOLD_FRAMES = 8
_PEAK_LOOKAHEAD = 20


class PcmFrameTracker:
    """Yield normalized payloads, with None marking the end of a locked burst."""

    def __init__(self, modem):
        self._resample = StreamResampler(6, 5)
        self._taps = modem.rrc[::-1].real.astype(np.float32)
        self._filter_history = np.zeros(len(self._taps) - 1, dtype=np.float32)
        pilot = modem.p25_frame_sync[:modem.Nsync_syms].real.copy()
        pilot -= pilot.mean()
        self._pilot_norm = np.linalg.norm(pilot)
        self._pilot_indices = np.arange(len(pilot)) * _SYMBOL_SAMPLES
        self._payload_indices = np.arange(len(pilot), modem.Nframe_syms) * _SYMBOL_SAMPLES
        self._pilot_comb = np.zeros(self._pilot_indices[-1] + 1, dtype=np.float32)
        self._pilot_comb[self._pilot_indices] = 1
        self._pilot_filter = self._pilot_comb.copy()
        self._pilot_filter[self._pilot_indices] = pilot
        self._samples = np.empty(0, dtype=np.float32)
        self._search_from = 0
        self._clock = None
        self._misses = 0
        self._polarity = 1.

    def _scores(self):
        x = self._samples
        total = signal.correlate(x, self._pilot_comb, mode="valid")
        energy = signal.correlate(x**2, self._pilot_comb, mode="valid") - total**2 / len(self._pilot_indices)
        corr = signal.correlate(x, self._pilot_filter, mode="valid")
        scores = np.zeros_like(corr)
        live = energy > 1e-9
        scores[live] = corr[live] / (self._pilot_norm * np.sqrt(energy[live]))
        return scores

    def _acquire(self, scores, stop):
        # Look for two signed pilot peaks exactly one frame apart. Keep
        # enough lookahead to compare adjacent sample phases at that peak.
        limit = min(stop, len(scores) - _FRAME_SAMPLES - 2)
        starts = np.arange(self._search_from, limit - _PEAK_LOOKAHEAD)
        first = scores[starts]
        second = scores[starts + _FRAME_SAMPLES]
        usable = (np.abs(first) >= _ACQUIRE) & (first * second >= 0) & (np.abs(second) >= _ACQUIRE)
        if not np.any(usable):
            self._search_from = max(self._search_from, limit - _PEAK_LOOKAHEAD)
            return False
        first_hit = starts[usable][0]
        nearby = np.arange(first_hit, first_hit + _PEAK_LOOKAHEAD)
        first, second = scores[nearby], scores[nearby + _FRAME_SAMPLES]
        usable = (np.abs(first) >= _ACQUIRE) & (first * second >= 0) & (np.abs(second) >= _ACQUIRE)
        candidates = nearby[usable]
        peak = int(candidates[np.argmax(np.abs(first[usable] + second[usable]))])
        self._clock = float(peak)
        self._polarity = float(np.sign(scores[peak]))
        self._misses = 0
        return True

    def push(self, pcm):
        raw = np.frombuffer(pcm, np.int8).astype(np.float32) / 127.
        signal_in = self._resample(raw).astype(np.float32)
        if not len(signal_in):
            return
        filtered, self._filter_history = signal.lfilter(
            self._taps, [1.], signal_in, zi=self._filter_history
        )
        self._samples = np.concatenate((self._samples, filtered.astype(np.float32)))
        if len(self._samples) <= self._payload_indices[-1]:
            return

        scores = self._scores()
        stop = len(self._samples) - self._payload_indices[-1]
        while True:
            if self._clock is None and not self._acquire(scores, stop):
                break
            predicted = round(self._clock)
            radius = 1 if self._misses == 0 else 2
            if predicted + radius >= stop:
                break
            nearby = np.arange(max(0, predicted - radius), predicted + radius + 1)
            strength = self._polarity * scores[nearby]
            peak = int(np.argmax(strength))
            tick = int(nearby[peak]) if strength[peak] >= _TRACK else predicted
            if self._polarity * scores[tick] >= _HEALTHY:
                self._misses = 0
            else:
                self._misses += 1
            if self._misses > _HOLD_FRAMES:
                self._clock = None
                self._search_from = max(0, predicted - radius)
                yield None
                continue
            pilot = self._samples[tick + self._pilot_indices]
            scale = max(float(np.sqrt(np.mean(pilot**2))), 1e-5)
            payload = self._samples[tick + self._payload_indices] * (self._polarity / scale)
            yield np.clip(payload, -1., 1.)
            self._clock += _FRAME_SAMPLES + np.clip(tick - self._clock, -.2, .2)

        discard = self._search_from if self._clock is None else max(0, round(self._clock) - 2)
        self._samples = self._samples[discard:]
        self._search_from = max(0, self._search_from - discard)
        if self._clock is not None:
            self._clock -= discard
