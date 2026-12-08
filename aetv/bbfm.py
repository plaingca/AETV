"""4,800-baud soft-symbol BBFM at an 8 kHz flat FM sample interface."""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import linalg, signal
from scipy.fft import dct

RATE = 8000
BAUD = 4800
UPSAMPLE = 3
SPS = RATE * UPSAMPLE // BAUD
FRAME_SYMBOLS = 192
FRAME_TICKS = FRAME_SYMBOLS * SPS
FRAMES = 5
FRAME_SAMPLES = FRAME_TICKS // UPSAMPLE
BLOCK_SAMPLES = FRAMES * FRAME_SAMPLES
LATENT_FRAMES = 2 * FRAMES
LATENT_DIM = 64
SYNC = .9 * np.random.default_rng(1948).permutation(np.r_[np.ones(12), -np.ones(12)])
PILOT_INDEX = 24 + 10 + 21 * np.arange(8)
PILOTS = .85 * linalg.hadamard(8, dtype=float)[1:7]
DATA_INDEX = np.setdiff1d(np.arange(24, FRAME_SYMBOLS), PILOT_INDEX)
KNOWN = np.r_[np.arange(len(SYNC)), PILOT_INDEX]
TICKS = SPS * np.arange(FRAME_SYMBOLS)
SYNC_TICKS = TICKS[:len(SYNC)]
COMPAND = .62
RX_CORNERS_HZ = (0, 25, 60, 110, 180, 280, 420)
POSTERIOR_GRID = np.linspace(-6, 6, 241)
LOG_NORMAL = -.5 * POSTERIOR_GRID**2


@dataclass(frozen=True)
class Protection:
    """Transmit gains in codeword order and real weights for the parity sums."""

    gains: np.ndarray
    parity: np.ndarray
    order: np.ndarray | None = None
    mixed_lanes: tuple[int, ...] = ()
    basis: np.ndarray | None = None
    noise_spectrum: np.ndarray | None = None
    pilot_sign: float = 1.
    compand: float = COMPAND
    sync: np.ndarray = field(default_factory=lambda: SYNC)

    def transform_wire(self, wire, inverse=False):
        if self.basis is None:
            return wire
        shape = wire.reshape(FRAMES, FRAMES, 32)
        result = shape.copy()
        lanes = self.mixed_lanes
        columns = len(self.basis)
        tiles = 32 // columns
        values = shape[:, lanes, :]
        if inverse:
            transformed = (values.reshape(FRAMES, len(lanes), tiles, columns) @ self.basis.T).swapaxes(-1, -2)
        else:
            coefficients = values.reshape(FRAMES, len(lanes), columns, tiles).swapaxes(-1, -2)
            transformed = coefficients @ self.basis
        result[:, lanes, :] = transformed.reshape(FRAMES, len(lanes), 32)
        return result.reshape(FRAMES, 160)

    def noise_factors(self):
        factors = np.ones((FRAMES, 32))
        if self.noise_spectrum is not None:
            factors[self.mixed_lanes, :] = np.repeat(self.noise_spectrum, 32 // len(self.noise_spectrum))
        return factors.reshape(160)

    def source_order(self, values):
        flat = values.reshape(FRAMES, 128)
        if self.order is not None:
            flat = flat[:, np.argsort(self.order)]
        return flat.reshape(LATENT_FRAMES, LATENT_DIM)


EQUAL_PROTECTION = Protection(np.ones(160), np.full((4, 32), .5))
SPECTRAL_PROTECTION = Protection(
    EQUAL_PROTECTION.gains, EQUAL_PROTECTION.parity,
    mixed_lanes=(0, 1, 2, 3), basis=dct(np.eye(4), type=2, axis=0, norm="ortho"),
    # RF discriminator noise in the cosine basis, shrunk toward unit variance
    # to account for the receiver's non-Gaussian and uncorrelated errors.
    noise_spectrum=np.array([.3459, .6802, 1.0741, 1.8998]),
    pilot_sign=-1.,
)
SPECTRAL_TIGHT_PROTECTION = replace(
    SPECTRAL_PROTECTION, compand=.54,
    # Keep receivers tuned to the original compander from acquiring this profile.
    sync=.9 * np.random.default_rng(1682).permutation(np.r_[np.ones(12), -np.ones(12)]),
)
VIDEO_PROTECTION = replace(
    SPECTRAL_TIGHT_PROTECTION,
    # Orthogonal sync word separating 4 fps H3 video bursts from KVAE speech.
    sync=.9 * np.random.default_rng(24194).permutation(np.r_[np.ones(12), -np.ones(12)]),
)


def _rrc():
    a = .2
    t = np.arange(-8 * SPS, 8 * SPS + 1) / SPS
    h = np.empty_like(t, dtype=float)
    nz = t != 0
    n = t[nz]
    h[nz] = (np.sin(np.pi * n * (1 - a)) + 4 * a * n * np.cos(np.pi * n * (1 + a))) / (
        np.pi * n * (1 - (4 * a * n)**2))
    h[~nz] = 1 - a + 4 * a / np.pi
    return h / h.max()


PULSE = _rrc()


def _interleave(values, inverse=False):
    sign = -1 if inverse else 1
    return np.column_stack([np.roll(values[:, i * 32:(i + 1) * 32], i * sign, axis=0)
                            for i in range(FRAMES)])


def pack_block(coordinates, protection=EQUAL_PROTECTION):
    """128 systematic values and 32 sums per 40 ms, across five wire frames."""
    payload = np.asarray(coordinates).reshape(FRAMES, 128)
    if protection.order is not None:
        payload = payload[:, protection.order]
    source = payload.reshape(FRAMES, 4, 32)
    codes = np.column_stack((source.reshape(FRAMES, 128), (protection.parity * source).sum(axis=1)))
    frames = np.empty((FRAMES, FRAME_SYMBOLS))
    frames[:, :24] = protection.sync
    frames[:, PILOT_INDEX] = protection.pilot_sign * PILOTS[:FRAMES]
    modulated = _interleave(np.tanh(protection.compand * codes) * protection.gains)
    frames[:, DATA_INDEX] = protection.transform_wire(modulated)
    return frames


def recover_block(wire, weights, *, ridge=.012, parity=True, protection=EQUAL_PROTECTION):
    samples = _interleave(protection.transform_wire(wire, inverse=True), inverse=True) / protection.gains
    y = np.arctanh(np.clip(samples, -.978, .978)) / protection.compand
    wire_precision = weights / protection.noise_factors()
    w = _interleave(wire_precision, inverse=True) * protection.gains**2
    data = y[:, :128].reshape(FRAMES, 4, 32)
    precision = w[:, :128].reshape(FRAMES, 4, 32)
    inverse = 1 / np.maximum(precision + ridge, 1e-8)
    estimate = data * precision * inverse
    if parity:
        wp = w[:, 128:]
        residual = y[:, 128:] - (protection.parity * estimate).sum(axis=1)
        uncertainty = (protection.parity**2 * inverse).sum(axis=1)
        correction = wp * residual / (1 + wp * uncertainty)
        estimate += inverse * protection.parity * correction[:, None, :]
    return protection.source_order(estimate).astype(np.float32)


def _posterior(observed, noise, mean, variance, compand, *, want_variance=False):
    """Moments of a Gaussian prior after a noisy, companded observation."""
    samples = mean[..., None] + np.sqrt(variance[..., None]) * POSTERIOR_GRID
    mismatch = np.tanh(compand * samples) - observed[..., None]
    log_prob = LOG_NORMAL - .5 * mismatch**2 / np.maximum(noise[..., None], .0003)
    prob = np.exp(log_prob - log_prob.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    updated = (prob * samples).sum(axis=-1)
    if want_variance:
        return updated, (prob * (samples - updated[..., None])**2).sum(axis=-1)
    return updated


def _recover_noisy_block(wire, noise, protection=EQUAL_PROTECTION):
    observed = _interleave(protection.transform_wire(wire, inverse=True), inverse=True) / protection.gains
    variance = _interleave(noise * protection.noise_factors(), inverse=True) / protection.gains**2
    source = observed[:, :128].reshape(FRAMES, 4, 32)
    noise = variance[:, :128].reshape(source.shape)
    mean, uncertainty = _posterior(source, noise, np.zeros_like(source), np.ones_like(source),
                                   protection.compand, want_variance=True)
    parity_mean = (protection.parity * mean).sum(axis=1)
    parity_variance = (protection.parity**2 * uncertainty).sum(axis=1)
    corrected = _posterior(observed[:, 128:], variance[:, 128:], parity_mean, parity_variance,
                           protection.compand)
    adjustment = (corrected - parity_mean) / parity_variance
    estimate = mean + uncertainty * protection.parity * adjustment[:, None, :]
    return protection.source_order(estimate).astype(np.float32)


class Transmitter:
    def __init__(self, drive=.62, *, protection=EQUAL_PROTECTION):
        if not 0 < drive <= 1:
            raise ValueError("BBFM waveform drive must be in (0, 1]")
        self.drive = drive
        self.protection = protection
        self._state = np.zeros(len(PULSE) - 1)
        self.clipped = 0
        self.samples = 0

    def _shape(self, symbols):
        up = np.zeros(np.size(symbols) * SPS)
        up[::SPS] = np.ravel(symbols)
        shaped, self._state = signal.lfilter(PULSE, [1.], up, zi=self._state)
        audio = self.drive * shaped[::UPSAMPLE]
        self.samples += len(audio)
        self.clipped += np.count_nonzero(np.abs(audio) > 1)
        return np.rint(np.clip(audio, -1, 1) * 127).astype(np.int8).tobytes()

    def block(self, coordinates):
        return self._shape(pack_block(coordinates, self.protection))

    def finish(self):
        end = np.zeros(FRAME_SYMBOLS)
        end[:24] = self.protection.sync
        end[PILOT_INDEX] = self.protection.pilot_sign * PILOTS[FRAMES]
        return self._shape(np.r_[end, np.zeros(24)])


@dataclass
class BBFMStats:
    locks: int = 0
    frames: int = 0
    erased: int = 0
    blocks: int = 0
    cable_gaps: int = 0
    ends: int = 0


@dataclass(frozen=True)
class LatentBlock:
    coordinates: np.ndarray
    noise: np.ndarray


class Receiver:
    """Acquires from the burst, tracks sample phase, and deinterleaves erasures."""

    def __init__(self, audio_corner_hz=0, *, soft_decode=False, protection=EQUAL_PROTECTION, pilot_equalizer=None):
        self.audio_corner_hz = audio_corner_hz
        self._soft_decode = soft_decode
        self.protection = protection
        self._pilot_equalizer = pilot_equalizer
        lookaround = getattr(pilot_equalizer, "lookaround_ticks", 0)
        self._history = max(16, lookaround + 7)
        self._lookahead = max(10, lookaround + 2)
        self._variance_projection = (replace(protection, basis=protection.basis**2)
                                     if pilot_equalizer is not None and protection.basis is not None else protection)
        self._sync = protection.sync
        self._pilots = protection.pilot_sign * PILOTS
        if audio_corner_hz:
            # Invert a first-order high-pass above a small floor. A finite
            # gain at DC keeps offsets and quantization noise bounded.
            corner = 2 * RATE * np.tan(np.pi * audio_corner_hz / RATE)
            floor = max(2 * np.pi * 4, .07 * corner)
            self._eq = signal.bilinear([1., corner], [1., floor], fs=RATE)
        else:
            self._eq = None
        self.stats = BBFMStats()
        self._clear()

    def _clear(self):
        self.pilot_error = 0.
        self.initial_phase = 0
        self._eq_state = np.zeros(1)
        self._state = np.zeros(len(PULSE) - 1)
        self._buf = np.empty(0)
        self._cursor = None
        self._period = float(FRAME_TICKS)
        self._previous = None
        self._misses = 0
        self._phase = 0
        self._wire = np.zeros((FRAMES, 160))
        self._weights = np.zeros_like(self._wire)
        self._noise = np.full(FRAMES, np.inf)
        self._noise_ratio = np.ones((FRAMES, 160))

    def _decode(self):
        estimate = recover_block(self._wire, self._weights, protection=self.protection)
        if not self._soft_decode:
            return estimate
        valid = np.isfinite(self._noise)
        noise = np.broadcast_to(self._noise[:, None], self._wire.shape)
        if self._pilot_equalizer is not None and np.any(self._noise_ratio[valid] != 1.):
            # Propagate the diagonal of the symbol uncertainty through the DCT.
            # Erasure infinities are restored after the transform.
            variance = self._noise_ratio * np.where(valid, self._noise, 0.)[:, None]
            noise = self._variance_projection.transform_wire(variance, inverse=True)
            noise[~valid] = np.inf
        observed = noise[valid]
        # At low error rates retain the nearly lossless inverse. Increase the
        # prior's influence as the received amplitudes become less reliable.
        mix = np.clip((np.median(observed) - .005) / .02, 0, 1)
        if mix == 0:
            return estimate
        posterior = _recover_noisy_block(self._wire, noise, self.protection)
        return ((1 - mix) * estimate + mix * posterior).astype(np.float32)

    def _block(self):
        frame_noise = np.broadcast_to(self._noise[:, None], self._wire.shape)
        wire_noise = frame_noise * self.protection.noise_factors()
        source_noise = _interleave(wire_noise, inverse=True)[:, :128] / self.protection.gains[:128]**2
        # A missing systematic observation may have been recovered by parity.
        # Its reliability remains lower than a received coordinate's.
        noise = self.protection.source_order(np.minimum(source_noise, .5)).astype(np.float32)
        return LatentBlock(self._decode(), noise)

    def gap(self):
        self.stats.cable_gaps += 1
        self._clear()

    def _scores(self, positions):
        if not len(positions):
            return np.empty(0)
        rows = self._buf[positions[:, None] + SYNC_TICKS]
        centered = rows - rows.mean(axis=1, keepdims=True)
        return np.abs(np.einsum("ij,j->i", centered, self._sync)) / np.maximum(
            np.linalg.norm(centered, axis=1) * np.linalg.norm(self._sync), 1e-12)

    def _best(self, low, high):
        positions = np.arange(max(1, low), min(high, len(self._buf) - FRAME_TICKS - 2) + 1)
        if not len(positions):
            return None, 0.
        scores = self._scores(positions)
        index = int(scores.argmax())
        pos = positions[index]
        a, b, c = self._scores(np.arange(pos - 1, pos + 2))
        curvature = a - 2 * b + c
        offset = .5 * (a - c) / curvature if curvature < -1e-7 else 0.
        return pos + np.clip(offset, -.5, .5), float(scores[index])

    def _read(self, position):
        ticks = position + TICKS
        start = ticks.astype(int)
        frac = ticks - start
        observed = (1 - frac) * self._buf[start] + frac * self._buf[start + 1]
        sync = observed[:len(self._sync)]
        sync_gain = sync @ self._sync / (self._sync @ self._sync)
        pilot = (observed[PILOT_INDEX] - sync.mean()) / max(abs(sync_gain), 1e-9) * np.sign(sync_gain)
        votes = self._pilots @ pilot
        phase = int(votes.argmax())
        known = np.r_[self._sync, self._pilots[phase]]
        meas = observed[KNOWN]
        offset = meas.mean()
        gain = (meas - offset) @ known / (known @ known)
        if abs(gain) < 1e-8:
            return phase, np.zeros(160), 0., np.inf
        clipped = (observed - offset) / gain
        noise = float(np.mean((clipped[KNOWN] - known)**2))
        confidence = min(1., .07 / max(noise, .01))
        valid = votes[phase] > 2.5 and noise < .50
        return phase, clipped[DATA_INDEX], confidence if valid else 0., noise

    def _acquire(self):
        stop = len(self._buf) - 2 * FRAME_TICKS - 12
        if stop < 2:
            return False
        positions = np.arange(1, stop)
        scores = self._scores(positions)
        peaks = signal.find_peaks(np.r_[0, scores, 0], height=.74, distance=SPS * 2)[0] - 1
        for index in peaks:
            pos = positions[index]
            first, _ = self._best(pos - 2, pos + 2)
            expected = pos + FRAME_TICKS
            second, score = self._best(expected - 7, expected + 7)
            if score < .71:
                continue
            phase, _, quality, _ = self._read(first)
            after, _, quality_after, _ = self._read(second)
            if quality and quality_after and phase < FRAMES and after in ((phase + 1) % FRAMES, FRAMES):
                self._cursor, self._phase = first, phase
                self._previous, self._misses = None, 0
                if self.stats.locks == 0:
                    self.initial_phase = phase
                self._wire.fill(0)
                self._weights.fill(0)
                self._noise.fill(np.inf)
                self.stats.locks += 1
                return True
        return False

    def push(self, samples):
        """Yield ten latent frames for each completed 200 ms payload block."""
        for block in self.push_blocks(samples):
            yield block.coordinates

    def push_blocks(self, samples):
        """Yield coordinates with the pilot residual for their wire frames."""
        pcm = np.frombuffer(samples, np.int8).astype(float) / 127
        if self._eq is not None:
            pcm, self._eq_state = signal.lfilter(*self._eq, pcm, zi=self._eq_state)
        up = np.zeros(len(pcm) * UPSAMPLE)
        up[::UPSAMPLE] = pcm
        filtered, self._state = signal.lfilter(PULSE, [1.], up, zi=self._state)
        self._buf = np.r_[self._buf, filtered]
        while self._cursor is not None or self._acquire():
            nominal = int(round(self._cursor))
            if nominal + FRAME_TICKS + self._lookahead >= len(self._buf):
                break
            pos, score = self._best(nominal - 6, nominal + 6)
            phase, data, quality, noise = self._read(pos) if score >= .61 else (None, None, 0., np.inf)
            # An end marker follows a full block and has zero payload. A
            # corrupted pilot on a speech frame can otherwise look like one.
            end = phase == FRAMES and quality and self._phase == 0 and np.mean(data**2) < max(.045, 1.9 * noise)
            if end:
                self.stats.ends += 1
                self._buf = self._buf[int(pos) + FRAME_TICKS:]
                self._cursor = None
                self._wire.fill(0)
                self._weights.fill(0)
                self._noise.fill(np.inf)
                continue
            if phase == self._phase and quality:
                self.pilot_error += noise
                if self._pilot_equalizer is not None:
                    data, self._noise_ratio[phase] = self._pilot_equalizer.correct(
                        self._buf, pos, self._sync, self._pilots[phase], self.audio_corner_hz, data, noise
                    )
                self._wire[phase] = data
                self._weights[phase] = quality
                self._noise[phase] = noise
                if self._previous is not None:
                    measured = (pos - self._previous) / (1 + self._misses)
                    self._period += .045 * np.clip(measured - self._period, -.5, .5)
                self._previous, self._misses = pos, 0
                self._cursor = pos + self._period
                self.stats.frames += 1
            else:
                self._wire[self._phase].fill(0)
                self._weights[self._phase].fill(0)
                self._noise[self._phase] = np.inf
                self.stats.erased += 1
                self._misses += 1
                self._cursor += self._period
            if self._phase == FRAMES - 1:
                if np.any(self._weights):
                    self.stats.blocks += 1
                    yield self._block()
                self._wire.fill(0)
                self._weights.fill(0)
                self._noise.fill(np.inf)
            self._phase = (self._phase + 1) % FRAMES
            if self._misses >= 3:
                trim = max(0, int(self._cursor) - FRAME_TICKS)
                self._buf = self._buf[trim:]
                self._cursor = None
        trim = (max(0, len(self._buf) - 2 * FRAME_TICKS - 14) if self._cursor is None
                else max(0, int(self._cursor) - self._history))
        if trim:
            self._buf = self._buf[trim:]
            if self._cursor is not None:
                self._cursor -= trim
                if self._previous is not None:
                    self._previous -= trim


class AdaptiveReceiver:
    """Select a bounded audio-path correction from the first decoded block."""

    def __init__(self, *, soft_decode=True, protection=EQUAL_PROTECTION, pilot_equalizer=None):
        self.stats = BBFMStats()
        self.audio_corner_hz = None
        self.pilot_fit_error = None
        self._soft_decode = soft_decode
        self.protection = protection
        self._pilot_equalizer = pilot_equalizer
        self._search()

    def _search(self):
        self._receiver = None
        self._probes = [Receiver(corner, soft_decode=self._soft_decode, protection=self.protection,
                                 pilot_equalizer=self._pilot_equalizer)
                        for corner in RX_CORNERS_HZ]

    def gap(self):
        self.stats.cable_gaps += 1
        self._search()

    @staticmethod
    def _pilot_fit_error(receiver):
        stats = receiver.stats
        missed = stats.erased + receiver.initial_phase
        return (receiver.pilot_error + .5 * missed) / (stats.frames + missed)

    @staticmethod
    def _merit(receiver):
        # Prefer a smaller correction if the pilot fits are close.
        return AdaptiveReceiver._pilot_fit_error(receiver) + .000015 * receiver.audio_corner_hz

    def push(self, samples):
        for block in self.push_blocks(samples):
            yield block.coordinates

    def push_blocks(self, samples):
        ends = self.stats.ends
        if self._receiver is None:
            eligible = []
            for probe in self._probes:
                groups = list(probe.push_blocks(samples))
                if groups:
                    eligible.append((probe, groups))
            if not eligible:
                return
            receiver, groups = min(eligible, key=lambda item: self._merit(item[0]))
            self.audio_corner_hz = receiver.audio_corner_hz
            self.pilot_fit_error = self._pilot_fit_error(receiver)
            self._receiver = receiver
            self._probes.clear()
            for name, value in vars(receiver.stats).items():
                setattr(self.stats, name, getattr(self.stats, name) + value)
            receiver.stats = self.stats
            yield from groups
        else:
            yield from self._receiver.push_blocks(samples)
        if ends != self.stats.ends:
            self._search()


def _passband_inverse(corner_hz):
    nfft = 4096
    hz = np.fft.rfftfreq(nfft, 1 / RATE)
    sos = signal.butter(1, corner_hz, "lowpass", fs=RATE, output="sos")
    _, response = signal.sosfreqz(sos, worN=hz, fs=RATE)
    # Limit noise amplification near the edge of the useful modem band.
    inverse = response.conj() / (abs(response)**2 + .10 * (hz / 2800)**2)
    inverse = 1 + (inverse - 1) * np.clip((3900 - hz) / 750, 0, 1)
    half = 12
    impulse = np.fft.fftshift(np.fft.irfft(inverse))
    taps = impulse[nfft//2-half:nfft//2+half+1] * np.hanning(2*half+1)
    return taps / taps.sum()


class _PassbandProbe:
    def __init__(self, corner_hz, protection, pilot_equalizer):
        self.corner_hz = corner_hz
        self.taps = _passband_inverse(corner_hz) if corner_hz else None
        self.state = np.zeros(len(self.taps)-1) if corner_hz else None
        self.receiver = AdaptiveReceiver(protection=protection, pilot_equalizer=pilot_equalizer)
        self.pending = []

    def push_blocks(self, samples):
        if self.taps is not None:
            pcm = np.frombuffer(samples, np.int8).astype(float)
            corrected, self.state = signal.lfilter(self.taps, [1.], pcm, zi=self.state)
            samples = np.rint(np.clip(corrected, -128, 127)).astype(np.int8).tobytes()
        yield from self.receiver.push_blocks(samples)

    def merit(self):
        return self.receiver.pilot_fit_error + (.002 if self.corner_hz else 0.)


class PassbandReceiver:
    """Choose a bounded upper-edge correction from the burst pilots."""

    def __init__(self, *, protection=EQUAL_PROTECTION, pilot_equalizer=None):
        self.stats = BBFMStats()
        self.protection = protection
        self._pilot_equalizer = pilot_equalizer
        self.audio_corner_hz = None
        self.passband_corner_hz = None
        self._search()

    def _search(self):
        self._before_burst = vars(self.stats).copy()
        self._selected = None
        self._probes = [_PassbandProbe(hz, self.protection, self._pilot_equalizer) for hz in (0, 2200, 3000)]

    def gap(self):
        self.stats.cable_gaps += 1
        self._search()

    def push(self, samples):
        for block in self.push_blocks(samples):
            yield block.coordinates

    def push_blocks(self, samples):
        ends = self.stats.ends
        if self._selected is None:
            for probe in self._probes:
                probe.pending.extend(probe.push_blocks(samples))
            eligible = [probe for probe in self._probes if probe.pending]
            # Prefer comparing on the first block the bypass path can decode.
            # Let a corrected path win on its own if the bypass cannot acquire.
            if not self._probes[0].pending and not any(
                    len(probe.pending) > 1 or probe.receiver.stats.ends for probe in eligible):
                return
            self._selected = min(eligible, key=lambda probe: probe.merit())
            self.passband_corner_hz = self._selected.corner_hz
            groups = self._selected.pending
            self._selected.pending = []
            self._probes.clear()
        else:
            groups = list(self._selected.push_blocks(samples))
        state = self._selected.receiver
        self.audio_corner_hz = state.audio_corner_hz
        for name, value in vars(state.stats).items():
            setattr(self.stats, name, self._before_burst[name] + value)
        yield from groups
        if ends != self.stats.ends:
            self._search()
