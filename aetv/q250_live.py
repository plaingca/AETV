"""Live Q250 station modem and direct SDR I/O."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import errno
from itertools import chain, repeat
import math
from queue import Empty, Full, Queue
import subprocess
from tempfile import TemporaryFile
import threading
import time

import numpy as np
from scipy import fft, signal

from .beacon import MAX_FRAME_COUNTER
from .quadrf_receive import _mix, _pilot_correct, combine_quadrf_channels, demodulate_quadrf_rx, modulate_q250
from .quadrf_sync import (
    QuadRFLockError, acquire_quadrf_timing, add_quadrf_beacons, decode_quadrf_beacons,
    estimate_quadrf_inband_snr, quadrf_timing_metric,
)
from .quadrf_waveform import (
    QUADRF_FS, QUADRF_GOP_SAMPLES, QUADRF_NCP, QUADRF_NFFT, QUADRF_NSYM, QUADRF_TOTAL_SYMS,
    Q250_AUDIO_VALUES, Q250_AV_NOISE_BINS, Q250_AV_PILOT_HZ,
)
from .sdr import open_pluto, rtl_iq_to_complex, start_rtl_iq, stop_pluto_tx
from .soapy_remote import QuadRF, RX, TX

BASE_RATE = 2 * QUADRF_FS
RADIO_RATE = 8 * QUADRF_FS
RADIO_IF = 350_000
RX_RATE = 4 * QUADRF_FS
# Keep the receiver DC notch below the entire AFC search window, including
# the lower video carriers at -125 kHz error. At this IF the upper guard
# pilot at +125 kHz error still has 21 kHz of margin below Nyquist.
RX_IF = RX_RATE // 4
PLUTO_RX_DMA_BUFFERS = 32
PILOT_HZ = 110_000
_GOP = 2 * QUADRF_GOP_SAMPLES
_PREROLL_GOPS = 4
# After AFC, isolate the occupied carriers before sampling at 256 kS/s.
# Otherwise noise and tuner spurs in the wide acquisition band fold into H3.
_CHANNEL_TAPS = signal.firwin(65, 132_000, fs=BASE_RATE).astype(np.float32)


@dataclass
class ReceivedGop:
    iq: np.ndarray
    callsign: str
    counter: int
    freq_offset: float
    sync_metric: float
    pilot_timing_ppm: float
    snr_db: float
    pilot_evm_pct: float = float("nan")


def _gop(iq, first, step, audio=False):
    positions = first + np.arange(QUADRF_GOP_SAMPLES) * step / QUADRF_GOP_SAMPLES
    margin = len(_CHANNEL_TAPS) // 2 + 2
    lo = max(0, math.floor(first) - margin)
    hi = min(iq.shape[-1], math.ceil(positions[-1]) + margin + 1)
    iq = signal.oaconvolve(iq[:, lo:hi], _CHANNEL_TAPS[None, :], mode="same", axes=-1)
    positions -= lo
    # Four-point cubic interpolation needs only the neighbours of each
    # output sample. Fitting a double-precision spline to the whole capture
    # every 250 ms competes with full-duplex encoding and I/Q capture.
    ix = np.floor(positions).astype(np.intp)
    t = (positions - ix).astype(np.float32)
    a, b, c, d = (np.take(iq, ix + delta, axis=1, mode="clip") for delta in (-1, 0, 1, 2))
    quadratic = 2 * a - 5 * b + 4 * c - d
    cubic = 3 * (b - c) + d - a
    fitted = b + 0.5 * t * (c - a + t * (quadratic + t * cubic))
    symbols = fitted[:, :QUADRF_TOTAL_SYMS * QUADRF_NSYM].reshape(len(iq), -1, QUADRF_NSYM)
    # The cyclic prefix repeats exactly NFFT samples later. Its phase gives
    # fractional carrier error independent of the guard tone or video data.
    # Exclude the filter transient at the beginning of each prefix.
    cp = symbols[:, :, 4:QUADRF_NCP]
    tail = symbols[:, :, QUADRF_NFFT + 4:]
    residual = np.angle(np.vdot(cp, tail)) * QUADRF_FS / (2 * np.pi * QUADRF_NFFT)
    fitted = _mix(fitted, residual, QUADRF_FS)
    return combine_quadrf_channels(fitted, noise_bins=Q250_AV_NOISE_BINS) if audio else combine_quadrf_channels(fitted)


def _guard_offsets(iq, center, radius, limit, pilot_hz=PILOT_HZ):
    segment = iq[:, -65536:]
    window = np.hanning(segment.shape[-1]).astype(np.float32)
    power = np.sum(np.abs(fft.fft(segment * window, axis=-1))**2, axis=0)
    offsets = fft.fftfreq(segment.shape[-1], 1 / BASE_RATE) - pilot_hz
    # The tuner LO is offset from the channel. A guard pilot at channel DC
    # is legitimate (e.g. independent 5.8 GHz oscillators at -110 kHz).
    candidates = np.flatnonzero(np.abs(offsets - center) <= radius)
    if not len(candidates):
        return []
    floor = max(1e-12, np.median(power[candidates]))
    strengths = power[candidates].copy()
    # A narrow DC spur can outrank the adjacent real pilot on QuadRF.
    # Keep DC as a fallback without masking pilots several kHz away.
    dc = np.abs(offsets[candidates] + pilot_hz) <= max(80, 2 * BASE_RATE / segment.shape[-1])
    dc_candidate = np.any(strengths[dc] >= 15 * floor)
    strengths[dc] = 0
    found = []
    for _ in range(limit):
        peak = np.argmax(strengths)
        if strengths[peak] < 15 * floor:
            break
        offset = float(offsets[candidates[peak]])
        found.append(offset)
        strengths[np.abs(offsets[candidates] - offset) <= 1400] = 0
    if dc_candidate:
        found.append(-pilot_hz)
    return found


def _channel_pilot(iq, center=None, pilot_hz=PILOT_HZ):
    """Locate the occupied OFDM band, then measure its upper guard tone."""
    # Several short spectra preserve a wandering pilot that spreads over
    # hundreds of bins in one long FFT. Remove channel DC for this estimate
    # only. The narrow-tone search still covers a coherent pilot at DC.
    size = 2048
    frames = iq[:, -16 * size:].reshape(iq.shape[0], -1, size)
    frames = frames - frames.mean(axis=-1, keepdims=True)
    window = np.hanning(size).astype(np.float32)
    power = fft.fftshift(np.mean(abs(fft.fft(frames * window, axis=-1)) ** 2, axis=(0, 1)))
    hz = fft.fftshift(fft.fftfreq(size, 1 / BASE_RATE))
    radius = 1800
    acquiring = center is None
    if acquiring:
        # Band medians reject isolated CW spurs when matching the two shoulders.
        centers = hz.reshape(-1, 16).mean(axis=1)
        usable = abs(centers) <= 228000
        centers = centers[usable]
        envelope = np.log(np.maximum(np.median(power.reshape(-1, 16), axis=1)[usable], 1e-12))
        trials = np.arange(-124000, 124001, 4000)
        edge = 124000 if pilot_hz == Q250_AV_PILOT_HZ else 96000
        occupied = (abs(centers - trials[:, None]) <= edge).astype(np.float32)
        model = occupied - occupied.mean(axis=1, keepdims=True)
        scores = (model @ envelope) / np.sum(model**2, axis=1)
        best = np.argmax(scores)
        if scores[best] < np.log(1.4):
            return None
        center = trials[best]
        radius = 18000
    offsets = hz - pilot_hz
    band = abs(offsets) <= 125000 if acquiring else np.ones(size, bool)
    candidates = np.flatnonzero((abs(offsets - center) < radius) & band)
    if not candidates.size:
        return None
    peak = candidates[np.argmax(power[candidates])]
    local = (abs(hz - hz[peak]) <= 1000) & band
    floor = np.median(power[abs(offsets - center) < max(6000, radius)])
    if power[peak] <= max(1e-12, 5 * floor):
        return None
    weight = np.maximum(power[local] - floor, 0)
    return float(np.average(offsets[local], weights=weight))


def _center_channel(iq, offset, pilot_hz=PILOT_HZ):
    pilot = abs(offset + pilot_hz)
    if 150 < pilot < 6000:
        # A strong stationary spur at nominal RF can sit just beside the
        # wandering guard pilot. Reject it before extracting common phase.
        # Here the notch is outside the occupied OFDM subcarriers.
        pole = np.float32(np.exp(-2 * np.pi * 200 / BASE_RATE))
        num = np.array([1, -1], np.float32)
        den = np.array([1, -pole], np.float32)
        for _ in range(2):
            iq = signal.lfilter(num, den, iq)
    return _mix(iq, offset, BASE_RATE)


def _prefix_metric(iq):
    # A CW spur correlates at every lag position. OFDM repeats its prefix
    # only once per symbol. Fold 100 ms of IQ to distinguish them cheaply.
    length = 2 * QUADRF_NSYM
    lag = 2 * QUADRF_NFFT
    count = 180 * length
    segment = iq[:, -count-lag:]
    folded = (segment[:, :-lag].conj() * segment[:, lag:]).reshape(len(iq), -1, length)
    cycle = folded.mean(axis=1).sum(axis=0)
    cycle -= cycle.mean()
    width = 2 * QUADRF_NCP - 8
    corr = abs(np.convolve(np.r_[cycle, cycle[:width-1]], np.ones(width), mode="valid"))
    return float(corr.max() / max(1e-12, np.median(corr)))


class LiveQ250:
    """Acquire three pilot-timed GOPs, corroborate counters, then track each GOP."""
    def __init__(self, channels, *, audio=False):
        self.audio = audio
        self.pilot_hz = Q250_AV_PILOT_HZ if audio else PILOT_HZ
        self.buffer = np.empty((channels, 0), np.complex64)
        self.history = np.empty((channels, 0), np.complex64)
        self.next = None
        self.step = float(_GOP)
        self.cfo = 0.
        self.callsign = ""
        self.counter = 0
        self.misses = 0
        self.search_after = 4 * _GOP
        self.quiet_sweeps = 0

    def _verified_gop(self, iq, center, step, counter, callsign):
        metric = quadrf_timing_metric(iq[:, :32768:2])
        low = max(0, center // 2 - 24)
        window = metric[low:center // 2 + 25]
        start = 2 * (low + int(np.argmax(window)))
        fitted = _gop(iq, start, step, self.audio)
        beacons = decode_quadrf_beacons(fitted[None], diversity=True, counter_offset=counter, audio=self.audio)
        if any(b["counter"] == counter and b["callsign"] == callsign for b in beacons):
            timing = window.max() / max(1e-12, np.median(metric))
            return start, fitted, timing
        return None

    def _track_gop(self, window, center, step, counter, callsign, cfo):
        # The guard can drift between GOPs on independent 5.8 GHz PLLs.
        # Accept a local carrier update only with the expected counter and call.
        estimate = _channel_pilot(window, cfo, self.pilot_hz)
        offsets = [estimate] if estimate is not None else _guard_offsets(window, cfo, 1800, 1, self.pilot_hz)
        drift = [(offset + cfo) / 2 for offset in offsets[:1]]
        for offset in dict.fromkeys((*drift, cfo)):
            shifted = _center_channel(window, offset, self.pilot_hz)
            for corrected in (_pilot_correct(shifted, BASE_RATE, self.pilot_hz), shifted):
                verified = self._verified_gop(corrected, center, step, counter, callsign)
                if verified is not None:
                    return (*verified, offset)
        return None

    def _search(self):
        data = self.buffer
        estimate = _channel_pilot(data, pilot_hz=self.pilot_hz)
        if estimate is None and _prefix_metric(data) < 3.5:
            self.quiet_sweeps += 1
            # Occasionally run the full search for weak or guardless signals.
            if self.quiet_sweeps % 8:
                return []
        else:
            self.quiet_sweeps = 0
        offsets = _guard_offsets(data, 0., 125_000, 4, self.pilot_hz)
        if estimate is not None:
            offsets.insert(0, estimate)
        # Keep older samples for recovering preceding counters, while
        # limiting the timing sweep to the most recent four GOPs.
        sweep_start = data.shape[-1] - 4 * _GOP
        for offset in dict.fromkeys((*offsets, 0.)):
            shifted = _center_channel(data[:, sweep_start:], offset, self.pilot_hz)
            candidates = (_pilot_correct(shifted, BASE_RATE, self.pilot_hz), shifted) if offset in offsets else (shifted,)
            for adjusted in candidates:
                try:
                    start, rate, timing, _ = acquire_quadrf_timing(adjusted[:, ::2], 3)
                except QuadRFLockError:
                    continue
                start *= 2
                step = _GOP * rate / QUADRF_FS
                if start < -0.5 or start + 3 * step - 2 >= adjusted.shape[-1]:
                    continue
                gops = np.stack([_gop(adjusted, start + index * step, step, self.audio) for index in range(3)])
                beacons = decode_quadrf_beacons(gops, diversity=True, audio=self.audio)
                for first, second in zip(beacons, beacons[1:]):
                    a, b = int(first["gop"]), int(second["gop"])
                    count = (int(first["counter"]) - a) & MAX_FRAME_COUNTER
                    call = str(first["callsign"])
                    if call != second["callsign"] or int(second["counter"]) != ((count + b) & MAX_FRAME_COUNTER):
                        continue
                    start += sweep_start
                    self.next, self.step, self.cfo = start + 3 * step, step, offset
                    self.callsign, self.counter, self.misses = call, (count + 3) & MAX_FRAME_COUNTER, 0
                    acquired = [self._result(gops[index], count + index, timing[index], offset) for index in range(3)]
                    # Lock can be established on a later trio even when
                    # preceding GOPs are still in the acquisition buffer.
                    earlier = []
                    past, first_sample = data, start
                    if self.history.size:
                        # Preserve samples discarded between idle sweeps. Only
                        # mix/filter this older IQ after a callsign is verified.
                        past = np.concatenate((self.history, data[:, :math.ceil(start + 64)]), axis=-1)
                        first_sample += self.history.shape[-1]
                        self.history = data[:, :0].copy()
                    prior_start, prior_cfo = first_sample, offset
                    for index in range(1, int(first_sample // step) + 1):
                        center = round(prior_start - step)
                        if center < 0:
                            break
                        lo = max(0, center - 64)
                        hi = math.ceil(center + step + 64)
                        counter = (count - index) & MAX_FRAME_COUNTER
                        verified = self._track_gop(past[:, lo:hi], center - lo, step, counter, call, prior_cfo)
                        if verified is None:
                            break
                        local_start, fitted, score, prior_cfo = verified
                        prior_start = lo + local_start
                        earlier.append(self._result(fitted, counter, score, prior_cfo))
                    return earlier[::-1] + acquired
        return []

    def _result(self, iq, counter, timing, cfo):
        return ReceivedGop(
            iq, self.callsign, counter & MAX_FRAME_COUNTER, cfo, float(timing),
            1e6 * (self.step / _GOP - 1), estimate_quadrf_inband_snr(iq[None]),
        )

    def feed(self, samples):
        self.buffer = np.concatenate((self.buffer, samples), axis=-1)
        acquired = []
        if self.next is None:
            if self.buffer.shape[-1] < self.search_after:
                return acquired
            acquired.extend(self._search())
            if self.next is None:
                discard = max(0, self.buffer.shape[-1] - 5 * _GOP)
                if discard:
                    past = np.concatenate((self.history, self.buffer[:, :discard]), axis=-1)
                    self.history = past[:, -6 * _GOP:].copy()
                    self.buffer = self.buffer[:, discard:].copy()
                # Each sweep covers four GOPs. Advance three on a miss so
                # narrowband spurs on an idle receiver don't trigger four
                # expensive sweeps per second and exhaust the live IQ queue.
                # Retain earlier samples for recovery once the call is verified.
                self.search_after = self.buffer.shape[-1] + 3 * _GOP
                return acquired
        while self.next + self.step + 64 < self.buffer.shape[-1]:
            lo = max(0, round(self.next) - 64)
            hi = math.ceil(self.next + self.step + 64)
            windowed = self.buffer[:, lo:hi]
            center = round(self.next) - lo
            candidate = None
            verified = self._track_gop(windowed, center, self.step, self.counter, self.callsign, self.cfo)
            if verified is not None:
                start, iq, timing, self.cfo = verified
                candidate = self._result(iq, self.counter, timing, self.cfo)
                self.next += 0.4 * (lo + start - self.next)
            self.next += self.step
            self.counter = (self.counter + 1) & MAX_FRAME_COUNTER
            if candidate is None:
                self.misses += 1
                if self.misses >= 3:
                    self.buffer = self.buffer[:, max(0, round(self.next) - 2 * _GOP):].copy()
                    self.next = None
                    self.search_after = 4 * _GOP
                    return acquired
            else:
                acquired.append(candidate)
                self.misses = 0
        discarded = max(0, int(self.next) - 128)
        self.buffer = self.buffer[:, discarded:].copy()
        self.next -= discarded
        return acquired


class _Downconverter:
    def __init__(self, channels, rate, offset):
        self.factor = round(rate / BASE_RATE)
        self.rate, self.offset = rate, offset
        self.phase = 0.
        # Pass the +110 kHz pilot even at the +125 kHz acquisition edge.
        self.taps = signal.firwin(129, 245000, fs=rate).astype(np.float32)
        self.state = np.zeros((channels, len(self.taps) - 1), np.complex64)
        self.index = 0

    def __call__(self, block):
        omega = -2 * np.pi * self.offset / self.rate
        rotation = np.exp(1j * (self.phase + omega * np.arange(block.shape[-1]))).astype(np.complex64)
        self.phase = (self.phase + omega * block.shape[-1]) % (2 * np.pi)
        filtered, self.state = signal.lfilter(self.taps, [np.float32(1)], block * rotation, axis=-1, zi=self.state)
        offset = (-self.index) % self.factor
        self.index += block.shape[-1]
        return filtered[:, offset::self.factor]


@contextmanager
def _pluto(settings, receive):
    radio = open_pluto(settings.pluto_uri)
    radio._ctx.set_timeout(2000)
    with ExitStack() as cleanup:
        attrs = ["sample_rate"]
        if receive:
            attrs = ["gain_control_mode_chan0", "rx_hardwaregain_chan0", "sample_rate", "rx_rf_bandwidth", "rx_lo"]
        else:
            power = radio._ctrl.find_channel("altvoltage1", True).attrs["powerdown"]
            if power.value != "1":
                raise RuntimeError("Pluto TX is already enabled")
            attrs += ["tx_lo", "tx_rf_bandwidth", "tx_hardwaregain_chan0"]
        for name in attrs:
            cleanup.callback(setattr, radio, name, getattr(radio, name))
        if not receive:
            cleanup.callback(stop_pluto_tx, radio)
        radio.sample_rate = RX_RATE if receive else RADIO_RATE
        tune = round(settings.sdr_frequency_mhz * 1e6 - (RX_IF if receive else RADIO_IF))
        if receive:
            radio.rx_lo = tune
            radio.rx_rf_bandwidth = 1_200_000
            radio.gain_control_mode_chan0 = "manual"
            radio.rx_hardwaregain_chan0 = settings.pluto_rx_gain
            # Drain the network IIO stream with fewer refills, while retaining
            # room below Nyquist for the entire Q250 band and carrier error.
            radio.rx_buffer_size = 131072
            set_buffers = getattr(radio._rxadc, "set_kernel_buffers_count", None)
            if set_buffers is not None:
                try:
                    set_buffers(PLUTO_RX_DMA_BUFFERS)
                except OSError as error:
                    if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                        raise
                else:
                    # libiio 0.x has a setter but no getter for this count.
                    cleanup.callback(set_buffers, 4)
            elif hasattr(radio, "_rx_buffer_num_blocks"):
                radio._rx_buffer_num_blocks = PLUTO_RX_DMA_BUFFERS
            cleanup.callback(radio.rx_destroy_buffer)
        else:
            radio.tx_lo = tune
            radio.tx_rf_bandwidth = 1_200_000
            radio.tx_cyclic_buffer = False
            radio.disable_dds()
            radio.tx_hardwaregain_chan0 = settings.pluto_tx_gain
        yield radio


@contextmanager
def receive_iq(settings, cancel):
    if settings.rx_source == "pluto":
        with _pluto(settings, True) as radio:
            rate = radio.sample_rate
            offset = settings.sdr_frequency_mhz * 1e6 - radio.rx_lo
            with _buffer_iq(lambda stop: _pluto_blocks(radio, stop), cancel, "pluto", 16) as blocks:
                yield blocks, rate, offset
        return
    frequency = round(settings.sdr_frequency_mhz * 1e6)
    if settings.rx_source == "rtlsdr":
        with _rtl_iq(settings, cancel, frequency - RX_IF) as blocks:
            yield blocks, RX_RATE, RX_IF
        return
    if settings.rx_source != "quadrf":
        raise ValueError(f"Unsupported Q250 receive source {settings.rx_source!r}")
    with QuadRF(settings.quadrf_rx_host) as radio:
        tune = _quadrf_lo(frequency, RX_IF)
        with radio.configured(RX, tune, RX_RATE, settings.quadrf_rx_gain) as rate:
            offset = frequency - radio.get("Frequency", RX)
            with radio.stream(RX, (0, 1, 2, 3)) as (handle, mtu):
                def read(stop):
                    return _batch_iq(radio.receive(handle, mtu, stop))
                with _buffer_iq(read, cancel, "quadrf", 192) as blocks:
                    yield blocks, rate, offset


@contextmanager
def _rtl_iq(settings, cancel, tune):
    label = f"RTL-SDR {settings.rtl_serial}"
    with TemporaryFile() as log, start_rtl_iq(settings, tune, RX_RATE, stderr=log) as radio:
        def read(stop):
            while not stop.is_set():
                data = radio.stdout.read(2 * 131072)
                if not data:
                    if stop.is_set() or cancel.is_set():
                        return
                    log.seek(0)
                    detail = log.read().decode(errors="replace").strip().splitlines()
                    raise RuntimeError(f"{label} stopped producing I/Q" + (f": {detail[-1]}" if detail else ""))
                if len(data) % 2:
                    raise RuntimeError(f"{label} delivered a truncated I/Q sample")
                yield rtl_iq_to_complex(np.frombuffer(data, np.uint8))[None]

        def stop_reader():
            if radio.poll() is None:
                radio.terminate()
                try:
                    radio.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    radio.kill()

        with _buffer_iq(read, cancel, label, 16, stop_reader=stop_reader, idle_timeout=3) as blocks:
            yield blocks


def _quadrf_lo(frequency, offset):
    # The remote driver reads both LOs from status fields in 0.01 MHz units.
    # Tune on that grid and implement the exact remainder in digital IQ.
    return round((frequency - offset) / 10_000) * 10_000


def _pluto_blocks(radio, stop):
    while not stop.is_set():
        yield np.asarray(radio.rx(), np.complex64)[None] / np.float32(2048)


def _batch_iq(blocks):
    batch, count = [], 0
    for block in blocks:
        if block is None:
            batch, count = [], 0
            yield None
            continue
        batch.append(block)
        count += block.shape[-1]
        if count >= 32768:
            yield np.concatenate(batch, axis=-1)
            batch, count = [], 0


@contextmanager
def _buffer_iq(read_blocks, cancel, label, capacity, *, stop_reader=None, idle_timeout=None):
    """Drain the hardware stream while the receiver searches for Q250 timing."""
    pending = Queue(maxsize=capacity)
    finished = threading.Event()
    stopped = threading.Event()
    gap = threading.Event()
    errors = []

    def capture():
        try:
            for block in read_blocks(stopped):
                if cancel.is_set():
                    break
                try:
                    pending.put_nowait(block)
                except Full:
                    try:
                        pending.get_nowait()
                    except Empty:
                        pass
                    gap.set()
                    pending.put_nowait(block)
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    def consume():
        deadline = time.monotonic() + 10
        while not cancel.is_set():
            if gap.is_set():
                gap.clear()
                yield None
            try:
                block = pending.get(timeout=0.1)
            except Empty:
                if finished.is_set():
                    if errors:
                        raise errors[0]
                    return
                if idle_timeout is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"{label} stopped delivering I/Q samples")
            else:
                yield block
                if idle_timeout is not None:
                    deadline = time.monotonic() + idle_timeout

    worker = threading.Thread(target=capture, name=f"aetv-{label}-iq", daemon=True)
    worker.start()
    try:
        yield consume()
    finally:
        stopped.set()
        try:
            if stop_reader is not None:
                stop_reader()
        finally:
            worker.join(timeout=3)
        if worker.is_alive():
            raise TimeoutError(f"{label} IQ read did not return before shutdown")


def capture_q250(settings, cancel, receive_gop, preview, health):
    channels = 4 if settings.rx_source == "quadrf" else 1
    with receive_iq(settings, cancel) as (blocks, rate, offset):
        if rate % BASE_RATE:
            raise RuntimeError(f"Unexpected Q250 hardware rate {rate:g} S/s")
        center = 0.0 if settings.sdr_auto_correct else settings.sdr_rx_correction_hz
        converter = _Downconverter(channels, rate, offset + center)
        preview.fs = rate
        preview.lo_hz = preview.frequency_hz - offset
        decoder = LiveQ250(channels, audio=settings.waveform_mode == "q250_av")
        preroll = None
        health["captured_iq_samples"] = 0
        for block in blocks:
            if block is None:
                health["source_discontinuities"] += 1
                decoder = LiveQ250(channels, audio=settings.waveform_mode == "q250_av")
                preroll = None
                converter = _Downconverter(channels, rate, offset + center)
                continue
            health["captured_iq_samples"] += block.shape[-1]
            base = converter(block)
            preview.write(block)
            for gop in decoder.feed(base):
                gop.freq_offset += center
                health["carrier_offset_hz"] = gop.freq_offset
                if preroll is None:
                    preroll = gop.counter > MAX_FRAME_COUNTER - _PREROLL_GOPS
                if preroll:
                    if gop.counter > MAX_FRAME_COUNTER - _PREROLL_GOPS:
                        continue
                    preroll = False
                receive_gop(gop)


def _modulated_gops(latents, callsign, level, *, preroll=False, min_gops=1, audio=False):
    pilot_hz = Q250_AV_PILOT_HZ if audio else PILOT_HZ
    pilot = (0.35 * np.exp(2j * np.pi * (pilot_hz / QUADRF_FS)
                           * np.arange(QUADRF_GOP_SAMPLES))).astype(np.complex64)
    latents = iter(latents)
    first = next(latents, None)
    if first is None:
        return
    yield np.zeros(QUADRF_FS // 16, np.complex64)
    lead = _PREROLL_GOPS if preroll else 0

    def modulate(latent, counter):
        picture, sound = latent if audio else (latent, None)
        if audio and counter < 0:
            sound = np.zeros(Q250_AUDIO_VALUES, dtype=np.float32)
        iq = add_quadrf_beacons(modulate_q250(picture, audio=sound), diversity=True,
                                counter_offset=counter, callsign=callsign, audio=audio)[0]
        iq += pilot
        iq *= level / max(float(np.max(np.abs(iq))), 1e-8)
        return iq

    # Each GOP is independently equalized by the receiver. Limit its peak
    # before queueing it, so no future video is needed to set the TX level.
    for index, latent in enumerate(chain(repeat(first, lead + 1), latents), -lead):
        yield modulate(latent, index)
    for counter in range(index + 1, min_gops):
        yield modulate(latent, counter)
    yield np.zeros(QUADRF_FS // 4, np.complex64)


def make_burst(latents, callsign, level, *, preroll=False, audio=False):
    return np.concatenate(list(_modulated_gops(latents, callsign, level, preroll=preroll, audio=audio)))


def _radio_blocks(chunks, rate, offset, size):
    """Interpolate and mix a continuous sample clock into fixed DMA writes."""
    up = round(rate / QUADRF_FS)
    if rate != up * QUADRF_FS or up < 2:
        raise ValueError(f"Unsupported Q250 TX sample rate {rate:g}")
    taps = (up * signal.firwin(20 * up + 1, 1 / up, window=("kaiser", 5))).astype(np.float32)
    history = np.zeros(20, np.complex64)
    phase = 0.0
    block = np.empty(size, np.complex64)
    used = 0
    for chunk in chunks:
        data = np.concatenate((history, chunk))
        history = data[-20:].copy()
        samples = signal.upfirdn(taps, data, up=up)[20 * up:len(data) * up]
        samples = _mix(samples, -offset, rate) * np.complex64(np.exp(2j * np.pi * phase))
        phase = (phase + len(samples) * offset / rate) % 1
        for pos in range(0, len(samples), size):
            part = samples[pos:pos + size]
            take = min(size - used, len(part))
            block[used:used + take] = part[:take]
            used += take
            if used == size:
                yield block
                block = np.empty(size, np.complex64)
                used = len(part) - take
                block[:used] = part[take:]
    if used:
        block[used:] = 0
        yield block


@contextmanager
def _tx_chunks(latents, settings, cancel):
    pending = Queue(maxsize=6)
    done = threading.Event()
    errors = []

    def produce():
        try:
            for chunk in _modulated_gops(latents, settings.callsign, settings.tx_level,
                                         preroll=True, min_gops=3, audio=settings.waveform_mode == "q250_av"):
                while not cancel.is_set():
                    try:
                        pending.put(chunk, timeout=0.05)
                        break
                    except Full:
                        pass
                else:
                    return
        except Exception as error:
            errors.append(error)
        finally:
            try:
                close = getattr(latents, "close", None)
                if close is not None:
                    close()
            finally:
                done.set()

    def consume():
        # Cold inference can take time, but once keyed bound the wait for
        # input. A failed camera or encoder must release either transmitter.
        started = False
        last = time.monotonic()
        while not cancel.is_set():
            try:
                item = pending.get(timeout=0.05)
            except Empty:
                if done.is_set():
                    if errors:
                        raise errors[0]
                    return
                if started and time.monotonic() - last > 1:
                    raise TimeoutError("Q250 live source stopped supplying video")
            else:
                yield item
                started = True
                last = time.monotonic()

    worker = threading.Thread(target=produce, name="aetv-q250-encode", daemon=True)
    worker.start()
    try:
        yield consume()
    finally:
        if not done.is_set():
            cancel.set()
        worker.join(timeout=5)
        if worker.is_alive():
            raise TimeoutError("Q250 encoder did not stop")


def transmit_q250(latents, settings, cancel, progress):
    """Send successive encoded GOPs with one radio stream until EOF or cancel."""
    frequency = round(settings.sdr_frequency_mhz * 1e6)
    if cancel.is_set():
        return False
    # Device setup can take seconds on network IIO. Start the live camera
    # clock after configuration, and always dekey before joining its worker.
    with ExitStack() as producer, ExitStack() as stack:
        pluto = settings.tx_backend == "pluto"
        if pluto:
            radio = stack.enter_context(_pluto(settings, False))
            rate, offset, size = radio.sample_rate, frequency - radio.tx_lo, 262144
        else:
            radio = stack.enter_context(QuadRF(settings.quadrf_tx_host))
            if radio.setting(TX, "enable") != "false":
                raise RuntimeError("QuadRF TX is already enabled")
            tune = _quadrf_lo(frequency, RADIO_IF)
            rate = stack.enter_context(radio.configured(TX, tune, RADIO_RATE, settings.quadrf_tx_gain))
            offset, size = frequency - radio.get("Frequency", TX), 32768

        chunks = producer.enter_context(_tx_chunks(latents, settings, cancel))
        blocks = _radio_blocks(chunks, rate, offset, size)
        first_block = next(blocks, None)
        if first_block is None or cancel.is_set():
            return False
        if pluto:
            radio._ctrl.find_channel("altvoltage1", True).attrs["powerdown"].value = "0"
        else:
            handle, mtu = stack.enter_context(radio.stream(TX, (0,)))
            stack.callback(radio.set_setting, TX, "enable", "false")
            radio.set_setting(TX, "antennas", "1")

        start = time.monotonic()
        sent = 0
        progress(0.0)
        for block in chain((first_block,), blocks):
            if cancel.is_set():
                return False
            if pluto:
                block *= 32767
                np.clip(block.real, -32768, 32767, out=block.real)
                np.clip(block.imag, -32768, 32767, out=block.imag)
                radio.tx(block)
            else:
                iq = np.stack([block.real, block.imag], axis=-1)
                iq8 = np.ascontiguousarray(np.rint(np.clip(iq, -1, 1) * 100), dtype=np.int8)
                if radio.write(handle, mtu, iq8, cancel) != size:
                    return False
            sent += size
            seconds = sent / rate
            if time.monotonic() - start > seconds + 5:
                raise TimeoutError("Q250 TX exceeded its sample timing budget")
            progress(seconds)
            if not pluto:
                cancel.wait(max(0, start + seconds - .75 - time.monotonic()))
        if cancel.is_set():
            return False
        if pluto:
            # Drain the IIO/DAC queue before powering down the LO.
            silence = np.zeros(size, np.complex64)
            for _ in range(4):
                if cancel.is_set():
                    return False
                radio.tx(silence)
            cancel.wait(size / rate)
        else:
            cancel.wait(max(0, start + sent / rate - time.monotonic()) + .12)
        return not cancel.is_set()
