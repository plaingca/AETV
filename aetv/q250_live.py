"""Live Q250 station modem and direct SDR I/O."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import errno
import math
from queue import Empty, Full, Queue
import threading
import time

import numpy as np
from scipy import fft, signal
from scipy.interpolate import CubicSpline

from .beacon import MAX_FRAME_COUNTER
from .quadrf_receive import _mix, _pilot_correct, combine_quadrf_channels, demodulate_quadrf_rx, modulate_q250
from .quadrf_sync import (
    QuadRFLockError, acquire_quadrf_timing, add_quadrf_beacons, decode_quadrf_beacons,
    estimate_quadrf_inband_snr, quadrf_timing_metric,
)
from .quadrf_waveform import QUADRF_FS, QUADRF_GOP_SAMPLES
from .sdr import open_pluto, stop_pluto_tx
from .soapy_remote import QuadRF, RX, TX

BASE_RATE = 2 * QUADRF_FS
RADIO_RATE = 8 * QUADRF_FS
RADIO_IF = 350_000
RX_RATE = 4 * QUADRF_FS
RX_IF = 180_000
PLUTO_RX_DMA_BUFFERS = 32
PILOT_HZ = 110_000
_GOP = 2 * QUADRF_GOP_SAMPLES
_PREROLL_GOPS = 4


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


def _gop(iq, first, step):
    positions = first + np.arange(QUADRF_GOP_SAMPLES) * step / QUADRF_GOP_SAMPLES
    lo = max(0, math.floor(positions[0]) - 2)
    hi = min(iq.shape[-1], math.ceil(positions[-1]) + 3)
    fitted = CubicSpline(np.arange(lo, hi), iq[:, lo:hi], axis=-1)(positions)
    return combine_quadrf_channels(fitted.astype(np.complex64))


def _guard_offsets(iq, center, radius, limit):
    segment = iq[:, -65536:]
    window = np.hanning(segment.shape[-1]).astype(np.float32)
    power = np.sum(np.abs(fft.fft(segment * window, axis=-1))**2, axis=0)
    offsets = fft.fftfreq(segment.shape[-1], 1 / BASE_RATE) - PILOT_HZ
    candidates = np.flatnonzero((np.abs(offsets - center) <= radius) & (np.abs(offsets + PILOT_HZ) >= 3500))
    if not len(candidates):
        return []
    floor = max(1e-12, np.median(power[candidates]))
    found = []
    for peak in candidates[np.argsort(power[candidates])[::-1]]:
        if power[peak] < 15 * floor:
            break
        offset = float(offsets[peak])
        if all(abs(offset - prior) > 1400 for prior in found):
            found.append(offset)
        if len(found) == limit:
            break
    return found


class LiveQ250:
    """Acquire three pilot-timed GOPs, corroborate counters, then track each GOP."""
    def __init__(self, channels):
        self.buffer = np.empty((channels, 0), np.complex64)
        self.history = np.empty((channels, 0), np.complex64)
        self.next = None
        self.step = float(_GOP)
        self.cfo = 0.
        self.callsign = ""
        self.counter = 0
        self.misses = 0
        self.search_after = 4 * _GOP

    def _verified_gop(self, iq, center, step, counter, callsign):
        metric = quadrf_timing_metric(iq[:, :32768:2])
        low = max(0, center // 2 - 24)
        window = metric[low:center // 2 + 25]
        start = 2 * (low + int(np.argmax(window)))
        fitted = _gop(iq, start, step)
        beacons = decode_quadrf_beacons(fitted[None], diversity=True, counter_offset=counter)
        if any(b["counter"] == counter and b["callsign"] == callsign for b in beacons):
            timing = window.max() / max(1e-12, np.median(metric))
            return start, fitted, timing
        return None

    def _track_gop(self, window, center, step, counter, callsign, cfo):
        # The guard can drift between GOPs on independent 5.8 GHz PLLs.
        # Accept a local carrier update only with the expected counter and call.
        offsets = _guard_offsets(window, cfo, 1800, 1)
        drift = [(offset + cfo) / 2 for offset in offsets]
        for offset in dict.fromkeys((*drift, cfo)):
            shifted = _mix(window, offset, BASE_RATE)
            for corrected in (_pilot_correct(shifted, BASE_RATE), shifted):
                verified = self._verified_gop(corrected, center, step, counter, callsign)
                if verified is not None:
                    return (*verified, offset)
        return None

    def _search(self):
        data = self.buffer
        offsets = _guard_offsets(data, 0., 125_000, 2)
        # Keep older samples for recovering preceding counters, while
        # limiting the timing sweep to the most recent four GOPs.
        sweep_start = data.shape[-1] - 4 * _GOP
        for offset in dict.fromkeys((*offsets, 0.)):
            shifted = _mix(data, offset, BASE_RATE)
            candidates = (_pilot_correct(shifted, BASE_RATE), shifted) if offset in offsets else (shifted,)
            for adjusted in candidates:
                try:
                    start, rate, timing, _ = acquire_quadrf_timing(adjusted[:, sweep_start::2], 3)
                except QuadRFLockError:
                    continue
                start = 2 * start + sweep_start
                step = _GOP * rate / QUADRF_FS
                if start < -0.5 or start + 3 * step - 2 >= data.shape[-1]:
                    continue
                gops = np.stack([_gop(adjusted, start + index * step, step) for index in range(3)])
                beacons = decode_quadrf_beacons(gops, diversity=True)
                for first, second in zip(beacons, beacons[1:]):
                    a, b = int(first["gop"]), int(second["gop"])
                    count = (int(first["counter"]) - a) & MAX_FRAME_COUNTER
                    call = str(first["callsign"])
                    if call != second["callsign"] or int(second["counter"]) != ((count + b) & MAX_FRAME_COUNTER):
                        continue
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
        self.taps = signal.firwin(97, 215000, fs=rate).astype(np.float32)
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
    with QuadRF(settings.quadrf_rx_host) as radio:
        with radio.configured(RX, frequency - RX_IF, RX_RATE, settings.quadrf_rx_gain) as rate:
            offset = frequency - radio.get("Frequency", RX)
            with radio.stream(RX, (0, 1, 2, 3)) as (handle, mtu):
                def read(stop):
                    return _batch_iq(radio.receive(handle, mtu, stop))
                with _buffer_iq(read, cancel, "quadrf", 192) as blocks:
                    yield blocks, rate, offset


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
def _buffer_iq(read_blocks, cancel, label, capacity):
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
        while not cancel.is_set():
            if gap.is_set():
                gap.clear()
                yield None
            try:
                yield pending.get(timeout=0.1)
            except Empty:
                if finished.is_set():
                    if errors:
                        raise errors[0]
                    return

    worker = threading.Thread(target=capture, name=f"aetv-{label}-iq", daemon=True)
    worker.start()
    try:
        yield consume()
    finally:
        stopped.set()
        worker.join(timeout=3)
        if worker.is_alive():
            raise TimeoutError(f"{label} IQ read did not return before shutdown")


def capture_q250(settings, cancel, receive_gop, preview, health):
    channels = 4 if settings.rx_source == "quadrf" else 1
    with receive_iq(settings, cancel) as (blocks, rate, offset):
        if rate % BASE_RATE:
            raise RuntimeError(f"Unexpected Q250 hardware rate {rate:g} S/s")
        converter = _Downconverter(channels, rate, offset + settings.sdr_rx_correction_hz)
        decoder = LiveQ250(channels)
        preroll = None
        health["captured_iq_samples"] = 0
        for block in blocks:
            if block is None:
                health["source_discontinuities"] += 1
                decoder = LiveQ250(channels)
                preroll = None
                converter = _Downconverter(channels, rate, offset + settings.sdr_rx_correction_hz)
                continue
            health["captured_iq_samples"] += block.shape[-1]
            base = converter(block)
            preview.write(base[0])
            for gop in decoder.feed(base):
                if preroll is None:
                    preroll = gop.counter > MAX_FRAME_COUNTER - _PREROLL_GOPS
                if preroll:
                    if gop.counter > MAX_FRAME_COUNTER - _PREROLL_GOPS:
                        continue
                    preroll = False
                receive_gop(gop)


def make_burst(latents, callsign, level, *, preroll=False):
    pilot = np.exp(2j * np.pi * (PILOT_HZ / QUADRF_FS) * np.arange(QUADRF_GOP_SAMPLES))
    gops = []
    lead = _PREROLL_GOPS if preroll else 0
    for index, latent in enumerate([latents[0]] * lead + list(latents), start=-lead):
        iq = modulate_q250(latent)
        iq = add_quadrf_beacons(iq, diversity=True, counter_offset=index, callsign=callsign)[0]
        iq += np.asarray(0.35 * pilot, np.complex64)
        gops.append(iq)
    body = np.concatenate(gops)
    peak = max(1e-8, float(np.max(np.abs(body))))
    return np.pad(body * (level / peak), (QUADRF_FS // 16, QUADRF_FS // 4))


def _radio_iq(iq, rate, offset):
    up = signal.resample_poly(iq, round(rate / QUADRF_FS), 1)
    return _mix(up, -offset, rate)


def transmit_q250(iq, settings, cancel, progress):
    if cancel.is_set():
        return False
    frequency = round(settings.sdr_frequency_mhz * 1e6)
    if settings.tx_backend == "pluto":
        with _pluto(settings, False) as radio:
            samples = _radio_iq(iq, radio.sample_rate, frequency - radio.tx_lo)
            size = 262144
            samples = np.pad(samples, (0, (-len(samples)) % size))
            if cancel.is_set():
                return False
            radio._ctrl.find_channel("altvoltage1", True).attrs["powerdown"].value = "0"
            for offset in range(0, len(samples), size):
                if cancel.is_set():
                    return False
                block = samples[offset:offset + size] * 32767
                # The DAC consumes the most significant bits of signed 16-bit
                # I/Q. Saturate interpolation overshoot before pyadi casts.
                np.clip(block.real, -32768, 32767, out=block.real)
                np.clip(block.imag, -32768, 32767, out=block.imag)
                radio.tx(block)
                progress((offset + size) / len(samples))
            # A completed IIO push can still be queued for the DAC. Drain
            # the hardware queue with silence before powering down the LO.
            silence = np.zeros(size, np.complex64)
            for _ in range(4):
                if cancel.is_set():
                    return False
                radio.tx(silence)
            cancel.wait(size / radio.sample_rate)
            return not cancel.is_set()
    with QuadRF(settings.quadrf_tx_host) as radio:
        if radio.setting(TX, "enable") != "false":
            raise RuntimeError("QuadRF TX is already enabled")
        with radio.configured(TX, frequency - RADIO_IF, RADIO_RATE, settings.quadrf_tx_gain) as rate:
            samples = _radio_iq(iq, rate, frequency - radio.get("Frequency", TX))
            iq8 = np.stack([samples.real, samples.imag], axis=-1)
            iq8 = np.ascontiguousarray(np.rint(np.clip(iq8, -1, 1) * 100), dtype=np.int8)
            if cancel.is_set():
                return False
            with radio.stream(TX, (0,)) as (handle, mtu), ExitStack() as disable:
                disable.callback(radio.set_setting, TX, "enable", "false")
                radio.set_setting(TX, "antennas", "1")
                start = time.monotonic()
                for offset in range(0, len(iq8), 32768):
                    if cancel.is_set():
                        return False
                    if time.monotonic() - start > len(iq8) / rate + 5:
                        raise TimeoutError("QuadRF TX exceeded its duration watchdog")
                    to_send = iq8[offset:offset + 32768]
                    sent = radio.write(handle, mtu, to_send, cancel)
                    progress((offset + sent) / len(iq8))
                    # Queue enough of the pre-encoded burst on the remote side
                    # to ride out host scheduling stalls during GPU reception.
                    cancel.wait(max(0, start + (offset + sent) / rate - .75 - time.monotonic()))
                cancel.wait(max(0, start + len(iq8) / rate - time.monotonic()) + .12)
                return not cancel.is_set()
