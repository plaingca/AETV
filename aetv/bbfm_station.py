"""Half-duplex station sessions and RTL-SDR discriminator for BBFM."""

from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
import tempfile
from threading import Event, Lock, Thread
import time
from types import SimpleNamespace

import numpy as np
from scipy import signal

from . import bbfm
from .audio_io import AudioPlaybackStream, StreamResampler, _play_chunk_stream_direct
from .bbfm_cli import decode_stream, encode_stream
from .bbfm_inference import OnnxKVAE
from .bbfm_pilot_mmse import PilotMMSE, compensate_dm32_deemphasis
from .bbfm_serial import (IDLE, OPEN_RX, OPEN_RX_BYPASS, OPEN_TIMED, READ, REFUSED,
                          Cable, StatusError, buffered_tx)
from .bbfm_stream import GROUP
from .ffmpeg import ffmpeg_executable
from .qrl import keying_envelope
from .ringbuffer import RingBuffer
from .sdr import IQPreview, open_pluto, rtl_iq_to_complex, start_rtl_iq, stop_pluto_tx
from .sdr_dsp import IQDecimator, _oscillator

IQ_RATE = 1_024_000
IF_RATE = 32_000
TUNE_OFFSET = 90_000
VOICE_RATE = 48_000
PLUTO_RATE = 2_400_000
PLUTO_OFFSET = 100_000
MAX_SPEECH_SECONDS = 29
SETUP_ERRORS = {
    1: "The radio does not recognize the sample command.",
    2: "The radio rejected the sample command settings.",
    4: "The station sample command is unavailable in this firmware.",
}
SESSION_REFUSED = {
    OPEN_RX: "The DM32 refused RX. Select an idle wide FM channel.",
    OPEN_RX_BYPASS: "The DM32 refused RX filter bypass. Select an idle wide FM channel.",
    OPEN_TIMED: "The DM32 refused TX. Check wide FM simplex, the exact frequency, and lowest power.",
}


@dataclass(frozen=True)
class StationSettings:
    model_dir: str
    compute: str = "auto"
    mode: str = "kvae"
    rx_source: str = "dm32"
    port: str = ""
    frequency_hz: int = 0
    rtl_serial: str = "0"
    rtl_gain: float = 20.0
    rtl_ppm: float = 0.0
    radio_gain: int = 1
    tx_peak: int = 25000
    callsign: str = ""
    mic: int | None = None
    speaker: int | None = None
    dm32_pilot_mmse: bool = False
    tx_source: str = "dm32"
    pluto_uri: str = "ip:192.168.2.1"
    pluto_rx_gain: float = 40.
    pluto_tx_gain: float = -65.
    pluto_tx_correction: int = 0
    h3_vae_dir: str = ""
    camera_index: int = 0


class ReceiveMonitor:
    def __init__(self, settings):
        self.rf = settings.rx_source != "dm32"
        if self.rf:
            pluto = settings.rx_source == "pluto"
            lo = settings.frequency_hz - (PLUTO_OFFSET if pluto else TUNE_OFFSET)
            if not pluto:
                lo += lo * settings.rtl_ppm * 1e-6
            self.ring = IQPreview(PLUTO_RATE if pluto else IQ_RATE, settings.frequency_hz,
                                  bandwidth_hz=25_000, lo_hz=lo)
        else:
            self.ring = RingBuffer(.5, 8000)
        self.level = "RSSI —"
        self.next_read = 0.
        self.next_preview = 0.

    def iq(self, samples):
        now = time.monotonic()
        if now >= self.next_preview:
            self.next_preview = now + .07
            self.ring.write(samples)

    def measure(self, read):
        now = time.monotonic()
        if now >= self.next_read:
            self.next_read = now + .5
            self.level = read()


class FMDiscriminator:
    """Continuous discriminator with offset tuning and a 16.6 kHz IF."""
    def __init__(self, offset=TUNE_OFFSET, fullscale_hz=5000, rate=IQ_RATE):
        self.rate = rate
        self.offset = offset
        self.scale = IF_RATE * 127 / (2 * np.pi * fullscale_hz)
        self.position = 0
        self.decimator = IQDecimator(rate // IF_RATE)
        self.if_filter = signal.firwin(129, 8300, fs=IF_RATE)
        self.audio_filter = signal.firwin(97, 3650, fs=IF_RATE)
        self.if_state = np.zeros(len(self.if_filter) - 1, np.complex64)
        self.audio_state = np.zeros(len(self.audio_filter) - 1)
        self.previous = 0j
        self.if_count = 0

    def feed(self, raw):
        return self.feed_iq(rtl_iq_to_complex(np.frombuffer(raw, np.uint8)))

    def feed_iq(self, iq):
        samples = self.decimator.feed(
            iq * _oscillator(self.position, len(iq), -self.offset, self.rate))
        self.position += len(iq)
        if not samples.size:
            return b""
        samples, self.if_state = signal.lfilter(self.if_filter, [1], samples, zi=self.if_state)
        prior = np.r_[self.previous, samples[:-1]]
        self.previous = samples[-1]
        deviation = np.angle(samples * prior.conj())
        audio, self.audio_state = signal.lfilter(self.audio_filter, [1], deviation, zi=self.audio_state)
        pcm = audio[(-self.if_count) % 4::4] * self.scale
        self.if_count += len(samples)
        return np.rint(np.clip(pcm, -128, 127)).astype(np.int8).tobytes()


@contextmanager
def open_cable(name):
    import serial

    if not name:
        raise ValueError("Select the DM32 programming cable.")
    with serial.Serial(name, 115200, timeout=.65, write_timeout=.65) as port:
        try:
            yield Cable(port)
        except StatusError as exc:
            detail = SESSION_REFUSED.get(exc.operation) if exc.status == 7 else SETUP_ERRORS.get(exc.status)
            raise OSError(detail or str(exc)) from exc


def _dm32_pcm(settings, stopped, notify, *, set_bypass=lambda _: None, monitor=None):
    with open_cable(settings.port) as cable:
        def samples():
            for chunk in cable.receive(float("inf"), stopped=stopped):
                if monitor is not None:
                    monitor.measure(cable.rssi_label)
                yield chunk

        if not cable.flat_rx_supported():
            raise OSError("This firmware does not advertise discriminator RX. Install the station's RadioFoundry build.")
        bypass = cable.rx_bypass_supported()
        if stopped():
            return
        if not bypass:
            if settings.frequency_hz:
                cable.tune(settings.frequency_hz)
            with cable.session(gain=settings.radio_gain, wait=3):
                set_bypass(False)
                notify("Listening on DM32 discriminator · Legacy RX")
                yield from samples()
            return

        reopening = False
        retried_open = False
        while not stopped():
            try:
                if settings.frequency_hz:
                    cable.tune(settings.frequency_hz)
                with cable.rx_bypass_session(gain=settings.radio_gain):
                    set_bypass(True)
                    notify("Listening on DM32 discriminator · BK4819 filter bypass active")
                    try:
                        yield from samples()
                    except StatusError as exc:
                        # A radio-side retune or mode change closes the session.
                        if (exc.operation != READ or exc.status != REFUSED
                                or cable.status()[0] != IDLE):
                            raise
            except StatusError as exc:
                if (exc.operation != OPEN_RX_BYPASS or exc.status != REFUSED
                        or (retried_open and not reopening)):
                    raise
                # A timed TX STOP is acknowledged before the radio task
                # releases the stream. Try once more on initial entry.
                retried_open = True
                time.sleep(.2)
                continue
            if not stopped():
                reopening = True
                notify("DM32 RX interrupted · Waiting for idle wide FM to reacquire")
                yield None


def _rtl_pcm(settings, stopped, notify, monitor=None):
    delivered = False
    try:
        for chunk in _rtl_stream(settings, stopped, notify, synchronous=False, monitor=monitor):
            delivered = True
            yield chunk
    except _RTLStall:
        if not stopped():
            notify("RTL-SDR USB transfer stalled. Trying synchronous reads…")
            if delivered:
                yield None
            yield from _rtl_stream(settings, stopped, notify, synchronous=True, monitor=monitor)


class _RTLStall(OSError):
    pass


def _rtl_stream(settings, stopped, notify, *, synchronous, monitor=None):
    config = SimpleNamespace(rtl_serial=settings.rtl_serial, rtl_rx_gain=settings.rtl_gain)
    tune_hz = settings.frequency_hz - TUNE_OFFSET
    detector = FMDiscriminator(TUNE_OFFSET - tune_hz * settings.rtl_ppm * 1e-6)
    with start_rtl_iq(config, tune_hz, IQ_RATE, synchronous=synchronous) as process:
        last = time.monotonic()
        stalled = Event()
        finished = Event()
        usb_error = Event()

        def watch():
            while not finished.wait(.1):
                if stopped():
                    process.kill()
                    return
                if time.monotonic() - last >= 4:
                    stalled.set()
                    process.kill()
                    return

        def logs():
            for msg in iter(process.stderr.readline, b""):
                text = msg.decode(errors="replace").strip()
                if "usbfs buffer size" in text or "Failed to submit transfer" in text:
                    usb_error.set()
                if text and any(word in text.lower() for word in ("error", "failed", "usb_claim")):
                    notify(text)

        watchdog = Thread(target=watch, name="bbfm-rtl-watchdog", daemon=True)
        log_reader = Thread(target=logs, name="bbfm-rtl-log", daemon=True)
        watchdog.start()
        log_reader.start()
        announced = False
        try:
            while not stopped():
                data = process.stdout.read(65536)
                if not data:
                    if stopped():
                        return
                    log_reader.join(timeout=.1)
                    if not synchronous and (usb_error.is_set() or stalled.is_set()):
                        raise _RTLStall()
                    raise OSError("RTL-SDR stopped streaming. Check the device, driver, and whether another app owns it.")
                if len(data) % 2:
                    raise OSError("RTL-SDR returned an incomplete I/Q sample.")
                last = time.monotonic()
                if not announced:
                    detail = " · Synchronous USB" if synchronous else ""
                    notify(f"Listening on {settings.frequency_hz / 1e6:.6f} MHz · RTL-SDR {settings.rtl_serial}{detail}")
                    announced = True
                iq = rtl_iq_to_complex(np.frombuffer(data, np.uint8))
                if monitor is not None:
                    monitor.iq(iq)
                    monitor.measure(lambda: f"RTL input {10*np.log10(max(np.mean(abs(iq)**2), 1e-12)):.1f} dBFS")
                yield detector.feed_iq(iq)
        finally:
            finished.set()
            if process.poll() is None:
                process.kill()
            watchdog.join()
            process.wait()
            log_reader.join()


def _pluto_pcm(settings, stopped, notify, monitor):
    radio = open_pluto(settings.pluto_uri)
    detector = FMDiscriminator(PLUTO_OFFSET, rate=PLUTO_RATE)
    try:
        radio.sample_rate = PLUTO_RATE
        radio.rx_lo = settings.frequency_hz - PLUTO_OFFSET
        radio.rx_rf_bandwidth = 600_000
        radio.gain_control_mode_chan0 = "manual"
        radio.rx_hardwaregain_chan0 = settings.pluto_rx_gain
        radio.rx_buffer_size = 120_000
        rssi = radio._ctrl.find_channel("voltage0", False).attrs.get("rssi")
        notify(f"Listening on {settings.frequency_hz / 1e6:.6f} MHz · Pluto")
        while not stopped():
            iq = np.asarray(radio.rx(), dtype=np.complex64) / 2048
            if monitor is not None:
                monitor.iq(iq)
                monitor.measure(lambda: f"Pluto RSSI {rssi.value}" if rssi else "RSSI unavailable")
            yield detector.feed_iq(iq)
    finally:
        radio.rx_destroy_buffer()


def _pluto_tx(chunks, settings, aborted, notify):
    """Stream narrowband FM with continuous phase and fixed-size, noncyclic DMA buffers."""
    radio = open_pluto(settings.pluto_uri)
    block = 800  # 100 ms of 8 kHz discriminator PCM
    interpolate = StreamResampler(PLUTO_RATE // 8000, 1)
    phase = 0.
    count = 0
    pending = bytearray()
    zeros = np.zeros(block * PLUTO_RATE // 8000, np.complex64)
    power = radio._ctrl.find_channel("altvoltage1", True).attrs["powerdown"]

    def send(pcm):
        nonlocal phase
        audio = interpolate(np.frombuffer(pcm, np.int8).astype(np.float32) / 128)
        steps = (2 * np.pi / PLUTO_RATE) * (PLUTO_OFFSET + 2600 * np.clip(audio, -1, 1))
        angles = phase + np.cumsum(steps)
        phase = angles[-1] % (2 * np.pi)
        radio.tx((8192 * np.exp(1j * angles)).astype(np.complex64))

    try:
        power.value = "1"
        radio.tx_hardwaregain_chan0 = -89.75
        radio.sample_rate = PLUTO_RATE
        radio.tx_lo = settings.frequency_hz + settings.pluto_tx_correction - PLUTO_OFFSET
        radio.tx_rf_bandwidth = 600_000
        radio.tx_cyclic_buffer = False
        radio.disable_dds()
        radio.tx(zeros)
        # Seed the FIR history so every write has exactly one DMA block.
        interpolate(np.zeros(interpolate.pad))
        for chunk in chunks:
            if aborted():
                return count
            pending.extend(chunk)
            while len(pending) >= block:
                if aborted():
                    return count
                if not count:
                    radio.tx_hardwaregain_chan0 = settings.pluto_tx_gain
                    power.value = "0"
                    notify("Transmitting on Pluto")
                send(bytes(pending[:block]))
                del pending[:block]
                count += block
        if not aborted() and (count or pending):
            if not count:
                radio.tx_hardwaregain_chan0 = settings.pluto_tx_gain
                power.value = "0"
                notify("Transmitting on Pluto")
            count += len(pending)
            # Flush the FIR tail as well as the final partial PCM block.
            pending.extend(bytes(interpolate.pad))
            pending.extend(bytes(-len(pending) % block))
            for start in range(0, len(pending), block):
                if aborted():
                    return count
                send(bytes(pending[start:start + block]))
            for _ in range(4):
                if aborted():
                    break
                radio.tx(zeros)
        return count
    finally:
        stop_pluto_tx(radio)


@contextmanager
def queued_pcm(source, stopped, notify, *, blocks=8, check_cleanup=False):
    """Keep cable reads and IQ ingestion independent of model inference."""
    queue = Queue(maxsize=blocks)
    finished, local_stop = Event(), Event()
    failure = []

    def cancelled():
        return local_stop.is_set() or stopped()

    def produce():
        try:
            with closing(source(cancelled)) as chunks:
                for chunk in chunks:
                    if cancelled():
                        break
                    try:
                        queue.put_nowait(chunk)
                    except Full:
                        while True:
                            try:
                                queue.get_nowait()
                            except Empty:
                                break
                        queue.put_nowait(None)
                        queue.put_nowait(chunk)
                        notify("RX processing fell behind. Reacquiring.")
        except Exception as exc:
            failure.append(exc)
        finally:
            finished.set()

    def consume():
        while not cancelled():
            try:
                yield queue.get(timeout=.08)
            except Empty:
                if finished.is_set():
                    if failure:
                        raise failure[0]
                    return

    thread = Thread(target=produce, name="bbfm-capture", daemon=True)
    thread.start()
    try:
        yield consume()
    finally:
        local_stop.set()
        thread.join()
    # Preserve cable teardown errors even when a PTT request stopped the
    # consumer before the producer finished restoring the receive route.
    if check_cleanup and failure:
        raise failure[0]


def _microphone(settings, stopped, max_seconds):
    import sounddevice as sd

    maximum = int(max_seconds * VOICE_RATE)
    with sd.InputStream(device=settings.mic, samplerate=VOICE_RATE, channels=1, dtype="float32") as mic:
        while maximum and not stopped():
            audio, overflow = mic.read(min(2400, maximum))
            if overflow:
                raise OSError("The microphone stream overran.")
            maximum -= len(audio)
            yield audio[:, 0]


def _id_pcm(call):
    envelope = keying_envelope(call.upper(), 8000, 23)
    tone = np.sin(2 * np.pi * 750 / 8000 * np.arange(len(envelope)))
    return np.rint(envelope * tone * 42).astype(np.int8).tobytes() + bytes(800)


def _over_budget(callsign):
    station_id = _id_pcm(callsign) if callsign else b""
    seconds = min(MAX_SPEECH_SECONDS, 38 - 2 * len(station_id) / 8000)
    if seconds < 5:
        raise ValueError("Use a shorter call sign for automatic Morse identification.")
    return station_id, seconds


class KeyerMediaError(ValueError):
    """The selected local file could not be prepared for transmission."""


def _decode_keyer_file(path, pcm, aborted):
    """Validate the entire audio track before opening the transmitter."""
    if not path.is_file():
        raise KeyerMediaError(f"File unavailable: {path}")
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(
            [ffmpeg_executable(), "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
             "-i", str(path.resolve()), "-map", "0:a:0", "-vn", "-af", "aresample=rematrix_maxval=1",
             "-ac", "1", "-ar", str(VOICE_RATE),
             "-f", "f32le", "pipe:1"], stdout=pcm, stderr=errors,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as decoder:
            try:
                while not aborted():
                    try:
                        decoder.wait(timeout=.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if decoder.poll() is None:
                    decoder.kill()
                    decoder.wait()
            if aborted():
                return 0
            if decoder.returncode:
                errors.seek(0)
                detail = errors.read(2048).decode(errors="replace").strip()
                raise KeyerMediaError(f"Cannot read an audio track from {path.name}. {detail}".rstrip())
    size = pcm.seek(0, 2)
    pcm.seek(0)
    if not size:
        raise KeyerMediaError(f"The audio track in {path.name} is empty.")
    return size // 4


def _file_samples(pcm, count, aborted):
    while count and not aborted():
        audio = np.frombuffer(pcm.read(min(count, 9600) * 4), dtype="<f4")
        if not len(audio):
            raise KeyerMediaError("The prepared audio ended early.")
        count -= len(audio)
        yield audio


class Station:
    def __init__(self):
        self._models = {}
        self._model_lock = Lock()
        self.monitor = None

    def _mode(self, settings, encode):
        with self._model_lock:
            return self._load_mode(settings, encode)

    def _load_mode(self, settings, encode):
        # Only active models are cached so switching runtime or bundle frees device resources.
        model_key = str(Path(settings.model_dir).resolve()) if settings.model_dir else ""
        key = (settings.mode, model_key, settings.compute, settings.h3_vae_dir)
        if key not in self._models:
            self._models = {key: {}}
        models = self._models[key]
        if encode not in models:
            if settings.mode == "rade":
                from .bbfm_rade import RadeMode
                models[encode] = RadeMode(settings.model_dir, encode=encode)
            elif settings.mode == "h3video":
                from .bbfm_video import load_video_codec
                codec = load_video_codec(
                    checkpoint=settings.model_dir or None,
                    vae_dir=settings.h3_vae_dir or None,
                    device=settings.compute,
                    encode=encode,
                )
                if getattr(codec, "encode_mode", None) is None:
                    models[True] = models[False] = codec
                else:
                    models[encode] = codec
            else:
                models[encode] = OnnxKVAE(settings.model_dir, settings.compute, encode=encode)
        return models[encode]

    def test(self, settings):
        self._mode(settings, True)
        mode = self._mode(settings, False)
        return mode.provider

    def _receive(self, settings, mode, chunks, report, *, bypass=False, on_burst_end=None, on_frame=None):
        if settings.mode == "rade":
            yield from mode.receive(chunks, report, on_burst_end=on_burst_end,
                                    pcm_tracking=settings.rx_source == "dm32")
        elif settings.mode == "h3video":
            from .bbfm_video import VideoReceiver, decode_video_stream

            mmse = settings.rx_source == "dm32" and settings.dm32_pilot_mmse and not bypass
            receiver = VideoReceiver(mode="edge", pilot_mmse=mmse, min_blocks=2)

            def tracked():
                last = 0.
                for chunk in chunks:
                    now = time.monotonic()
                    if now - last > .25:
                        stats = receiver.stats
                        report(
                            f"{stats.frames} frames   ·   {stats.erased} erased   ·   "
                            f"{receiver.assembler.gops_emitted} GOPs   ·   {stats.cable_gaps} gaps"
                        )
                        last = now
                    yield chunk

            for gop in decode_video_stream(mode, tracked(), receiver, on_burst_end=on_burst_end):
                if on_frame is not None:
                    on_frame(gop)
                yield gop
        else:
            mode.reset()
            mmse = settings.rx_source == "dm32" and settings.dm32_pilot_mmse and not bypass
            if mmse:
                chunks = compensate_dm32_deemphasis(chunks)
            receiver = bbfm.PassbandReceiver(protection=bbfm.SPECTRAL_TIGHT_PROTECTION,
                                             pilot_equalizer=PilotMMSE() if mmse else None)

            def tracked():
                last = 0.
                for chunk in chunks:
                    now = time.monotonic()
                    if now - last > .25:
                        stats = receiver.stats
                        report(f"{stats.frames} frames   ·   {stats.erased} erased   ·   {stats.cable_gaps} gaps")
                        last = now
                    yield chunk

            yield from decode_stream(mode, tracked(), receiver, voice_eq=True, on_burst_end=on_burst_end)

    def listen(self, settings, stopped, notify, report, *, pcm=None, playback=None, on_frame=None):
        mode = self._mode(settings, False)
        notify(f"Receiver ready · {mode.provider}")
        if pcm is not None:
            yield from self._receive(settings, mode, pcm, report, on_frame=on_frame)
            return
        dm32 = settings.rx_source == "dm32"
        if settings.rx_source == "rtl" and settings.frequency_hz < 24_000_000:
            raise ValueError("Enter a valid receive frequency in MHz.")
        bypass = False

        def set_bypass(active):
            nonlocal bypass
            bypass = active

        def source(done):
            if dm32:
                return _dm32_pcm(settings, done, notify, set_bypass=set_bypass, monitor=self.monitor)
            if settings.rx_source == "pluto":
                return _pluto_pcm(settings, done, notify, self.monitor)
            return _rtl_pcm(settings, done, notify, self.monitor)

        if settings.mode == "h3video":
            with queued_pcm(source, stopped, notify, blocks=8 if dm32 else 24,
                            check_cleanup=dm32) as chunks:
                if dm32:
                    try:
                        first = next(chunks)
                    except StopIteration:
                        return
                    chunks = chain((first,), chunks)

                def monitored():
                    for chunk in chunks:
                        if self.monitor is not None and not self.monitor.rf and chunk:
                            self.monitor.ring.write(np.frombuffer(chunk, np.int8).astype(np.float32) / 128)
                        yield chunk

                for gop in self._receive(settings, mode, monitored(), report, bypass=bypass,
                                         on_frame=on_frame):
                    if stopped():
                        break
                    yield gop
            return

        # A speaker may block for several device periods. Leave cable reads
        # and decode paced by the radio and keep playback on its own clock.
        underflows = 0

        def device_underflow():
            nonlocal underflows
            underflows += 1

        out = AudioPlaybackStream(VOICE_RATE, settings.speaker, startup_buffer_s=.2, rebuffer_on_gap=True,
                                  player=partial(_play_chunk_stream_direct, on_underflow=device_underflow))

        def report_audio(text):
            health = out.health
            report(f"{text}   ·   Speaker: {health['starvations']} starved, "
                   f"{health['dropped_blocks']} dropped, {underflows} device underruns")
        try:
            with queued_pcm(source, stopped, notify, blocks=8 if dm32 else 24,
                            check_cleanup=dm32) as chunks:
                if dm32:
                    # The producer sets the confirmed route before queuing
                    # PCM, so decoder setup can use it after the first read.
                    try:
                        first = next(chunks)
                    except StopIteration:
                        return
                    chunks = chain((first,), chunks)

                def checked():
                    for chunk in chunks:
                        out.check()
                        if self.monitor is not None and not self.monitor.rf and chunk:
                            self.monitor.ring.write(np.frombuffer(chunk, np.int8).astype(np.float32) / 128)
                        yield chunk

                for audio in self._receive(settings, mode, checked(), report_audio, bypass=bypass,
                                           on_burst_end=out.end_burst):
                    if stopped():
                        break
                    if not out.write(audio):
                        notify("Speaker playback fell behind. Some audio was skipped.")
                    if playback is not None:
                        playback(audio)
        finally:
            out.close(drain=not stopped())

    def _transmit_video_file(self, settings, path, aborted, notify, *, on_frame=None):
        from itertools import islice
        from .bbfm_video import iter_video_file_gops

        if not path.is_file():
            raise KeyerMediaError(f"File unavailable: {path}")
        _, seconds = _over_budget(settings.callsign)
        notify(f"Reading video · {path.name}")
        try:
            gops_list = list(iter_video_file_gops(path, stopped=aborted))
        except (OSError, RuntimeError, ValueError) as exc:
            raise KeyerMediaError(f"Could not prepare {path.name}. {exc}") from exc
        if aborted() or not gops_list:
            return 0
        limit = len(gops_list) if settings.tx_source == "pluto" else max(1, int(seconds))
        overs = (len(gops_list) + limit - 1) // limit
        sent = 0
        gops_iter = iter(gops_list)
        for index in range(overs):
            if aborted():
                break
            batch = list(islice(gops_iter, limit))

            def report(message):
                progress = f" · {index + 1}/{overs}" if overs > 1 else ""
                notify(f"{message} · {path.name}{progress}")

            sent += self.transmit(
                settings, lambda: False, aborted, report, gops=batch, on_frame=on_frame
            )
        return sent

    def transmit_file(self, settings, path, aborted, notify, *, on_frame=None):
        if aborted():
            return 0
        path = Path(path)
        if settings.mode == "h3video":
            return self._transmit_video_file(settings, path, aborted, notify, on_frame=on_frame)
        _, seconds = _over_budget(settings.callsign)
        limit = int(seconds * VOICE_RATE)
        if settings.mode == "kvae":
            limit -= limit % GROUP
        notify(f"Reading audio · {path.name}")
        sent = 0
        with tempfile.TemporaryFile() as pcm:
            try:
                samples = _decode_keyer_file(path, pcm, aborted)
            except (OSError, RuntimeError) as exc:
                raise KeyerMediaError(f"Could not prepare {path.name}. {exc}") from exc
            if not samples:
                return 0
            if settings.tx_source == "pluto":
                limit = samples
            overs = (samples + limit - 1) // limit
            for index in range(overs):
                if aborted():
                    break
                blocks = _file_samples(pcm, min(limit, samples - index * limit), aborted)

                def report(message):
                    progress = f" · {index + 1}/{overs}" if overs > 1 else ""
                    notify(f"{message} · {path.name}{progress}")

                sent += self.transmit(settings, lambda: False, aborted, report, speech=blocks)
        return sent

    def transmit(self, settings, released, aborted, notify, *, speech=None, gops=None, on_frame=None):
        maximum = 6_000_000_000 if settings.tx_source == "pluto" else 1_000_000_000
        if not 0 < settings.frequency_hz <= maximum:
            raise ValueError("Enter the exact wide FM simplex frequency in MHz.")
        station_id, max_seconds = _over_budget(settings.callsign)
        pluto = settings.tx_source == "pluto"
        with (nullcontext() if pluto else open_cable(settings.port)) as cable:
            if cable is not None and not cable.tx_ram_supported():
                raise OSError("Install the RadioFoundry BBFM TX RAM firmware before transmitting.")
            if aborted() or released():
                return 0
            if cable is not None:
                cable.tune(settings.frequency_hz, transmit=True)
            mode = self._mode(settings, True)
            if aborted() or released():
                return 0
            if settings.mode == "h3video":
                from .bbfm_video import encode_video_stream, iter_camera_gops

                source_name = "camera" if gops is None else "video"
                notify(f"Buffering {source_name} · {mode.provider}")
                if gops is None:
                    gops = iter_camera_gops(
                        settings.camera_index,
                        max_seconds=None if pluto else max_seconds,
                        stopped=lambda: released() or aborted(),
                        on_frame=on_frame,
                    )
                    preview = gops
                else:
                    def _previewed(items):
                        for item in items:
                            if on_frame is not None:
                                on_frame(item)
                            yield item

                    preview = _previewed(gops)

                def wire():
                    source = iter(preview)
                    try:
                        first = next(source, None)
                        if first is None or aborted():
                            return
                        if station_id:
                            yield station_id
                        yield from encode_video_stream(mode, chain((first,), source), drive=0.90)
                        if station_id:
                            yield station_id
                    finally:
                        close = getattr(source, "close", None)
                        if close is not None:
                            close()
            else:
                source_name = "microphone" if speech is None else "audio"
                notify(f"Buffering {source_name} · {mode.provider}")
                if speech is None:
                    speech = _microphone(settings, lambda: released() or aborted(), max_seconds)

                def wire():
                    source = iter(speech)
                    try:
                        first = next(source, None)
                        if first is None or aborted():
                            return
                        if station_id:
                            yield station_id
                        chunks = chain((first,), source)
                        if settings.mode == "rade":
                            yield from mode.transmit(chunks)
                        else:
                            yield from encode_stream(mode, chunks, drive=.90, protection=bbfm.SPECTRAL_TIGHT_PROTECTION)
                        if station_id:
                            yield station_id
                    finally:
                        close = getattr(source, "close", None)
                        if close is not None:
                            close()

            with buffered_tx(wire()) as queue:
                first = next(queue, None)
                if first is None or aborted():
                    return 0
                if pluto:
                    return _pluto_tx(chain((first,), queue), settings, aborted, notify)
                with cable.session(tx_peak=settings.tx_peak, auto_hz=settings.frequency_hz, duration_ms=40000, wait=3):
                    notify("Transmitting on DM32")
                    return cable.send(chain((first,), queue), stopped=aborted)
