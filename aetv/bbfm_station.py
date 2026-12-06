"""Half-duplex station sessions and RTL-SDR discriminator for BBFM."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
from threading import Event, Thread
import time
from types import SimpleNamespace

import numpy as np
from scipy import signal

from . import bbfm
from .bbfm_cli import decode_stream, encode_stream
from .bbfm_inference import OnnxKVAE
from .bbfm_serial import Cable, StatusError, buffered_tx
from .qrl import keying_envelope
from .sdr import rtl_iq_to_complex, start_rtl_iq
from .sdr_dsp import IQDecimator, _oscillator

IQ_RATE = 1_024_000
IF_RATE = 32_000
TUNE_OFFSET = 90_000
VOICE_RATE = 48_000
MAX_SPEECH_SECONDS = 29
SETUP_ERRORS = {
    1: "The radio does not recognize the sample command.",
    2: "The radio does not support this sample command.",
    4: "The radio refused the session. Check wide FM simplex, matching frequency and lowest power for TX.",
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


class FMDiscriminator:
    """Continuous discriminator with offset tuning and a 16.6 kHz IF."""
    def __init__(self, offset=TUNE_OFFSET, fullscale_hz=5000):
        self.offset = offset
        self.scale = IF_RATE * 127 / (2 * np.pi * fullscale_hz)
        self.position = 0
        self.decimator = IQDecimator(IQ_RATE // IF_RATE)
        self.if_filter = signal.firwin(129, 8300, fs=IF_RATE)
        self.audio_filter = signal.firwin(97, 3650, fs=IF_RATE)
        self.if_state = np.zeros(len(self.if_filter) - 1, np.complex64)
        self.audio_state = np.zeros(len(self.audio_filter) - 1)
        self.previous = 0j
        self.if_count = 0

    def feed(self, raw):
        iq = rtl_iq_to_complex(np.frombuffer(raw, np.uint8))
        samples = self.decimator.feed(
            iq * _oscillator(self.position, len(iq), -self.offset, IQ_RATE))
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
            raise OSError(SETUP_ERRORS.get(exc.status, str(exc))) from exc


def _dm32_pcm(settings, stopped, notify):
    with open_cable(settings.port) as cable:
        if not cable.flat_rx_supported():
            raise OSError("This firmware does not advertise discriminator RX. Install the station's RadioFoundry build.")
        with cable.session(gain=settings.radio_gain, wait=3):
            notify("Listening on DM32 discriminator")
            yield from cable.receive(float("inf"), stopped=stopped)


def _rtl_pcm(settings, stopped, notify):
    config = SimpleNamespace(rtl_serial=settings.rtl_serial, rtl_rx_gain=settings.rtl_gain)
    tune_hz = settings.frequency_hz - TUNE_OFFSET
    detector = FMDiscriminator(TUNE_OFFSET - tune_hz * settings.rtl_ppm * 1e-6)
    with start_rtl_iq(config, tune_hz, IQ_RATE) as process:
        last = time.monotonic()
        finished = Event()

        def watch():
            while not finished.wait(.1):
                if stopped() or time.monotonic() - last >= 4:
                    process.kill()
                    return

        def logs():
            for msg in iter(process.stderr.readline, b""):
                text = msg.decode(errors="replace").strip()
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
                    raise OSError("RTL-SDR stopped streaming. Check the device, driver, and whether another app owns it.")
                if len(data) % 2:
                    raise OSError("RTL-SDR returned an incomplete I/Q sample.")
                last = time.monotonic()
                if not announced:
                    notify(f"Listening on {settings.frequency_hz / 1e6:.6f} MHz · RTL-SDR {settings.rtl_serial}")
                    announced = True
                yield detector.feed(data)
        finally:
            finished.set()
            if process.poll() is None:
                process.kill()
            watchdog.join()
            process.wait()
            log_reader.join()


@contextmanager
def queued_pcm(source, stopped, notify):
    """Keep cable reads and IQ ingestion independent of model inference."""
    queue = Queue(maxsize=8)
    finished, local_stop = Event(), Event()
    failure = []

    def cancelled():
        return local_stop.is_set() or stopped()

    def produce():
        try:
            for chunk in source(cancelled):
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


class Station:
    def __init__(self):
        self._models = {}

    def _mode(self, settings, encode):
        # Only active models are cached so switching runtime or bundle frees device resources.
        key = (settings.mode, str(Path(settings.model_dir).resolve()), settings.compute)
        if key not in self._models:
            self._models = {key: {}}
        models = self._models[key]
        if encode not in models:
            if settings.mode == "rade":
                from .bbfm_rade import RadeMode
                models[encode] = RadeMode(settings.model_dir, encode=encode)
            else:
                models[encode] = OnnxKVAE(settings.model_dir, settings.compute, encode=encode)
        return models[encode]

    def test(self, settings):
        self._mode(settings, True)
        mode = self._mode(settings, False)
        return mode.provider

    def _receive(self, settings, mode, chunks, report):
        if settings.mode == "rade":
            yield from mode.receive(chunks, report)
        else:
            mode.reset()
            receiver = bbfm.PassbandReceiver(protection=bbfm.SPECTRAL_TIGHT_PROTECTION)

            def tracked():
                last = 0.
                for chunk in chunks:
                    now = time.monotonic()
                    if now - last > .25:
                        stats = receiver.stats
                        report(f"{stats.frames} frames   ·   {stats.erased} erased   ·   {stats.cable_gaps} gaps")
                        last = now
                    yield chunk

            yield from decode_stream(mode, tracked(), receiver, voice_eq=True)

    def listen(self, settings, stopped, notify, report, *, pcm=None, playback=None):
        import sounddevice as sd

        mode = self._mode(settings, False)
        notify(f"Receiver ready · {mode.provider}")
        if pcm is not None:
            yield from self._receive(settings, mode, pcm, report)
            return
        source = _dm32_pcm if settings.rx_source == "dm32" else _rtl_pcm
        if settings.rx_source == "rtl" and settings.frequency_hz < 24_000_000:
            raise ValueError("Enter a valid receive frequency in MHz.")
        with sd.OutputStream(device=settings.speaker, samplerate=VOICE_RATE, channels=1,
                             dtype="float32", latency="high") as out:
            with queued_pcm(lambda done: source(settings, done, notify), stopped, notify) as chunks:
                for audio in self._receive(settings, mode, chunks, report):
                    if stopped():
                        break
                    out.write(np.ascontiguousarray(audio, np.float32)[:, None])
                    if playback is not None:
                        playback(audio)

    def transmit(self, settings, released, aborted, notify, *, speech=None):
        if not 0 < settings.frequency_hz <= 1_000_000_000:
            raise ValueError("Enter the exact wide FM simplex frequency in MHz.")
        mode = self._mode(settings, True)
        if aborted():
            return 0
        notify(f"Buffering microphone · {mode.provider}")
        station_id = _id_pcm(settings.callsign) if settings.callsign else b""
        max_seconds = min(MAX_SPEECH_SECONDS, 38 - 2 * len(station_id) / 8000)
        if max_seconds < 5:
            raise ValueError("Use a shorter call sign for automatic Morse identification.")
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
            with open_cable(settings.port) as cable:
                if not cable.tx_ram_supported():
                    raise OSError("Install the RadioFoundry BBFM TX RAM firmware before transmitting.")
                with cable.session(tx_peak=settings.tx_peak, auto_hz=settings.frequency_hz, duration_ms=40000, wait=3):
                    notify("Transmitting on DM32")
                    return cable.send(chain((first,), queue), stopped=aborted)
