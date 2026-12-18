"""Ham-station TX/RX engines: encode, key, play, unkey; capture, demodulate, decode.

The one transmit rule: PTT always comes back down. A cancelled send, an
exception, or a wedged audio callback must unkey. The keyed region is
wrapped in try/finally, and a watchdog thread drops PTT if the
transmission overruns its known duration.
"""

from __future__ import annotations

import json
import threading
import time
import queue
import re
import wave
from dataclasses import dataclass
from collections import deque
from enum import Enum
from itertools import count
from pathlib import Path

import numpy as np

from .audio_io import (
    AudioPlaybackStream,
    StreamResampler,
    iq_chunk_stream,
    open_input_stream,
    play_cancellable,
    play_chunk_stream,
    resample_audio,
    resample_ratio,
)
from .analog_av import (
    AC16CompositeSeparator,
    ProgramAudio,
    composite_profile,
    waveform_sample_rate,
    NATIVE_AETV_FS,
    StreamingCompositeSeparator,
    mix_composite_chunk,
)
from .cat import CatConfig, NullPtt, open_ptt
from .av_playout import PairedAVPlayout
from .codec import AETVCodec, resolve_checkpoint
from .clip_cache import prepared_clip_path, load_prepared_clip, save_prepared_clip
from .config import AETV_MODES, AETVModeSpec
from .kiwi import KiwiCapture, USB_MAX_PASSBAND_HZ
from .flex import FlexVitaSession
from .hfchannel import CHANNEL_PROFILES, StreamingChannelEmulator
from .hf_video import HFVideoReceiver, modulate_hf_video_chunks
from .modem import (
    StreamingDemodulator,
    modulate_continuous_chunks,
    modulate_gop_chunks,
    modulate_gop_stream,
)
from .qrl import qrl_band, qrl_message, qrl_offsets, qrl_waveform
from .ringbuffer import RingBuffer
from .recording import BufferedWriter
from .settings import StationSettings
from .source import (
    PreparedClip,
    ScreenCaptureSpec,
    collect_gops,
    iter_screen_capture,
    iter_video_file,
    iter_webcam,
    read_video_audio,
    write_mp4,
)
from .sync import SyncError

WATCHDOG_MARGIN_S = 15.0


def _debug_prefix(settings: StationSettings, label: str) -> Path:
    folder = settings.receive_path() / "debug"
    folder.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    millis = (time.time_ns() // 1_000_000) % 1000
    return folder / f"{stamp}-{millis:03d}_{safe}"


class _PcmWaveRecorder:
    """Incrementally save float audio without retaining a transmission in RAM."""

    def __init__(self, path: Path, rate: int, channels: int = 1):
        self.path = Path(path)
        self.rate = int(rate)
        self.channels = int(channels)
        self.samples = 0
        self._wave = wave.open(str(self.path), "wb")
        self._wave.setnchannels(self.channels)
        self._wave.setsampwidth(2)
        self._wave.setframerate(self.rate)
        self._writer = BufferedWriter(self._wave.writeframesraw, self._wave.close)
        self.health = self._writer.health

    def write(self, values: np.ndarray) -> None:
        array = np.asarray(values)
        if self.channels == 1:
            array = array.reshape(-1)
        else:
            array = array.reshape(-1, self.channels)
        pcm = np.rint(np.clip(array, -1.0, 1.0) * 32767.0).astype("<i2")
        if self._writer.write(pcm.tobytes()):
            self.samples += len(array)

    def close(self) -> None:
        self._writer.close()


class _LiveMicrophoneBuffer:
    """Bounded, blocking sample FIFO fed by the persistent input callback."""

    def __init__(self, rate: int, seconds: float = 4.0):
        self._limit = max(1, int(round(rate * seconds)))
        self._samples = np.zeros(0, dtype=np.float32)
        self._condition = threading.Condition()

    def write(self, values: np.ndarray) -> None:
        samples = np.asarray(values, dtype=np.float32).reshape(-1)
        if not samples.size:
            return
        with self._condition:
            self._samples = np.concatenate((self._samples, samples))
            if len(self._samples) > self._limit:
                self._samples = self._samples[-self._limit :]
            self._condition.notify_all()

    def read(
        self, count: int, should_stop=None, timeout_s: float = 1.25
    ) -> np.ndarray:
        """Return one block, padding if a failed device stops producing."""
        count = max(0, int(count))
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while len(self._samples) < count:
                if should_stop is not None and should_stop():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(min(0.05, remaining))
            take = min(count, len(self._samples))
            result = self._samples[:take].copy()
            self._samples = self._samples[take:]
        if take < count:
            result = np.pad(result, (0, count - take))
        return result


class _PrefetchedFrames:
    """Keep a clocked live source capturing while the neural encoder runs."""

    def __init__(self, source, capacity: int, should_stop=None):
        self._source = iter(source)
        self._queue: queue.Queue = queue.Queue(maxsize=max(2, int(capacity)))
        self._stop = threading.Event()
        self._should_stop = should_stop or (lambda: False)
        self._sentinel = object()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="aetv-screen-buffer",
        )
        self._thread.start()

    def _offer(self, item) -> None:
        while not self._stop.is_set():
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                # A screen source must remain live while another source is
                # selected or the encoder is busy. Drop its oldest picture.
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

    def _run(self) -> None:
        try:
            for frame in self._source:
                if self._stop.is_set() or self._should_stop():
                    break
                self._offer(frame)
        except Exception as error:
            self._offer(error)
        finally:
            self._offer(self._sentinel)

    def __iter__(self):
        return self

    def __next__(self):
        while not self._stop.is_set() and not self._should_stop():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                if not self._thread.is_alive():
                    raise StopIteration
                continue
            if item is self._sentinel:
                raise StopIteration
            if isinstance(item, Exception):
                raise item
            return item
        raise StopIteration

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


class _RecordingSink:
    """Tee live mono samples into the receiver ring and a debug WAV."""

    def __init__(self, ring: RingBuffer, recorder: _PcmWaveRecorder):
        self.ring = ring
        self.recorder = recorder

    def write(self, values: np.ndarray) -> None:
        self.recorder.write(values)
        self.ring.write(values)


class _JsonlRecorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._file = self.path.open("wb")

        def write(data):
            self._file.write(data)
            self._file.flush()

        self._writer = BufferedWriter(write, self._file.close, max_bytes=1024 * 1024)
        self.health = self._writer.health

    def write(self, event: dict) -> None:
        self._writer.write((json.dumps(event, allow_nan=True, sort_keys=True) + "\n").encode("utf-8"))

    def close(self) -> None:
        self._writer.close()


class _KiwiIqRecorder:
    def __init__(self, prefix: Path, metadata: dict):
        self.prefix = Path(prefix)
        self.metadata = dict(metadata)
        self.writer: _PcmWaveRecorder | None = None
        self.blocks = 0
        self.discontinuities: list[dict] = []

    def write(self, iq: np.ndarray, rate: float, sequence: int) -> None:
        if self.writer is None:
            self.writer = _PcmWaveRecorder(
                self.prefix.with_suffix(".iq.wav"), round(rate), channels=2
            )
            self.metadata["kiwi_sample_rate_exact"] = float(rate)
            self.metadata["wav_sample_rate"] = round(rate)
        interleaved = np.column_stack((np.real(iq), np.imag(iq)))
        self.writer.write(interleaved)
        self.blocks += 1
        self.metadata["last_sequence"] = int(sequence)

    def discontinuity(self, reason: str) -> None:
        samples = self.writer.samples if self.writer is not None else 0
        self.discontinuities.append(
            {"sample": samples, "time": time.time(), "reason": reason}
        )

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.metadata["iq_samples"] = self.writer.samples
            self.metadata["iq_wav"] = str(self.writer.path)
        self.metadata["blocks"] = self.blocks
        self.metadata["discontinuities"] = self.discontinuities
        self.metadata["stopped_at"] = time.time()
        self.prefix.with_suffix(".iq.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=True) + "\n",
            encoding="utf-8",
        )


class TxPhase(str, Enum):
    IDLE = "idle"
    CAPTURING = "capturing"
    ENCODING = "encoding"
    MODULATING = "modulating"
    KEYING = "keying"
    SENDING = "sending"
    UNKEYING = "unkeying"
    DONE = "done"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class TxState:
    phase: TxPhase = TxPhase.IDLE
    progress: float = 0.0
    message: str = ""

    @property
    def active(self) -> bool:
        return self.phase not in {TxPhase.IDLE, TxPhase.DONE, TxPhase.CANCELLED, TxPhase.FAILED}


@dataclass
class RxState:
    listening: bool = False
    source: str = "soundcard"
    gops: int = 0
    frames: int = 0
    freq_offset: float = 0.0
    sync_metric: float = 0.0
    snr_db: float = float("nan")
    pilot_evm_pct: float = float("nan")
    pilot_timing_ppm: float = float("nan")
    callsign: str = ""
    message: str = ""


class Station:
    """Shared codec plus the current operator settings."""

    def __init__(self, settings: StationSettings | None = None):
        self.settings = settings or StationSettings()
        self.codec: AETVCodec | None = None
        self.codec_lock = threading.Lock()
        self._q250_audio_lock = threading.Lock()
        self._q250_audio_codecs = {}
        self._q250_audio_key = None
        self.loopback_audio: np.ndarray | None = None
        self.loopback_video: np.ndarray | None = None
        self.loopback_audio_rate = NATIVE_AETV_FS
        self._on_log = lambda _msg: None

    def set_logger(self, callback) -> None:
        self._on_log = callback

    def log(self, message: str) -> None:
        self._on_log(message)

    def checkpoint_path(self) -> Path:
        return resolve_checkpoint(
            self.settings.checkpoint or None,
            mode=self.settings.mode,
        )

    def load_codec(self, *, allow_download: bool = True) -> AETVCodec:
        device = self.settings.torch_device or None
        codec = AETVCodec(
            checkpoint=self.settings.checkpoint or None,
            device=device,
            mode=self.settings.mode,
            allow_download=allow_download,
        )
        with self.codec_lock:
            self.codec = codec
        return codec

    def require_codec(self) -> AETVCodec:
        if self.codec is None:
            raise RuntimeError(f"the {self.settings.mode} checkpoint is still loading")
        if self.codec.mode.name != self.settings.mode:
            raise RuntimeError(
                f"the {self.settings.mode} checkpoint is still loading "
                f"(currently loaded: {self.codec.mode.name})"
            )
        return self.codec

    def require_q250_audio(self, *, encode: bool, model_path: str):
        from .q250_audio import Q250AudioCodec, audio_manifest

        manifest = audio_manifest(model_path)
        device = self.require_codec().device.type
        key = (manifest.resolve(), manifest.stat().st_mtime_ns, device)
        with self._q250_audio_lock:
            if self._q250_audio_key != key:
                self._q250_audio_codecs.clear()
                self._q250_audio_key = key
            if encode not in self._q250_audio_codecs:
                # Concurrent DirectML audio and H3 video submissions can
                # crash the Windows display driver during full duplex.
                self._q250_audio_codecs[encode] = Q250AudioCodec(
                    manifest, device, encode=encode,
                    inference_lock=self.codec_lock if device == "dml" else None,
                )
            return self._q250_audio_codecs[encode]

    def cat_config(self) -> CatConfig:
        geom = AETV_MODES[self.settings.mode].geometry
        return CatConfig(
            backend="none" if self.settings.audio_only else self.settings.cat_backend,
            rigctld_host=self.settings.rigctld_host,
            rigctld_port=self.settings.rigctld_port,
            hamlib_model=self.settings.hamlib_model,
            hamlib_device=self.settings.hamlib_device,
            hamlib_baud=self.settings.hamlib_baud,
            flex_host=self.settings.flex_host,
            flex_power=self.settings.flex_power,
            flex_filter_low=int(geom.tx_bandpass[0]),
            flex_filter_high=int(geom.tx_bandpass[1]),
            freq_mhz=self.settings.freq_mhz,
            require_mode=self.settings.require_mode or None,
            serial_port=self.settings.serial_port,
            serial_line=self.settings.cat_backend if self.settings.cat_backend in {"rts", "dtr"} else "rts",
        )


class TxEngine:
    def __init__(
        self,
        station: Station,
        on_state=None,
        on_error=None,
        on_preview=None,
        ptt=None,
        player=None,
        camera_frames=None,
        on_loopback=None,
        live_source=None,
        on_audio_levels=None,
    ):
        self.station = station
        self._on_state = on_state or (lambda _state: None)
        self._on_error = on_error or (lambda _msg: None)
        self._on_preview = on_preview or (lambda _frames: None)
        self._ptt_override = ptt
        self._player = player
        self._camera_frames = camera_frames
        self._on_loopback = on_loopback or (lambda _video, _state: None)
        self._live_source = live_source
        self._on_audio_levels = on_audio_levels or (lambda _levels: None)
        self._cancel = threading.Event()
        self.state = TxState()
        self.last_wav: np.ndarray | None = None
        self.last_frames: np.ndarray | None = None
        self.gop_timings: list[dict] | deque[dict] = []
        self.sdr_health = {}

    def cancel(self) -> None:
        self._cancel.set()

    def _set(self, phase: TxPhase, progress: float | None = None, message: str = "") -> None:
        self.state = TxState(
            phase=phase,
            progress=self.state.progress if progress is None else progress,
            message=message,
        )
        self._on_state(self.state)

    def prepare_clip(
        self,
        path: str,
        mode_name: str,
        n_gops: int,
        on_progress=None,
        *,
        start_s: float = 0.0,
        framing: str = "crop",
    ) -> PreparedClip:
        """Decode and neural-encode a clip before it is selected for transmit."""
        codec = self.station.require_codec()
        if codec.mode.name != mode_name:
            raise RuntimeError(f"{mode_name} checkpoint is not loaded")
        count = max(1, int(n_gops))
        cache = prepared_clip_path(codec, path, count, start_s, framing)
        cached = load_prepared_clip(cache, path, codec.mode, count, start_s)
        if cached is not None:
            if on_progress is not None:
                on_progress(1.0)
            return cached
        frames = collect_gops(
            iter_video_file(
                path,
                codec.mode,
                start_s=start_s,
                frames=count * codec.mode.gop_frames,
                framing=framing,
            ),
            codec.mode,
        )
        latents: list[np.ndarray] = []
        if hasattr(codec, "reset_tx_state"):
            with self.station.codec_lock:
                codec.reset_tx_state()
        for index in range(count):
            start = index * codec.mode.gop_frames
            with self.station.codec_lock:
                latents.append(codec.encode_gop(frames[start : start + codec.mode.gop_frames]))
            if on_progress is not None:
                on_progress((index + 1) / count)
        preview_count = min(8, len(frames))
        preview_indices = np.linspace(0, len(frames) - 1, preview_count, dtype=int)
        prepared = PreparedClip(
            path=str(path),
            mode_name=mode_name,
            latents=tuple(latents),
            preview_frames=np.ascontiguousarray(frames[preview_indices]),
            start_s=float(start_s),
        )
        if cache is not None and cache == prepared_clip_path(codec, path, count, start_s, framing):
            try:
                save_prepared_clip(cache, prepared)
            except OSError as error:
                self.station.log(f"Prepared clip is ready but could not be cached: {error}")
        return prepared

    def transmit(self, source: str | ScreenCaptureSpec | PreparedClip, *, continuous: bool = False) -> bool:
        self._cancel.clear()
        self.gop_timings = []
        self.sdr_health = {}
        self.station.loopback_audio = None
        self.station.loopback_video = None
        settings = self.station.settings
        tx_recorder: _PcmWaveRecorder | None = None
        tx_metadata: dict = {}
        tx_prefix: Path | None = None
        self._loopback_playback = None
        try:
            codec = self.station.require_codec()
            n_gops = settings.gops
            if continuous:
                if codec.mode.name != "Q250" or not (isinstance(source, ScreenCaptureSpec) or
                        isinstance(source, str) and source.lower() in {"webcam", "cam", "camera"}):
                    raise ValueError("Continuous transmission needs a Q250 webcam or screen source")
                n_gops = None
                self.gop_timings = deque(maxlen=300)
            if codec.mode.name in {"Q250", "HF-SC22"} and hasattr(codec, "reset_tx_state"):
                with self.station.codec_lock:
                    codec.reset_tx_state()
            if isinstance(source, PreparedClip):
                if source.mode_name != codec.mode.name:
                    raise RuntimeError(
                        f"prepared clip uses {source.mode_name}, but {codec.mode.name} is loaded"
                    )
                n_gops = source.gops
                self.last_frames = source.preview_frames
                self._on_preview(source.preview_frames)

                def prepared_gops():
                    for index, latent in enumerate(source.latents):
                        if self._cancel.is_set():
                            return
                        if codec.mode.name != "Q250":
                            self._set(
                                TxPhase.MODULATING,
                                index / max(1, n_gops),
                                f"prepared GOP {index + 1}/{n_gops}",
                            )
                        yield latent

                encoded_gops = prepared_gops()
            elif isinstance(source, (str,)) and source.lower() in {"webcam", "cam", "camera"}:
                encoded_gops = (
                    self._live_switching_gops(codec, n_gops, source)
                    if self._live_source is not None
                    else self._live_webcam_gops(codec, n_gops)
                )
            elif isinstance(source, ScreenCaptureSpec):
                encoded_gops = (
                    self._live_switching_gops(codec, n_gops, source)
                    if self._live_source is not None
                    else self._live_screen_gops(codec, n_gops, source)
                )
            else:
                frames = self._capture(source, codec)
                if frames is None:
                    self._set(TxPhase.CANCELLED, 0.0, "cancelled")
                    return False
                self.last_frames = frames
                self._on_preview(frames)
                n_gops = frames.shape[0] // codec.mode.gop_frames

                def encoded_gops():
                    for index in range(n_gops):
                        if self._cancel.is_set():
                            return
                        phase = (
                            TxPhase.SENDING
                            if self.state.phase in {TxPhase.KEYING, TxPhase.SENDING}
                            else TxPhase.ENCODING
                        )
                        if codec.mode.name != "Q250":
                            self._set(
                                phase,
                                index / max(1, n_gops),
                                f"encoding GOP {index + 1}/{n_gops}",
                            )
                        start = index * codec.mode.gop_frames
                        with self.station.codec_lock:
                            encode_started = time.perf_counter()
                            latent = codec.encode_gop(
                                frames[start : start + codec.mode.gop_frames]
                            )
                        self.gop_timings.append(
                            {
                                "gop": index + 1,
                                "device": str(getattr(codec, "device", "unknown")),
                                "encode_s": time.perf_counter() - encode_started,
                            }
                        )
                        yield latent

                encoded_gops = encoded_gops()

            if codec.mode.name == "Q250":
                if settings.waveform_mode == "q250_av":
                    audio = self.station.require_q250_audio(encode=True, model_path=settings.q250_audio_model)
                    encoded_gops = self._q250_av_gops(encoded_gops, source, n_gops, audio)
                    if n_gops is not None:
                        n_gops = (n_gops + 3) // 4 * 4
                return self._q250_send(encoded_gops, n_gops)

            if codec.mode.name == "HF-SC22":
                chunks = modulate_hf_video_chunks(
                    encoded_gops,
                    profile="HF-SC22",
                    callsign=settings.callsign,
                    total_gops=n_gops,
                )
            else:
                chunks = modulate_continuous_chunks(
                    encoded_gops,
                    mode_name=codec.mode.name,
                    callsign=settings.callsign,
                    total_gops=n_gops,
                )
            if settings.waveform_mode == "analog_av":
                if isinstance(source, PreparedClip):
                    clip_audio = read_video_audio(
                        source.path,
                        n_gops,
                        NATIVE_AETV_FS,
                        start_s=source.start_s,
                    )
                elif isinstance(source, str) and source.lower() not in {
                    "webcam", "cam", "camera"
                }:
                    clip_audio = read_video_audio(source, n_gops, NATIVE_AETV_FS)
                else:
                    # Webcam and screen sources have no program track. Passing
                    # None lets the compositor use the microphone at unity
                    # instead of multiplying it by the clip/mic fader. That
                    # fader only has meaning when a clip track exists.
                    clip_audio = None
                chunks = self._composite_chunks(chunks, clip_audio, n_gops)
                transmit_rate = waveform_sample_rate(settings)
            else:
                transmit_rate = codec.mode.geometry.fs
            channel_profile = settings.tx_channel_profile

            if settings.debug_capture:
                tx_prefix = _debug_prefix(settings, f"tx_{codec.mode.name}_{settings.callsign}")
                tx_recorder = _PcmWaveRecorder(
                    tx_prefix.with_suffix(".tx.wav"), transmit_rate
                )
                gop_seconds = codec.mode.gop_frames / codec.mode.fps
                tx_metadata = {
                    "started_at": time.time(),
                    "source": source.path if isinstance(source, PreparedClip) else str(source),
                    "mode": codec.mode.name,
                    "callsign": settings.callsign,
                    "sample_rate": transmit_rate,
                    "requested_gops": n_gops,
                    "framing": "hf-scfde" if codec.mode.name == "HF-SC22" else "continuous",
                    "payload_gop_seconds": gop_seconds,
                    "expected_waveform_seconds": n_gops * gop_seconds + (
                        1.65 if settings.waveform_mode == "analog_av" else 0.65
                    ),
                    "tx_level": settings.tx_level,
                    "av_video_power": settings.av_video_power,
                    "av_microphone_mix": settings.av_microphone_mix,
                    "microphone_input": settings.microphone_input,
                    "frequency_mhz": settings.freq_mhz,
                    "flex_host": settings.flex_host,
                    "waveform": str(tx_recorder.path),
                    "gop_timings": self.gop_timings,
                    "channel_profile": channel_profile,
                }
                self.station.log(f"TX waveform debug: {tx_recorder.path}")

            def leveled_chunks():
                for index, audio in enumerate(chunks):
                    phase = (
                        TxPhase.SENDING
                        if self.state.phase in {TxPhase.KEYING, TxPhase.SENDING}
                        else TxPhase.MODULATING
                    )
                    self._set(
                        phase,
                        index / max(1, n_gops),
                        f"streaming GOP {index + 1}/{n_gops}",
                    )
                    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                    if peak > 0:
                        audio = audio * (settings.tx_level / peak)
                    self.last_wav = audio
                    self._report_transmit_output_levels(audio)
                    if tx_recorder is not None and channel_profile == "radio":
                        tx_recorder.write(audio)
                    yield audio

            if channel_profile != "radio":
                if settings.waveform_mode == "analog_av":
                    self._loopback_playback = AudioPlaybackStream(NATIVE_AETV_FS, settings.audio_playback_output or None)
                return self._emulated_send_stream(
                    leveled_chunks(), transmit_rate, n_gops, codec,
                    channel_profile, tx_recorder,
                )
            if settings.tx_backend in {"pluto", "hackrf"}:
                gop_seconds = codec.mode.gop_frames / codec.mode.fps
                return self._sdr_send(
                    leveled_chunks(), transmit_rate,
                    max_seconds=n_gops * gop_seconds + (1.65 if settings.waveform_mode == "analog_av" else 0.65),
                )
            return self._keyed_send_stream(leveled_chunks(), transmit_rate, n_gops)
        except Exception as error:
            self._on_error(str(error))
            self._set(TxPhase.FAILED, self.state.progress, str(error))
            return False
        finally:
            if self._loopback_playback is not None:
                self._loopback_playback.close()
                self._loopback_playback = None
            if tx_recorder is not None:
                tx_recorder.close()
                tx_metadata["sdr_health"] = self.sdr_health
                tx_metadata["recording_health"] = dict(tx_recorder.health)
                tx_metadata["samples"] = tx_recorder.samples
                tx_metadata["duration_s"] = tx_recorder.samples / tx_recorder.rate
                tx_metadata["stopped_at"] = time.time()
                assert tx_prefix is not None
                tx_prefix.with_suffix(".tx.json").write_text(
                    json.dumps(tx_metadata, indent=2, allow_nan=True) + "\n",
                    encoding="utf-8",
                )

    def transmit_qrl(self) -> bool:
        """Key identical CW QRL? queries across the selected mode's band."""
        self._cancel.clear()
        settings = self.station.settings
        try:
            if settings.tx_channel_profile != "radio":
                raise RuntimeError("QRL? needs the Radio route")
            low, high, fs = qrl_band(settings)
            offsets = qrl_offsets(low, high)
            wave = qrl_waveform(settings.callsign, fs, offsets, peak=settings.tx_level)
            self.last_wav = wave
            self._report_transmit_output_levels(wave)
            chunks = [wave[start : start + fs] for start in range(0, len(wave), fs)]
            done = (
                f"QRL? sent on {len(offsets)} × 2.5 kHz slot"
                f"{'s' if len(offsets) != 1 else ''} · watch the waterfall for replies"
            )
            self.station.log(
                f"QRL? {qrl_message(settings.callsign)!r}: carriers at +"
                + ", +".join(f"{offset / 1000:g}" for offset in offsets)
                + f" kHz, {len(wave) / fs:.1f} s"
            )
            if settings.tx_backend in {"pluto", "hackrf"}:
                return self._sdr_send(
                    iter(chunks), fs, max_seconds=len(wave) / fs, done=done
                )
            return self._keyed_send_stream(
                iter(chunks), fs, len(chunks),
                preparing="preparing QRL?", sending="sending QRL?", done=done,
            )
        except Exception as error:
            self._on_error(str(error))
            self._set(TxPhase.FAILED, self.state.progress, str(error))
            return False

    def _q250_av_gops(self, pictures, source, n_gops, codec):
        from .q250_audio import AUDIO_RATE, pair_q250_gops

        live = isinstance(source, ScreenCaptureSpec) or (
            isinstance(source, str) and source.lower() in {"webcam", "cam", "camera"}
        )
        try:
            if live:
                microphone = _LiveMicrophoneBuffer(AUDIO_RATE)
                device = self.station.settings.microphone_input or None
                errors = []

                def read(count):
                    if errors:
                        raise RuntimeError(str(errors[0]))
                    return np.repeat(
                        microphone.read(count, self._cancel.is_set)[:, None], 2, axis=1,
                    )

                stream, _ = open_input_stream(device, microphone, AUDIO_RATE, on_error=errors.append)
                try:
                    yield from pair_q250_gops(pictures, read, codec, self._cancel.is_set)
                finally:
                    try:
                        stream.stop()
                    finally:
                        stream.close()
            else:
                path, start = (source.path, source.start_s) if isinstance(source, PreparedClip) else (source, 0)
                samples = read_video_audio(path, n_gops / 4, AUDIO_RATE, start_s=start, channels=2)
                cursor = 0

                def read(count):
                    nonlocal cursor
                    block = samples[cursor:cursor + count]
                    cursor += count
                    return np.pad(block, ((0, count - len(block)), (0, 0))) if len(block) < count else block

                yield from pair_q250_gops(pictures, read, codec, self._cancel.is_set)
        finally:
            close = getattr(pictures, "close", None)
            if close is not None:
                close()

    def _q250_send(self, encoded_gops, n_gops) -> bool:
        from .q250_live import transmit_q250

        settings = self.station.settings
        if settings.tx_channel_profile != "radio":
            raise ValueError("Select the Radio channel for Q250")
        problems = settings.validate(receive=False)
        if problems:
            raise ValueError(problems[0])
        label = "QuadRF" if settings.tx_backend == "quadrf" else "Pluto"
        duration = (max(3, n_gops) + 4) * 0.25 + 0.3125 if n_gops else None

        def report(seconds):
            self._set(TxPhase.SENDING, min(1, seconds / duration) if duration else 0,
                      f"{label} transmitting Q250 · {seconds:.1f} s")

        self._set(TxPhase.CAPTURING, 0, "Preparing Q250 stream")
        complete = transmit_q250(encoded_gops, settings, self._cancel, report)
        self._set(TxPhase.DONE if complete else TxPhase.CANCELLED,
                  1.0 if complete else self.state.progress,
                  f"{label} off · {'sent' if complete else 'cancelled'}")
        return complete

    def _sdr_send(self, chunks, fs: int, *, max_seconds: float, done: str | None = None) -> bool:
        from .sdr import transmit_pluto
        from .hackrf import transmit_hackrf

        settings = self.station.settings
        transport = transmit_hackrf if settings.tx_backend == "hackrf" else transmit_pluto
        label = "HackRF" if settings.tx_backend == "hackrf" else "Pluto"
        self._set(TxPhase.ENCODING, 0.0, f"Preparing {label} transmit")
        complete = transport(
            chunks, fs, settings, self._cancel,
            lambda progress: self._set(TxPhase.SENDING, progress, f"{label} transmitting"),
            max_seconds=max_seconds,
            **({"diagnostics": self.sdr_health} if settings.tx_backend == "pluto" else {}),
        )
        self._set(TxPhase.DONE if complete else TxPhase.CANCELLED,
                  1.0 if complete else self.state.progress,
                  (done or f"{label} off · sent") if complete else f"{label} off · cancelled")
        return complete

    def _composite_chunks(
        self,
        video_chunks,
        clip_audio: np.ndarray | None,
        n_gops: int,
        *,
        capture_microphone: bool = True,
    ):
        """Add delayed microphone/program audio while polling the live faders."""
        profile = composite_profile(self.station.settings.mode)
        mix_options = {"profile": profile} if self.station.settings.mode == "AC16" else {}
        delay = np.zeros(NATIVE_AETV_FS, dtype=np.float32)
        microphone = _LiveMicrophoneBuffer(NATIVE_AETV_FS)
        input_stream = None
        if capture_microphone:
            try:
                input_stream, _native_rate = open_input_stream(
                    self.station.settings.microphone_input or None,
                    microphone,
                    NATIVE_AETV_FS,
                    on_error=lambda message: self.station.log(f"TX microphone: {message}"),
                )
            except Exception as error:
                self.station.log(f"TX microphone unavailable; using clip audio only: {error}")
        try:
            for index, video in enumerate(video_chunks):
                settings = self.station.settings
                has_clip_audio = clip_audio is not None
                mic_mix = (
                    float(np.clip(settings.av_microphone_mix, 0.0, 1.0))
                    if has_clip_audio
                    else 1.0
                )
                clip = (
                    np.asarray(
                        clip_audio[
                            index * NATIVE_AETV_FS : (index + 1) * NATIVE_AETV_FS
                        ],
                        dtype=np.float32,
                    )
                    if has_clip_audio
                    else np.zeros(NATIVE_AETV_FS, dtype=np.float32)
                )
                if len(clip) < NATIVE_AETV_FS:
                    clip = np.pad(clip, (0, NATIVE_AETV_FS - len(clip)))
                mic = microphone.read(
                    NATIVE_AETV_FS,
                    self._cancel.is_set,
                    timeout_s=1.25 if input_stream is not None and mic_mix > 0.0 else 0.0,
                )
                microphone_component = mic_mix * mic
                clip_component = (1.0 - mic_mix) * clip
                voice_gop = microphone_component + clip_component
                mic_input_peak = float(np.max(np.abs(mic))) if mic.size else 0.0
                clip_input_peak = float(np.max(np.abs(clip))) if clip.size else 0.0
                self._on_audio_levels(
                    {
                        "microphone_peak": (
                            float(np.max(np.abs(microphone_component)))
                            if microphone_component.size
                            else 0.0
                        ),
                        "clip_peak": (
                            float(np.max(np.abs(clip_component)))
                            if clip_component.size
                            else 0.0
                        ),
                        "microphone_clipping": mic_input_peak >= 0.99,
                        "clip_clipping": has_clip_audio and clip_input_peak >= 0.99,
                    }
                )
                if index == 0:
                    self.station.log(
                        f"TX A/V sources: microphone peak {mic_input_peak:.4f}, "
                        f"clip peak {clip_input_peak:.4f}, mic mix {mic_mix * 100:.0f}%"
                    )
                    if mic_input_peak <= 1e-6 and (
                        not has_clip_audio or clip_input_peak <= 1e-6
                    ):
                        self.station.log(
                            "TX A/V warning: selected program-audio sources are silent"
                        )

                native_video = np.asarray(video, dtype=np.float32).reshape(-1)
                source_voice = np.zeros(round(len(native_video) * NATIVE_AETV_FS / profile.video_fs), dtype=np.float32)
                trailing = int(round(0.1 * NATIVE_AETV_FS)) if index == n_gops - 1 else 0
                start = max(0, len(source_voice) - trailing - NATIVE_AETV_FS)
                take = min(NATIVE_AETV_FS, len(source_voice) - start)
                source_voice[start : start + take] = voice_gop[:take]
                delayed_stream = np.concatenate((delay, source_voice))
                delayed = delayed_stream[: len(source_voice)]
                delay = delayed_stream[len(source_voice) :]
                yield mix_composite_chunk(
                    native_video,
                    delayed,
                    video_power=float(settings.av_video_power),
                    **mix_options,
                )
        finally:
            if input_stream is not None:
                input_stream.stop()
                input_stream.close()

        # Drain the one-GOP voice delay after the final video payload.
        if delay.size and (self.station.settings.mode == "AC16" or np.max(np.abs(delay)) > 1e-8):
            yield mix_composite_chunk(
                np.zeros(round(len(delay) * profile.video_fs / NATIVE_AETV_FS), dtype=np.float32),
                delay,
                video_power=float(self.station.settings.av_video_power),
                **mix_options,
            )

    def _report_transmit_output_levels(self, audio: np.ndarray) -> None:
        """Report the final leveled waveform handed to the radio transport."""
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        self._on_audio_levels(
            {
                "output_peak": peak,
                "output_clipping": peak >= 0.99,
            }
        )

    def _emulated_send_stream(
        self,
        chunks,
        fs: int,
        n_gops: int,
        codec,
        profile_key: str,
        recorder: _PcmWaveRecorder | None = None,
    ) -> bool:
        """Incrementally run TX through the channel and production RX modem."""
        profile = CHANNEL_PROFILES[profile_key]
        self._set(TxPhase.SENDING, 0.0, f"streaming {profile.label} into receiver")
        channel = StreamingChannelEmulator(profile, fs=fs)
        if hasattr(codec, "reset_rx_state"):
            with self.station.codec_lock:
                codec.reset_rx_state()
        if codec.mode.name == "HF-SC22":
            demodulator = HFVideoReceiver("HF-SC22")
        else:
            demodulator = StreamingDemodulator(
                codec.mode.band,
                continuous=True,
                mode_name=codec.mode.name,
            )
        decoded_count = 0
        transmitted_chunks = 0
        block_samples = max(1, fs // 10)
        stream_started: float | None = None
        delivered_samples = 0
        composite = self.station.settings.waveform_mode == "analog_av"
        av_profile = composite_profile(codec.mode.name) if composite else None
        separator = (AC16CompositeSeparator() if codec.mode.name == "AC16"
                     else StreamingCompositeSeparator()) if composite else None
        loopback_voice: list[np.ndarray] = []
        video_resampler = (
            StreamResampler(*resample_ratio(fs, av_profile.video_fs))
            if separator is not None else None
        )
        av_program = ProgramAudio(codec.mode.name) if composite else None
        voice_resampler = StreamResampler(*resample_ratio(fs, NATIVE_AETV_FS)) if av_program is not None else None
        paired_voice = []
        paired_video = []
        av_playout = PairedAVPlayout() if av_program is not None else None
        playback = getattr(self, "_loopback_playback", None)
        def drain_playout():
            item = av_playout.pop() if av_playout is not None else None
            if item is not None:
                decoded, voice, state = item
                if playback is not None:
                    playback.write(voice, on_start=lambda: self._on_loopback(decoded, state))
                else:
                    self._on_loopback(decoded, state)

        def publish(decoded, result, voice=None):
            nonlocal decoded_count
            decoded_count += 1
            if voice is not None:
                paired_voice.append(voice)
                paired_video.append(decoded)
            state = RxState(
                listening=False,
                source="emulator",
                gops=decoded_count,
                frames=decoded_count * codec.mode.gop_frames,
                freq_offset=result.freq_offset,
                sync_metric=result.sync_metric,
                snr_db=result.snr_db,
                callsign=result.callsign,
                message=(
                    f"{profile.label} loopback  {decoded_count}/{n_gops} GOP  "
                    f"SNR {result.snr_db:.1f} dB"
                ),
            )
            if av_playout is not None:
                av_playout.push((decoded, voice, state))
            else:
                self._on_loopback(decoded, state)
            self._set(
                TxPhase.SENDING,
                decoded_count / max(1, n_gops),
                state.message,
            )
        for clean in chunks:
            if self._cancel.is_set():
                self._set(TxPhase.CANCELLED, self.state.progress, "cancelled")
                return False
            impaired = channel.process(clean)
            peak = float(np.max(np.abs(impaired))) if impaired.size else 0.0
            if peak > 0:
                impaired *= self.station.settings.tx_level / peak
            self.last_wav = impaired
            if stream_started is None:
                # Encoding happens before the first audio buffer exists; the
                # emulated on-air clock starts only once that buffer is ready.
                stream_started = time.monotonic()
            if recorder is not None:
                recorder.write(impaired)
            transmitted_chunks += 1
            for start in range(0, len(impaired), block_samples):
                block = impaired[start : start + block_samples]
                # A local channel has no soundcard to impose wall-clock
                # timing. Deliver each block when its final sample would have
                # arrived over the air so decoded GOPs cannot overrun the
                # GUI's real-time playout queue.
                delivered_samples += len(block)
                deadline = stream_started + delivered_samples / fs
                delay = deadline - time.monotonic()
                if delay > 0 and self._cancel.wait(delay):
                    self._set(TxPhase.CANCELLED, self.state.progress, "cancelled")
                    return False
                modem_audio = block
                if separator is not None:
                    voice_12k, native_12k = separator.process(modem_audio)
                    loopback_voice.append(voice_12k)
                    if av_program is not None:
                        av_program.voice.write(voice_resampler(voice_12k))
                    modem_audio = video_resampler(native_12k)
                results = demodulator.feed(modem_audio)
                for result in results:
                    for latents, weights in zip(result.gops_latents, result.gops_weights):
                        with self.station.codec_lock:
                            decoded = codec.decode_gop(latents, weights)
                        if av_program is not None:
                            av_program.add(result, (decoded, result))
                        else:
                            publish(decoded, result)
                if av_program is not None:
                    for (decoded, result), voice in av_program.ready():
                        publish(decoded, result, voice)
                    drain_playout()
        if hasattr(demodulator, "flush"):
            for result in demodulator.flush():
                for latents, weights in zip(result.gops_latents, result.gops_weights):
                    with self.station.codec_lock:
                        decoded = codec.decode_gop(latents, weights)
                    if av_program is not None:
                        av_program.add(result, (decoded, result))
                    else:
                        publish(decoded, result)
            if av_program is not None:
                for (decoded, result), voice in av_program.ready():
                    publish(decoded, result, voice)
                drain_playout()
        if transmitted_chunks == 0:
            raise SyncError("modulator produced no loopback audio")
        if decoded_count == 0:
            raise SyncError(f"{profile.label} loopback recovered no GOPs")
        if paired_voice:
            self.station.loopback_audio = np.concatenate(paired_voice)
            self.station.loopback_video = np.concatenate(paired_video)
            self.station.loopback_audio_rate = NATIVE_AETV_FS
        elif loopback_voice:
            voice = resample_audio(
                np.concatenate(loopback_voice), fs, NATIVE_AETV_FS
            )
            wanted = n_gops * NATIVE_AETV_FS
            # Continuous framing adds 0.55 s acquisition before the first
            # payload, the composite adds the intentional one-GOP voice delay,
            # and the modem leaves a final 0.1 s tail.  Select the aligned
            # program region immediately preceding that tail.
            tail = int(round(0.1 * NATIVE_AETV_FS))
            start = max(0, len(voice) - wanted - tail)
            voice = voice[start : start + wanted]
            if len(voice) < wanted:
                voice = np.pad(voice, (0, wanted - len(voice)))
            self.station.loopback_audio = voice.astype(np.float32, copy=False)
            self.station.loopback_audio_rate = NATIVE_AETV_FS
        while av_playout is not None and len(av_playout):
            if self._cancel.wait(0.02):
                self._set(TxPhase.CANCELLED, self.state.progress, "cancelled")
                return False
            drain_playout()
        self._set(
            TxPhase.DONE,
            1.0,
            f"{profile.label} loopback decoded {decoded_count}/{n_gops} GOPs",
        )
        return True

    def _capture(self, source: str, codec) -> np.ndarray | None:
        mode = codec.mode
        settings = self.station.settings
        if source.lower() in {"webcam", "cam", "camera"}:
            self._set(TxPhase.CAPTURING, 0.0, f"capturing {settings.gops} s from webcam")
            frames = []
            for index, frame in enumerate(iter_webcam(mode, camera=settings.camera_index, duration_s=settings.gops)):
                if self._cancel.is_set():
                    return None
                frames.append(frame)
                if (index + 1) % mode.gop_frames == 0:
                    self._on_preview(np.stack(frames[-mode.gop_frames :], axis=0))
                    self._set(TxPhase.CAPTURING, (index + 1) / (settings.gops * mode.gop_frames), f"captured GOP {(index + 1) // mode.gop_frames}/{settings.gops}")
            return collect_gops(np.stack(frames, axis=0), mode)
        self._set(TxPhase.CAPTURING, 0.0, f"reading {source}")
        return collect_gops(iter_video_file(source, mode, frames=settings.gops * mode.gop_frames), mode)

    def _encode(self, frames: np.ndarray, codec) -> list[np.ndarray] | None:
        mode = codec.mode
        n_gops = frames.shape[0] // mode.gop_frames
        latents = []
        with self.station.codec_lock:
            for index in range(n_gops):
                if self._cancel.is_set():
                    return None
                self._set(TxPhase.ENCODING, index / max(1, n_gops), f"encoding GOP {index + 1}/{n_gops}")
                gop = frames[index * mode.gop_frames : (index + 1) * mode.gop_frames]
                latents.append(codec.encode_gop(gop))
        return latents

    def _keyed_send(self, wave: np.ndarray, fs: int) -> bool:
        settings = self.station.settings
        duration_s = len(wave) / fs
        if self._ptt_override is not None:
            ptt = self._ptt_override
        elif settings.audio_only:
            ptt = NullPtt()
        else:
            ptt = open_ptt(self.station.cat_config())
        player = self._player or play_cancellable
        watchdog = _PttWatchdog(
            ptt,
            timeout_s=settings.ptt_lead_s + duration_s + settings.ptt_tail_s + WATCHDOG_MARGIN_S,
            on_fire=lambda: self._on_error(
                "PTT watchdog fired: transmission overran its expected duration; forcing receive"
            ),
        )
        try:
            self._set(TxPhase.KEYING, 0.0, ptt.describe())
            if not self._key(ptt, True):
                self._set(TxPhase.FAILED, 0.0, "PTT on failed")
                return False
            watchdog.start()
            if self._cancel.wait(settings.ptt_lead_s):
                self._set(TxPhase.CANCELLED, 0.0, "cancelled")
                return False
            self._set(TxPhase.SENDING, 0.0, f"sending {duration_s:.1f} s")
            completed = player(
                wave,
                fs,
                device=settings.audio_output or None,
                should_stop=self._cancel.is_set,
                on_progress=self._report_progress,
            )
            if not completed:
                self._set(TxPhase.CANCELLED, self.state.progress, "cancelled")
                return False
            self._set(TxPhase.UNKEYING, 1.0, "unkeying")
            self._cancel.wait(settings.ptt_tail_s)
        except Exception as error:
            self._on_error(str(error))
            self._set(TxPhase.FAILED, self.state.progress, str(error))
            return False
        finally:
            watchdog.cancel()
            self._key(ptt, False)
            if hasattr(ptt, "close"):
                try:
                    ptt.close()
                except Exception:
                    pass
        self._set(TxPhase.DONE, 1.0, "sent")
        return True

    def _keyed_send_stream(
        self,
        chunks,
        fs: int,
        n_gops: int,
        *,
        preparing: str = "preparing first live GOP before PTT",
        sending: str = "encoding and sending live GOPs",
        done: str = "sent",
    ) -> bool:
        """Key once while GOPs are encoded, modulated, and written incrementally."""
        settings = self.station.settings
        # Build a small rolling buffer before keying. The previous path first
        # pulled the lazy generator *after* xmit=1, leaving the transmitter
        # keyed with no audio while a CPU encoded the first GOP. A producer
        # keeps later GOPs moving while the consumer paces radio audio.
        # Reserve queue capacity *before* advancing ``chunks``.  A regular
        # bounded Queue alone is not sufficient here: ``for chunk in chunks``
        # encodes the next GOP before put() discovers that the queue is full.
        # During startup that let the producer encode several seconds of video
        # back-to-back while the camera and radio were being handed over,
        # starving the GUI even though this work runs on a Python thread.
        #
        # A single look-ahead GOP is enough to overlap encoding with the
        # one-second audio consumer without creating that startup burst.
        ready: queue.Queue = queue.Queue(maxsize=1)
        free_slots = threading.Semaphore(1)
        producer_stop = threading.Event()
        sentinel = object()

        def produce() -> None:
            iterator = iter(chunks)
            while not producer_stop.is_set():
                if not free_slots.acquire(timeout=0.2):
                    continue
                if producer_stop.is_set():
                    free_slots.release()
                    return
                try:
                    item = next(iterator)
                except StopIteration:
                    item = sentinel
                except Exception as error:
                    item = error
                ready.put(item)
                if item is sentinel or isinstance(item, Exception):
                    return

        self._set(TxPhase.ENCODING, 0.0, preparing)
        producer = threading.Thread(target=produce, name="aetv-tx-producer", daemon=True)
        producer.start()
        first = ready.get()
        free_slots.release()
        if isinstance(first, Exception):
            self._on_error(str(first))
            self._set(TxPhase.FAILED, 0.0, str(first))
            producer_stop.set()
            producer.join(timeout=5.0)
            return False
        if first is sentinel:
            self._set(TxPhase.FAILED, 0.0, "encoder produced no GOP audio")
            producer_stop.set()
            producer.join(timeout=5.0)
            return False

        def prepared_chunks():
            yield first
            index = 1
            while True:
                wait_started = time.perf_counter()
                item = ready.get()
                free_slots.release()
                wait_s = time.perf_counter() - wait_started
                if item is sentinel:
                    return
                if isinstance(item, Exception):
                    raise item
                if index < len(self.gop_timings):
                    self.gop_timings[index]["tx_buffer_wait_s"] = wait_s
                if wait_s >= 0.02:
                    self.station.log(
                        f"TX buffer warning: waited {wait_s * 1000:.0f} ms for GOP {index + 1}"
                    )
                index += 1
                yield item

        chunks = prepared_chunks()
        flex_session = None
        if (
            self._ptt_override is None
            and not settings.audio_only
            and settings.cat_backend == "flex"
            and settings.flex_native_audio
        ):
            tx_geometry = AETV_MODES[settings.mode].geometry
            filter_low = 0 if settings.waveform_mode == "analog_av" else int(tx_geometry.tx_bandpass[0])
            filter_high = int(composite_profile(settings.mode).bandwidth_hz) if settings.waveform_mode == "analog_av" else int(tx_geometry.tx_bandpass[1])
            self.station.log(
                f"Flex {settings.mode} TX mask: "
                f"{filter_low}-{filter_high} Hz"
            )
            flex_session = FlexVitaSession(
                settings.flex_host,
                frequency_mhz=settings.freq_mhz,
                mode=settings.require_mode or "DIGU",
                power=settings.flex_power,
                filter_low=filter_low,
                filter_high=filter_high,
            )
            # Stream creation and DAX ownership must complete while receiving;
            # otherwise the first VITA packets can arrive before the radio has
            # associated this client with its transmit-audio stream.
            flex_session.prepare_tx()
            ptt = flex_session
        elif self._ptt_override is not None:
            ptt = self._ptt_override
        elif settings.audio_only:
            ptt = NullPtt()
        else:
            ptt = open_ptt(self.station.cat_config())
        # Each synchronized chunk is about 1.34 seconds. Encoding time does not
        # count against this generous watchdog allowance.
        watchdog = _PttWatchdog(
            ptt,
            timeout_s=settings.ptt_lead_s + n_gops * 3.0 + settings.ptt_tail_s + WATCHDOG_MARGIN_S,
            on_fire=lambda: self._on_error("PTT watchdog fired; forcing receive"),
        )
        try:
            self._set(TxPhase.KEYING, 0.0, ptt.describe())
            if not self._key(ptt, True):
                self._set(TxPhase.FAILED, 0.0, "PTT on failed")
                return False
            watchdog.start()
            if self._cancel.wait(settings.ptt_lead_s):
                self._set(TxPhase.CANCELLED, 0.0, "cancelled")
                return False
            self._set(TxPhase.SENDING, 0.0, sending)
            if flex_session is not None:
                flex_chunks = chunks
                flex_rate = fs
                if fs != 24000:
                    flex_resampler = StreamResampler(*resample_ratio(fs, 24000))
                    flex_chunks = (flex_resampler(chunk) for chunk in chunks)
                    flex_rate = 24000
                completed = flex_session.send_audio_stream(
                    flex_chunks,
                    flex_rate,
                    should_stop=self._cancel.is_set,
                    on_chunk=lambda count: self._report_progress(
                        count / max(1, n_gops)
                    ),
                )
            else:
                output_channels = 1
                if settings.tx_audio_mode == "iq":
                    chunks = iq_chunk_stream(
                        chunks, settings.tx_iq_mapping, peak=settings.tx_level
                    )
                    output_channels = 2
                completed = play_chunk_stream(
                    chunks,
                    fs,
                    device=settings.audio_output or None,
                    should_stop=self._cancel.is_set,
                    on_chunk=lambda count: self._report_progress(
                        min(count, n_gops) / max(1, n_gops)
                    ),
                    channels=output_channels,
                )
            if not completed:
                self._set(TxPhase.CANCELLED, self.state.progress, "cancelled")
                return False
            self._set(TxPhase.UNKEYING, 1.0, "unkeying")
            self._cancel.wait(settings.ptt_tail_s)
        except Exception as error:
            self._on_error(str(error))
            self._set(TxPhase.FAILED, self.state.progress, str(error))
            return False
        finally:
            producer_stop.set()
            watchdog.cancel()
            self._key(ptt, False)
            try:
                ptt.close()
            except Exception:
                pass
            producer.join(timeout=30.0)
        self._set(TxPhase.DONE, 1.0, done)
        return True

    def _live_webcam_gops(self, codec, n_gops: int | None):
        """Capture, encode, and yield camera GOPs while the prior GOP transmits."""
        mode = codec.mode
        if self._camera_frames is None:
            camera_frames = iter_webcam(
                mode, camera=self.station.settings.camera_index
            )
        else:
            camera_frames = self._camera_frames(
                mode,
                camera=self.station.settings.camera_index,
                should_stop=self._cancel.is_set,
            )
        try:
            for index in count() if n_gops is None else range(n_gops):
                capture_started = time.perf_counter()
                frames = []
                for _ in range(mode.gop_frames):
                    if self._cancel.is_set():
                        return
                    frame = next(camera_frames, None)
                    if frame is None:
                        if self._cancel.is_set():
                            return
                        raise RuntimeError("Webcam stopped supplying frames")
                    frames.append(frame)
                    self._on_preview(frame)
                gop = np.stack(frames, axis=0)
                self.last_frames = gop
                phase = (
                    TxPhase.SENDING
                    if self.state.phase in {TxPhase.KEYING, TxPhase.SENDING}
                    else TxPhase.CAPTURING
                )
                if self.station.settings.mode != "Q250":
                    self._set(
                        phase,
                        index / max(1, n_gops),
                        f"live GOP {index + 1}/{n_gops}: encoding",
                    )
                with self.station.codec_lock:
                    encode_started = time.perf_counter()
                    latent = codec.encode_gop(gop)
                self.gop_timings.append(
                    {
                        "gop": index + 1,
                        "device": str(getattr(codec, "device", "unknown")),
                        "capture_s": encode_started - capture_started,
                        "encode_s": time.perf_counter() - encode_started,
                        "prepare_s": time.perf_counter() - capture_started,
                    }
                )
                yield latent
        finally:
            close = getattr(camera_frames, "close", None)
            if close is not None:
                close()

    def _live_switching_gops(
        self,
        codec,
        n_gops: int | None,
        initial: str | ScreenCaptureSpec,
    ):
        """Capture live GOPs while allowing webcam/screen changes between GOPs."""
        mode = codec.mode
        camera_frames = None
        screen_frames = None
        screen_spec = None
        screen_bootstrap = False
        try:
            for index in count() if n_gops is None else range(n_gops):
                selected = self._live_source() if self._live_source is not None else initial
                if not isinstance(selected, ScreenCaptureSpec) and str(selected).lower() not in {
                    "webcam", "cam", "camera"
                }:
                    selected = initial
                capture_started = time.perf_counter()
                if isinstance(selected, ScreenCaptureSpec):
                    if screen_frames is None or selected != screen_spec:
                        if screen_frames is not None:
                            screen_frames.close()
                        screen_frames = _PrefetchedFrames(
                            iter_screen_capture(mode, selected),
                            capacity=mode.gop_frames * 2,
                            should_stop=self._cancel.is_set,
                        )
                        screen_spec = selected
                        screen_bootstrap = True
                    source_frames = screen_frames
                    source_label = "screen"
                else:
                    if camera_frames is None:
                        if self._camera_frames is None:
                            camera_frames = iter_webcam(
                                mode, camera=self.station.settings.camera_index
                            )
                        else:
                            camera_frames = self._camera_frames(
                                mode,
                                camera=self.station.settings.camera_index,
                                should_stop=self._cancel.is_set,
                            )
                    source_frames = camera_frames
                    source_label = "webcam"
                if source_label == "screen" and screen_bootstrap:
                    # A first screen GOP made from one current snapshot avoids
                    # keying into a one-second capture delay. The background
                    # producer fills a normally clocked GOP for the next block.
                    frame = next(source_frames)
                    self._on_preview(frame)
                    frames = [frame] * mode.gop_frames
                    screen_bootstrap = False
                else:
                    frames = []
                    for _ in range(mode.gop_frames):
                        if self._cancel.is_set():
                            return
                        frame = next(source_frames, None)
                        if frame is None:
                            if self._cancel.is_set():
                                return
                            raise RuntimeError(f"{source_label} stopped supplying frames")
                        frames.append(frame)
                        self._on_preview(frame)
                gop = np.stack(frames, axis=0)
                self.last_frames = gop
                if self.station.settings.mode != "Q250":
                    self._set(
                        TxPhase.SENDING
                        if self.state.phase in {TxPhase.KEYING, TxPhase.SENDING}
                        else TxPhase.CAPTURING,
                        index / max(1, n_gops),
                        f"{source_label} GOP {index + 1}/{n_gops}: encoding",
                    )
                with self.station.codec_lock:
                    encode_started = time.perf_counter()
                    latent = codec.encode_gop(gop)
                self.gop_timings.append(
                    {
                        "gop": index + 1,
                        "source": source_label,
                        "device": str(getattr(codec, "device", "unknown")),
                        "capture_s": encode_started - capture_started,
                        "encode_s": time.perf_counter() - encode_started,
                    }
                )
                yield latent
        finally:
            close = getattr(camera_frames, "close", None)
            if close is not None:
                close()
            if screen_frames is not None:
                screen_frames.close()

    def _live_screen_gops(self, codec, n_gops: int | None, spec: ScreenCaptureSpec):
        """Capture and encode desktop GOPs incrementally like a webcam."""
        mode = codec.mode
        frames = iter_screen_capture(mode, spec)
        for index in count() if n_gops is None else range(n_gops):
            started = time.perf_counter()
            gop_frames = []
            for _ in range(mode.gop_frames):
                if self._cancel.is_set():
                    return
                frame = next(frames)
                gop_frames.append(frame)
                self._on_preview(frame)
            gop = np.stack(gop_frames, axis=0)
            self.last_frames = gop
            if self.station.settings.mode != "Q250":
                self._set(
                    TxPhase.CAPTURING,
                    index / max(1, n_gops),
                    f"screen GOP {index + 1}/{n_gops}: encoding",
                )
            with self.station.codec_lock:
                encode_started = time.perf_counter()
                latent = codec.encode_gop(gop)
            self.gop_timings.append(
                {
                    "gop": index + 1,
                    "device": str(getattr(codec, "device", "unknown")),
                    "capture_s": encode_started - started,
                    "encode_s": time.perf_counter() - encode_started,
                }
            )
            yield latent

    def _key(self, ptt, on: bool) -> bool:
        try:
            ptt.set_ptt(on)
            return True
        except Exception as error:
            if on:
                self._on_error(f"PTT on failed: {error}")
            else:
                self._on_error(f"PTT OFF FAILED: {error} — the rig may still be transmitting")
            return False

    def _report_progress(self, frac: float) -> None:
        self.state.progress = float(frac)
        self._on_state(self.state)


class _PttWatchdog:
    def __init__(self, ptt, timeout_s: float, on_fire=None):
        self._ptt = ptt
        self._timeout_s = timeout_s
        self._on_fire = on_fire or (lambda: None)
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if isinstance(self._ptt, NullPtt):
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="ptt-watchdog")
        self._thread.start()

    def _run(self) -> None:
        if self._done.wait(self._timeout_s):
            return
        try:
            self._ptt.set_ptt(False)
        except Exception:
            pass
        self._on_fire()

    def cancel(self) -> None:
        self._done.set()


class RxEngine:
    def __init__(
        self,
        station: Station,
        on_state=None,
        on_error=None,
        on_video=None,
        on_ring=None,
        on_audio_levels=None,
    ):
        self.station = station
        self._on_state = on_state or (lambda _state: None)
        self._on_error = on_error or (lambda _msg: None)
        self._on_video = on_video or (lambda _video, _info: None)
        self._on_ring = on_ring or (lambda _ring: None)
        self._on_audio_levels = on_audio_levels or (lambda _levels: None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None
        self._sdr = None
        self._kiwi: KiwiCapture | None = None
        self._flex: FlexVitaSession | None = None
        self.ring: RingBuffer | None = None
        self.state = RxState()
        self.last_video: np.ndarray | None = None
        self.last_audio: np.ndarray | None = None
        self._shown_gops = 0
        self._stream_decoder: StreamingDemodulator | None = None
        self._source_discontinuity = threading.Event()
        self._read_cursor = 0
        self._last_result = None
        self._debug_log: _JsonlRecorder | None = None
        self._iq_recorder: _KiwiIqRecorder | None = None
        self._soundcard_recorder: _PcmWaveRecorder | None = None
        self._composite_separator: StreamingCompositeSeparator | None = None
        self._composite_video_resampler: StreamResampler | None = None
        self._composite_voice_resampler: StreamResampler | None = None
        self._audio_playback: AudioPlaybackStream | None = None
        self._voice_history: RingBuffer | None = None
        self._av_program: ProgramAudio | None = None
        self._av_playout: PairedAVPlayout | None = None
        self._q250_capture_thread: threading.Thread | None = None
        self._q250_video = deque(maxlen=300)
        self._q250_audio = deque(maxlen=75)
        self._q250_video_lock = threading.Lock()
        self.health = {}
        self._last_health = 0.0

    @property
    def listening(self) -> bool:
        return self._thread is not None

    def start(self) -> None:
        if self._thread is not None:
            return
        codec = self.station.require_codec()
        settings = self.station.settings
        if (settings.rx_source == "soundcard" and not settings.audio_only
                and settings.cat_backend in {"hamlib", "rigctld", "flex"}
                and settings.freq_mhz is not None):
            # Apply the same HF dial used by TX before opening audio capture.
            ptt = open_ptt(self.station.cat_config())
            ptt.close()
        self._stop.clear()
        self._shown_gops = 0
        self.health = dict(ring_overruns=0, source_discontinuities=0, rx_backlog_max_s=0.,
                           demod_max_ms=0., decode_max_ms=0., audio_dropped=0)
        self._last_health = 0.0
        self.last_video = None
        self.last_audio = None
        self._last_result = None
        with self._q250_video_lock:
            self._q250_video.clear()
            self._q250_audio.clear()
        if settings.mode == "Q250":
            problems = settings.validate(radio_tx=False)
            if problems:
                raise ValueError(problems[0])
            self._start_q250(codec)
            return
        composite = settings.waveform_mode == "analog_av"
        capture_rate = waveform_sample_rate(settings)
        self.ring = RingBuffer(settings.buffer_seconds, capture_rate)
        if composite:
            self._composite_separator = (AC16CompositeSeparator() if settings.mode == "AC16"
                                         else StreamingCompositeSeparator())
            self._composite_video_resampler = StreamResampler(
                *resample_ratio(capture_rate, codec.mode.geometry.fs)
            )
            self._composite_voice_resampler = StreamResampler(
                *resample_ratio(capture_rate, NATIVE_AETV_FS)
            )
            self._audio_playback = AudioPlaybackStream(
                NATIVE_AETV_FS, settings.audio_playback_output or None
            )
            self._voice_history = RingBuffer(4.0, NATIVE_AETV_FS)
            self._av_program = ProgramAudio(settings.mode)
            self._av_playout = PairedAVPlayout()
        if settings.debug_capture:
            prefix = _debug_prefix(settings, f"rx_{settings.rx_source}")
            self._debug_log = _JsonlRecorder(prefix.with_suffix(".modem.jsonl"))
            self.station.log(f"RX modem debug: {self._debug_log.path}")
            if settings.rx_source == "kiwi":
                kiwi_usb = codec.mode.geometry.tx_bandpass[1] <= USB_MAX_PASSBAND_HZ
                if kiwi_usb:
                    self._soundcard_recorder = _PcmWaveRecorder(
                        prefix.with_suffix(".audio.wav"), capture_rate
                    )
                    self.station.log(f"Kiwi USB audio debug: {self._soundcard_recorder.path}")
                else:
                    self._iq_recorder = _KiwiIqRecorder(
                        prefix,
                        {
                            "started_at": time.time(),
                            "host": settings.kiwi_host,
                            "dial_mhz": settings.kiwi_dial_mhz,
                            "iq_center_khz": codec.mode.geometry.fcenter_hz / 1000.0
                            + settings.kiwi_dial_mhz * 1000.0,
                            "mode": codec.mode.name,
                            "destination_rate": capture_rate,
                        },
                    )
                    self.station.log(f"Kiwi IQ debug: {prefix.with_suffix('.iq.wav')}")
            elif settings.rx_source in {"soundcard", "pluto", "rtlsdr", "hackrf"}:
                self._soundcard_recorder = _PcmWaveRecorder(
                    prefix.with_suffix(".audio.wav"), capture_rate
                )
                self.station.log(
                    f"RX {settings.rx_source} audio debug: {self._soundcard_recorder.path}"
                )
        if hasattr(codec, "reset_rx_state"):
            with self.station.codec_lock:
                codec.reset_rx_state()
        self._stream_decoder = self._new_demodulator(codec.mode)
        self._source_discontinuity.clear()
        self._read_cursor = 0
        self._on_ring(self.ring)
        self.state = RxState(
            listening=True, source=settings.rx_source,
            message=f"Listening; searching for {codec.mode.name} synchronization",
        )
        self._on_state(self.state)
        self._record_modem_debug({
            "event": "rx_started", "time": time.time(),
            "mode": codec.mode.name, "source": settings.rx_source,
            "sample_rate": capture_rate,
            "frequency_mhz": settings.sdr_frequency_mhz,
            "auto_frequency_correction": settings.sdr_auto_correct,
            "manual_frequency_correction_hz": settings.sdr_rx_correction_hz,
        })
        if settings.rx_source in {"pluto", "rtlsdr", "hackrf"}:
            from .sdr import SDRCapture
            sink = (
                _RecordingSink(self.ring, self._soundcard_recorder)
                if self._soundcard_recorder is not None else self.ring
            )
            self._sdr = SDRCapture(settings, codec.mode, sink,
                                   on_error=self._on_error, on_status=self._on_sdr_status,
                                   on_discontinuity=self._source_discontinuity.set)
            try:
                self._sdr.start()
            except Exception:
                self.stop()
                raise
            self._on_ring(self._sdr.preview)
        elif settings.rx_source == "kiwi":
            kiwi_sink = (
                _RecordingSink(self.ring, self._soundcard_recorder)
                if self._soundcard_recorder is not None
                else self.ring
            )
            self._kiwi = KiwiCapture(
                host=settings.kiwi_host,
                dial_mhz=settings.kiwi_dial_mhz,
                fcenter_hz=codec.mode.geometry.fcenter_hz,
                dst_rate=capture_rate,
                ring=kiwi_sink,
                user=settings.kiwi_user or settings.callsign,
                password=settings.kiwi_password,
                on_status=self._on_kiwi_status,
                on_error=self._on_error,
                on_discontinuity=self._on_kiwi_discontinuity,
                on_iq=self._record_kiwi_iq,
                passband_hz=codec.mode.geometry.tx_bandpass,
            )
            self._kiwi.start()
        elif settings.rx_source == "flex":
            self._flex = FlexVitaSession(
                settings.flex_host,
                frequency_mhz=settings.freq_mhz,
                mode=settings.require_mode or "DIGU",
                power=settings.flex_power,
                filter_low=0 if composite else int(codec.mode.geometry.tx_bandpass[0]),
                filter_high=int(composite_profile(settings.mode).bandwidth_hz) if composite else int(codec.mode.geometry.tx_bandpass[1]),
            )
            if capture_rate == 24000:
                write_flex = self.ring.write
            else:
                resample_flex = StreamResampler(*resample_ratio(24000, capture_rate))
                write_flex = lambda chunk: self.ring.write(resample_flex(chunk))
            self._flex.start_rx(
                write_flex,
                on_discontinuity=self._on_flex_discontinuity,
                on_error=self._on_error,
            )
        else:
            audio_sink = (
                _RecordingSink(self.ring, self._soundcard_recorder)
                if self._soundcard_recorder is not None
                else self.ring
            )
            self._stream, _rate = open_input_stream(
                settings.audio_input or None,
                audio_sink,
                capture_rate,
                on_error=self._on_error,
                on_discontinuity=self._on_soundcard_discontinuity,
                iq_mapping=(
                    settings.rx_iq_mapping
                    if settings.rx_audio_mode == "iq"
                    else None
                ),
            )
        self._thread = threading.Thread(target=self._loop, name="aetv-rx", daemon=True)
        self._thread.start()

    def _start_q250(self, codec) -> None:
        from dataclasses import replace
        from .q250_audio import AUDIO_RATE, Q250AudioReceiver, audio_manifest
        from .q250_live import RX_IF, RX_RATE, capture_q250, demodulate_quadrf_rx
        from .quadrf_receive import demodulate_q250_av
        from .sdr import IQPreview

        settings = replace(self.station.settings)
        av = settings.waveform_mode == "q250_av"
        ready = threading.Event()
        if av:
            audio_manifest(settings.q250_audio_model)
            self._audio_playback = AudioPlaybackStream(
                AUDIO_RATE, settings.audio_playback_output or None, channels=2, startup_buffer_s=.35,
            )
            self.health.update(audio_words=0, audio_lost_gops=0, audio_erased_gops=0, audio_decode_max_ms=0.,
                               decode_work_max_ms=0.)
        # A late first lock can release the retained history and the current
        # sweep together. Allow that verified batch through to the decoder.
        pending = queue.Queue(maxsize=16)
        self.health["decode_queue_drops"] = 0
        preview = IQPreview(RX_RATE, settings.sdr_frequency_mhz * 1e6, codec.mode)
        preview.lo_hz = preview.frequency_hz - RX_IF
        self._on_ring(preview)
        status = "Loading Q250 A/V audio decoder" if av else "Listening for Q250 I/Q"
        self.state = RxState(listening=True, source=settings.rx_source, message=status)
        self._on_state(self.state)

        def enqueue(gop):
            if pending.full():
                try:
                    pending.get_nowait()
                    self.health["decode_queue_drops"] += 1
                except queue.Empty:
                    pass
            pending.put_nowait(gop)

        def capture():
            try:
                while not ready.wait(.05):
                    if self._stop.is_set():
                        return
                if not self._stop.is_set():
                    capture_q250(settings, self._stop, enqueue, preview, self.health)
            except Exception as error:
                if not self._stop.is_set():
                    self._on_error(str(error))
                self._stop.set()

        def decode():
            last = None
            last_rx = time.monotonic()
            audio = None
            from .beacon import MAX_FRAME_COUNTER

            try:
                if av:
                    audio = Q250AudioReceiver(
                        self.station.require_q250_audio(encode=False, model_path=settings.q250_audio_model),
                    )
                    self.state.message = "Listening for Q250 A/V I/Q"
                    self._on_state(self.state)
                ready.set()
                while not self._stop.is_set():
                    try:
                        gop = pending.get(timeout=0.1)
                    except queue.Empty:
                        if audio is not None and time.monotonic() - last_rx >= 0.7:
                            for word in audio.flush():
                                self._deliver_q250_word(*word)
                            self.health["audio_lost_gops"] = audio.dropped
                        continue
                    last_rx = time.monotonic()
                    if av:
                        latents, reliability, symbols, weights = demodulate_q250_av(gop.iq)
                    else:
                        latents, reliability = demodulate_quadrf_rx(gop.iq)
                    started = time.perf_counter()
                    with self.station.codec_lock:
                        if last != (gop.callsign, (gop.counter - 1) & MAX_FRAME_COUNTER):
                            codec.reset_rx_state()
                        work_started = time.perf_counter()
                        decoded = codec.decode_gop(latents, reliability)
                    if av:
                        self.health["decode_work_max_ms"] = max(
                            self.health["decode_work_max_ms"], (time.perf_counter() - work_started) * 1000,
                        )
                    self.health["decode_max_ms"] = max(
                        self.health["decode_max_ms"], (time.perf_counter() - started) * 1000,
                    )
                    last = (gop.callsign, gop.counter)
                    if self._stop.is_set():
                        break
                    if audio is not None:
                        started = time.perf_counter()
                        words = audio.push(gop, decoded, symbols, weights)
                        self.health["audio_decode_max_ms"] = max(
                            self.health["audio_decode_max_ms"], (time.perf_counter() - started) * 1000,
                        )
                        self.health["audio_lost_gops"] = audio.dropped
                        self.health["audio_erased_gops"] = audio.missing
                        for word in words:
                            self._deliver_q250_word(*word)
                    else:
                        with self._q250_video_lock:
                            self._q250_video.append(decoded)
                        self._shown_gops += 1
                        self._last_result = gop
                        self._update_from_result(gop, decoded)
                if audio is not None:
                    for word in audio.flush():
                        self._deliver_q250_word(*word)
            except Exception as error:
                if not self._stop.is_set():
                    self._on_error(str(error))
                self._stop.set()
            finally:
                ready.set()

        self._thread = threading.Thread(target=decode, name="aetv-q250-decode", daemon=True)
        self._q250_capture_thread = threading.Thread(target=capture, name="aetv-q250-capture", daemon=True)
        self._thread.start()
        self._q250_capture_thread.start()

    def _deliver_q250_word(self, result, pictures, pcm) -> None:
        with self._q250_video_lock:
            self._q250_video.extend(np.split(pictures, 4))
            self._q250_audio.append(pcm)
        self.health["audio_words"] += 1
        self._shown_gops += 4
        self._last_result = result
        self._update_from_result(result, None)
        if self._stop.is_set():
            return
        if self._audio_playback is not None:
            state = self.state
            try:
                if not self._audio_playback.write(pcm, on_start=lambda: self._on_video(pictures, state)
                                                  if not self._stop.is_set() else None):
                    self.health["audio_dropped"] += 1
                return
            except Exception as error:
                self.station.log(f"Q250 program audio output stopped: {error}")
                playback, self._audio_playback = self._audio_playback, None
                threading.Thread(target=playback.close, daemon=True, name="audio-close").start()
        self._on_video(pictures, self.state)

    def stop(self) -> None:
        self._stop.set()
        q250 = self._q250_capture_thread is not None
        if q250:
            self._q250_capture_thread.join(timeout=10)
            if self._q250_capture_thread.is_alive():
                raise TimeoutError("Q250 hardware has not finished releasing its receive stream")
        if self._sdr is not None:
            try:
                self._sdr.stop()
            except Exception as error:
                self._on_error(str(error))
            self._sdr = None
        if self._kiwi is not None:
            self._kiwi.stop()
            self._kiwi = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._flex is not None:
            self._flex.close()
            self._flex = None
        thread = self._thread
        if thread is not None:
            thread.join(timeout=30.0 if q250 else 4.0)
            if q250 and thread.is_alive():
                raise TimeoutError("Q250 inference has not returned")
        self._thread = None
        self._q250_capture_thread = None
        if self._audio_playback is not None:
            try:
                self._audio_playback.close()
            except Exception:
                pass
            self._audio_playback = None
        self._composite_separator = None
        self._composite_video_resampler = None
        self._composite_voice_resampler = None
        self._voice_history = None
        self._av_program = None
        self._av_playout = None
        if self.station.settings.autosave and self._last_result is not None:
            video, audio, rate = self._received_media()
            if video is not None:
                self._autosave(video, self._last_result, audio, rate)
        self.ring = None
        if self._iq_recorder is not None:
            self._iq_recorder.close()
            self._iq_recorder = None
        if self._debug_log is not None:
            self._debug_log.close()
            self._debug_log = None
        if self._soundcard_recorder is not None:
            self._soundcard_recorder.close()
            self._soundcard_recorder = None
        self._on_ring(None)
        self.state = RxState(listening=False, message="stopped")
        self._on_state(self.state)

    def _on_kiwi_status(self, status) -> None:
        self.state.message = status.message
        self.state.source = "kiwi"
        self._on_state(self.state)

    def _on_sdr_status(self, message: str) -> None:
        self.station.log(message)
        self._record_modem_debug({
            "event": "sdr_status", "time": time.time(), "message": message,
        })

    def _record_kiwi_iq(self, iq: np.ndarray, rate: float, sequence: int) -> None:
        if self._iq_recorder is not None:
            self._iq_recorder.write(iq, rate, sequence)

    def _on_kiwi_discontinuity(self) -> None:
        if self._iq_recorder is not None:
            self._iq_recorder.discontinuity("Kiwi sequence gap or reconnect")
        self._source_discontinuity.set()

    def _on_flex_discontinuity(self) -> None:
        self._source_discontinuity.set()

    def _on_soundcard_discontinuity(self) -> None:
        self._source_discontinuity.set()

    def _record_modem_debug(self, event: dict) -> None:
        if self._debug_log is not None:
            self._debug_log.write(event)
        kind = event.get("event")
        if not self.state.listening or (self._shown_gops and kind != "tracking_phase_pending"):
            return
        message = {
            "tracking_phase_pending": "Rechecking video boundary after a sample discontinuity",
            "preamble_candidate": "Checking signal framing",
            "candidate_rejected": "Receiving samples; searching for synchronization",
            "blind_search_started": "Searching for a matching station beacon",
            "blind_candidate_rejected": (
                f"Searching for synchronization: {event.get('reason', '')}"
            ),
            "gop_accepted": "Signal synchronized; decoding first video GOP",
        }.get(kind)
        if message and message != self.state.message:
            self.state.message = message
            self._on_state(self.state)

    def _new_demodulator(self, mode: AETVModeSpec) -> StreamingDemodulator | HFVideoReceiver:
        if mode.name == "HF-SC22":
            return HFVideoReceiver("HF-SC22", on_debug=self._record_modem_debug)
        return StreamingDemodulator(
            mode.band,
            on_debug=self._record_modem_debug,
            continuous=True,
            mode_name=mode.name,
            # Virtual audio cables may servo their independent endpoint clocks.
            # Let the modem separate that harmless timing slope from EVM/SNR;
            # Kiwi already has an exact-rate I/Q resampler upstream. Both
            # sources still need guarded correction of waveform timing jumps.
            timing_tracking=self.station.settings.rx_source == "soundcard",
            boundary_tracking=self.station.settings.rx_source in {"kiwi", "soundcard", "pluto", "rtlsdr", "hackrf"},
            verify_gap_phase=self.station.settings.rx_source in {"kiwi", "pluto", "rtlsdr", "hackrf"},
        )

    def _loop(self) -> None:
        codec = self.station.require_codec()
        interval = max(0.05, float(self.station.settings.decode_every_s))
        next_poll = time.monotonic()
        while True:
            if self._stop.wait(max(0.0, next_poll - time.monotonic())):
                break
            next_poll += interval
            ring = self.ring
            if ring is None:
                break
            self._report_buffer_health()
            if self._source_discontinuity.is_set():
                self.health["source_discontinuities"] += 1
                self._source_discontinuity.clear()
                if hasattr(codec, "reset_rx_state"):
                    with self.station.codec_lock:
                        codec.reset_rx_state()
                self._stream_decoder = self._new_demodulator(codec.mode)
                if self._av_program is not None:
                    self._av_program = ProgramAudio(codec.mode.name)
                    self._av_playout.clear()
                    self._composite_separator = (AC16CompositeSeparator() if codec.mode.name == "AC16"
                                                 else StreamingCompositeSeparator())
                    capture_rate = waveform_sample_rate(self.station.settings)
                    self._composite_video_resampler = StreamResampler(*resample_ratio(capture_rate, codec.mode.geometry.fs))
                    self._composite_voice_resampler = StreamResampler(*resample_ratio(capture_rate, NATIVE_AETV_FS))
                # Drop every sample written before the reset. The interrupted
                # GOP cannot be repaired live; the next independently framed
                # GOP will provide a fresh preamble and mode header.
                _discarded, self._read_cursor, _overrun = ring.read_since(2**63 - 1)
                self.state.message = (
                    f"{self.state.source.capitalize()} stream gap; "
                    "reacquiring next GOP"
                )
                self._on_state(self.state)
                continue
            audio, self._read_cursor, overrun = ring.read_since(self._read_cursor)
            if overrun:
                self.health["ring_overruns"] += 1
                self._record_modem_debug({"event": "ring_overrun", "time": time.time(),
                                          "count": self.health["ring_overruns"]})
                if hasattr(codec, "reset_rx_state"):
                    with self.station.codec_lock:
                        codec.reset_rx_state()
                self._stream_decoder = self._new_demodulator(codec.mode)
                if self._av_program is not None:
                    self._av_program = ProgramAudio(codec.mode.name)
                    self._av_playout.clear()
                    self._composite_separator = (AC16CompositeSeparator() if codec.mode.name == "AC16"
                                                 else StreamingCompositeSeparator())
                    capture_rate = waveform_sample_rate(self.station.settings)
                    self._composite_video_resampler = StreamResampler(*resample_ratio(capture_rate, codec.mode.geometry.fs))
                    self._composite_voice_resampler = StreamResampler(*resample_ratio(capture_rate, NATIVE_AETV_FS))
                self.state.message = "receive buffer overrun; reacquiring"
            if audio.size == 0:
                try:
                    self._drain_av_playout()
                except Exception as error:
                    self._on_error(str(error))
                continue
            raw_audio = audio
            try:
                filtered_voice = None
                if self._composite_separator is not None:
                    voice_12k, video_12k = self._composite_separator.process(audio)
                    assert self._composite_video_resampler is not None
                    assert self._composite_voice_resampler is not None
                    audio = self._composite_video_resampler(video_12k)
                    voice = self._composite_voice_resampler(voice_12k)
                    filtered_voice = voice
                    if self._voice_history is not None and voice.size:
                        self._voice_history.write(voice)
                    if self._av_program is not None:
                        self._av_program.voice.write(voice)
                    elif self._audio_playback is not None and voice.size:
                        self._audio_playback.write(voice)
                self._report_received_audio_levels(raw_audio, filtered_voice)
                demodulator = self._stream_decoder
                if demodulator is None:
                    demodulator = self._stream_decoder = self._new_demodulator(codec.mode)
                demod_started = time.perf_counter()
                results = demodulator.feed(audio)
                demod_s = time.perf_counter() - demod_started
                self.health["demod_max_ms"] = max(self.health["demod_max_ms"], 1000*demod_s)
                received = [
                    (result, latents, weights)
                    for result in results
                    for latents, weights in zip(result.gops_latents, result.gops_weights)
                ]
                received_audio: list[np.ndarray | None] = [None] * len(received)
                if self._voice_history is not None and received:
                    needed = len(received) * NATIVE_AETV_FS
                    recent = self._voice_history.tail(needed)
                    if len(recent) < needed:
                        recent = np.pad(recent, (needed - len(recent), 0))
                    received_audio = [
                        recent[index * NATIVE_AETV_FS : (index + 1) * NATIVE_AETV_FS]
                        for index in range(len(received))
                    ]
                for (result, latents, weights), audio_gop in zip(received, received_audio):
                    decode_started = time.perf_counter()
                    with self.station.codec_lock:
                        if getattr(result, "fresh_acquisition", False) and hasattr(codec, "reset_rx_state"):
                            codec.reset_rx_state()
                        decoded = codec.decode_gop(latents, weights)
                    decode_s = time.perf_counter() - decode_started
                    self.health["decode_max_ms"] = max(self.health["decode_max_ms"], 1000*decode_s)
                    with ring.lock:
                        backlog_s = max(
                            0.0,
                            (ring.total_written - self._read_cursor) / ring.fs,
                        )
                    self._record_modem_debug(
                        {
                            "event": "gop_decoded",
                            "time": time.time(),
                            "device": str(codec.device),
                            "decode_ms": 1000.0 * decode_s,
                            "demod_batch_ms": 1000.0 * demod_s,
                            "rx_backlog_s": backlog_s,
                        }
                    )
                    if self._av_program is not None:
                        self._av_program.add(result, (result, decoded))
                    else:
                        self._deliver_received(result, decoded, audio_gop)
                if self._av_program is not None:
                    for (result, decoded), audio_gop in self._av_program.ready():
                        self._deliver_received(result, decoded, audio_gop)
                    self._drain_av_playout()
            except SyncError as error:
                self.state.message = str(error)
                self._on_state(self.state)
                continue
            except Exception as error:
                self._on_error(str(error))
                continue
            if next_poll < time.monotonic():
                next_poll = time.monotonic()

    def _report_buffer_health(self):
        now = time.monotonic()
        ring = self.ring
        if ring is None:
            return
        with ring.lock:
            backlog = max(0., (ring.total_written - self._read_cursor) / ring.fs)
        self.health["rx_backlog_max_s"] = max(self.health["rx_backlog_max_s"], backlog)
        if now - self._last_health < 1.0:
            return
        self._last_health = now
        report = dict(self.health, event="buffer_health", time=time.time(), rx_backlog_s=backlog)
        if self._sdr is not None:
            report.update(self._sdr.health)
            report["iq_queue_blocks"] = self._sdr._queue.qsize()
        if self._av_playout is not None:
            report.update(av_queued_gops=len(self._av_playout), av_dropped_gops=self._av_playout.dropped)
        if self._audio_playback is not None:
            report["audio_queue_blocks"] = self._audio_playback._queue.qsize()
            report.update({f"audio_{key}": value for key, value in self._audio_playback.health.items()})
        for label, recorder in (("modem_log", self._debug_log), ("receive_wav", self._soundcard_recorder)):
            if recorder is not None:
                report[label] = dict(recorder.health)
                if recorder.health["error"] and not getattr(recorder, "_reported_error", False):
                    recorder._reported_error = True
                    self.station.log(recorder.health["error"])
        self._record_modem_debug(report)

    def _deliver_received(self, result, decoded, audio_gop):
        self._shown_gops += 1
        self._last_result = result
        if self.last_video is None:
            self.last_video = decoded
        else:
            self.last_video = np.concatenate([self.last_video, decoded], axis=0)
            max_frames = self.station.require_codec().mode.gop_frames * 300
            self.last_video = self.last_video[-max_frames:]
        if audio_gop is not None:
            self._append_received_audio(audio_gop)
        if self._av_playout is not None and audio_gop is not None:
            # Retain every correctly paired GOP for saving; trim only live
            # presentation, with the same decision for audio and video.
            self._update_from_result(result, None)
            self._av_playout.push((decoded, audio_gop, self.state))
        else:
            self._update_from_result(result, decoded)

    def _drain_av_playout(self):
        item = self._av_playout.pop() if self._av_playout is not None else None
        if item is not None:
            decoded, audio, state = item
            if self._audio_playback is not None:
                try:
                    # Present the paired pictures when this block reaches
                    # the output worker, not while it is waiting behind audio.
                    # The callback uses the same thread-safe GUI signal as RX.
                    accepted = self._audio_playback.write(
                        audio, on_start=lambda: self._on_video(decoded, state)
                        if not self._stop.is_set() else None)
                    if accepted:
                        return
                except Exception as error:
                    # Loss of a speaker should not stop a working SDR/video
                    # receiver. Saved, paired audio is retained independently.
                    self.station.log(f"Program audio output stopped: {error}. Video reception continues; restart receive after selecting an output.")
                    playback, self._audio_playback = self._audio_playback, None
                    threading.Thread(target=playback.close, daemon=True, name="audio-close").start()
                    accepted = True
                if accepted is False:
                    self.health["audio_dropped"] = self.health.get("audio_dropped", 0) + 1
                    if self.health["audio_dropped"] == 1:
                        self.station.log("Program audio output is falling behind; dropping complete live A/V pairs. Recordings retain all decoded pairs.")
                    return
            self._on_video(decoded, state)

    def _report_received_audio_levels(
        self,
        raw: np.ndarray,
        filtered: np.ndarray | None = None,
    ) -> None:
        """Report receiver input plus filtered program audio when available."""

        def peak_of(samples: np.ndarray) -> float:
            values = np.asarray(samples, dtype=np.float32).reshape(-1)
            return float(np.max(np.abs(values))) if values.size else 0.0

        raw_peak = peak_of(raw)
        levels = {
            "raw_peak": raw_peak,
            "raw_clipping": raw_peak >= 0.99,
        }
        if filtered is not None:
            filtered_peak = peak_of(filtered)
            levels.update(
                {
                    "filtered_peak": filtered_peak,
                    "filtered_clipping": filtered_peak >= 0.99,
                }
            )
        self._on_audio_levels(levels)

    def _update_from_result(self, result, decoded) -> None:
        identity = f"de {result.callsign}" if result.callsign else "beacon acquiring"
        diagnostics = ""
        if self.station.settings.mode == "Q250":
            diagnostics = f"  offset {result.freq_offset / 1000:+.1f} kHz"
        if self.station.settings.rx_source == "soundcard":
            diagnostics = (
                f"  EVM {result.pilot_evm_pct:.1f}%"
                f"  timing {result.pilot_timing_ppm:+.0f} ppm"
            )
        self.state = RxState(
            listening=True,
            source=self.station.settings.rx_source,
            gops=self._shown_gops,
            frames=self._shown_gops * AETV_MODES[self.station.settings.mode].gop_frames,
            freq_offset=result.freq_offset,
            sync_metric=result.sync_metric,
            snr_db=result.snr_db,
            pilot_evm_pct=result.pilot_evm_pct,
            pilot_timing_ppm=result.pilot_timing_ppm,
            callsign=result.callsign,
            message=(
                f"{identity}  {self._shown_gops} GOP  SNR {result.snr_db:.1f} dB"
                f"{diagnostics}"
            ),
        )
        self._on_state(self.state)
        if decoded is not None:
            self._on_video(decoded, self.state)

    def _append_received_audio(self, audio: np.ndarray) -> None:
        """Retain one aligned voice GOP for live A/V save and autosave."""
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(samples) < NATIVE_AETV_FS:
            samples = np.pad(samples, (0, NATIVE_AETV_FS - len(samples)))
        samples = samples[:NATIVE_AETV_FS]
        if self.last_audio is None:
            self.last_audio = samples.copy()
        else:
            self.last_audio = np.concatenate((self.last_audio, samples))
            self.last_audio = self.last_audio[-300 * NATIVE_AETV_FS :]

    def _autosave(self, video: np.ndarray, result, audio, audio_rate) -> None:
        folder = self.station.settings.receive_path()
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        call = result.callsign or "unknown"
        path = folder / f"{stamp}_{call}_{self.station.settings.mode}.mp4"
        try:
            write_mp4(video, path, self.station.require_codec().mode.fps, audio=audio, audio_rate=audio_rate)
            self.station.log(f"saved {path}")
        except Exception as error:
            self._on_error(f"autosave failed: {error}")

    def save_current(self, path: Path | None = None) -> Path | None:
        video, audio, rate = self._received_media()
        return None if video is None else self.save_video(video, path, audio=audio, audio_rate=rate)

    def _received_video(self):
        return self._received_media()[0]

    def _received_media(self):
        from .q250_audio import AUDIO_RATE

        with self._q250_video_lock:
            q250 = tuple(self._q250_video)
            stereo = tuple(self._q250_audio)
        video = np.concatenate(q250) if q250 else self.last_video
        if stereo:
            return video, np.concatenate(stereo), AUDIO_RATE
        return video, self.last_audio, NATIVE_AETV_FS

    def save_video(
        self,
        video: np.ndarray,
        path: Path | None = None,
        *,
        audio: np.ndarray | None = None,
        audio_rate: int = NATIVE_AETV_FS,
    ) -> Path:
        """Save decoded frames, including video supplied by a local loopback."""
        folder = self.station.settings.receive_path()
        folder.mkdir(parents=True, exist_ok=True)
        target = path or folder / time.strftime("aetv_%Y%m%d-%H%M%S.mp4")
        if audio is None:
            write_mp4(video, Path(target), self.station.require_codec().mode.fps)
        else:
            write_mp4(
                video,
                Path(target),
                self.station.require_codec().mode.fps,
                audio=audio,
                audio_rate=audio_rate,
            )
        return Path(target)
