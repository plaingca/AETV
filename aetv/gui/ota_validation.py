"""Opt-in, bounded hardware validation of the actual packaged GUI.

Invoked only with --ota-validation CONFIG.json and transmit=true in that file.
The camera boundary is fed paced RGB fixtures; the GUI, codec, radio transport,
streaming receiver and displayed-frame callback are the ordinary application.
"""

import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer

from aetv.codec import sha256_file
from aetv.config import AETV_MODES
from aetv.settings import StationSettings


def load_validation(path):
    config = json.loads(Path(path).read_text())
    if config.get("transmit") is not True:
        raise ValueError("OTA validation requires explicit transmit=true")
    gops = int(config.get("gops", 10))
    limit = 900 if config.get("stress") else 60
    if not 1 <= gops <= limit:
        raise ValueError(f"OTA validation is limited to 1–{limit} GOPs")
    selected = config.get("mode", "AC16")
    av = selected.endswith("_AV")
    settings = StationSettings(
        mode=selected.removesuffix("_AV") if av else selected,
        waveform_mode="q250_av" if selected == "Q250_AV" else "analog_av" if av else "video",
        q250_audio_model=config.get("q250_audio_model", ""),
        tx_backend=config.get("transmitter", "pluto"),
        rx_source=config.get("receiver", "rtlsdr"),
        gops=gops,
        tx_level=float(config.get("tx_level", StationSettings.tx_level)),
        torch_device=config.get("device", "cpu"),
        pluto_uri=config.get("pluto_uri", "ip:192.168.2.1"),
        quadrf_tx_host=config.get("quadrf_tx_host", "quadrf.local"),
        quadrf_rx_host=config.get("quadrf_rx_host", "quadrf.local"),
        quadrf_tx_gain=float(config.get("quadrf_tx_gain", 0)),
        quadrf_rx_gain=float(config.get("quadrf_rx_gain", 45)),
        checkpoint=config.get("checkpoint", ""),
        callsign=config.get("callsign", "N0CALL"),
        rtl_serial=config.get("rtl_serial", "1001"),
        hackrf_serial=config.get("hackrf_serial", ""),
        hackrf_tx_gain=int(config.get("hackrf_tx_gain", 0)),
        hackrf_rx_lna_gain=int(config.get("hackrf_rx_lna_gain", 16)),
        hackrf_rx_vga_gain=int(config.get("hackrf_rx_vga_gain", 16)),
        pluto_tx_gain=float(config.get("tx_gain", -30)),
        pluto_rx_gain=float(config.get("rx_gain", 30)),
        rtl_rx_gain=float(config.get("rx_gain", 37.2)),
        sdr_frequency_mhz=float(config.get("frequency_mhz", 439)),
        sdr_auto_correct=config.get("auto_correct", True),
        sdr_rx_correction_hz=float(config.get("rx_correction_hz", 0)),
        receive_dir=str(Path(config["output"]) / "received"),
        buffer_seconds=8,
        autosave=True,
        debug_capture=True,
        audio_playback_output=config.get("audio_output", ""),
        av_microphone_mix=0,
    )
    problems = settings.validate()
    if settings.tx_backend not in {"pluto", "hackrf", "quadrf"}:
        problems.append("OTA validation requires a Pluto, HackRF or QuadRF transmitter")
    if settings.waveform_mode == "q250_av" and gops % 4:
        problems.append("Q250 A/V validation needs a whole number of seconds (four GOPs per second)")
    if settings.mode == "Q250" and gops < 3:
        problems.append("Q250 OTA validation needs at least three GOPs")
    if settings.mode == "Q250" and settings.rx_source == settings.tx_backend:
        from aetv.soapy_remote import same_endpoint

        if settings.tx_backend == "pluto" or same_endpoint(settings.quadrf_tx_host, settings.quadrf_rx_host):
            problems.append("Q250 OTA validation needs separate TX and RX radios")
    if settings.tx_backend == "hackrf" and settings.rx_source == "hackrf":
        problems.append("HackRF is half duplex; OTA validation needs a separate Pluto or RTL receiver")
    if problems:
        raise ValueError("; ".join(problems))
    return config, settings


def install_validation(window, app, config):
    if config.get("stress"):
        from .ota_stress import install_stress
        return install_stress(window, app, config)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    source_path = Path(config["source"])
    mode = AETV_MODES[window.settings.mode]
    source = np.load(source_path, mmap_mode="r")[: window.settings.gops * mode.gop_frames]
    if (
        source.shape != (window.settings.gops * mode.gop_frames, mode.height, mode.width, 3)
        or source.dtype != np.uint8
    ):
        raise ValueError(f"Expected {mode.name} RGB source frames")
    started = time.monotonic()
    state = dict(
        source_sha256=sha256_file(source_path),
        packaged=bool(getattr(sys, "frozen", False)),
        radio={
            key: getattr(window.settings, key)
            for key in (
                "rx_source",
                "tx_backend",
                "tx_level",
                "sdr_frequency_mhz",
                "pluto_uri",
                "quadrf_rx_host",
                "quadrf_tx_host",
                "quadrf_rx_gain",
                "quadrf_tx_gain",
                "rtl_serial",
                "hackrf_serial",
                "hackrf_tx_gain",
                "hackrf_rx_lna_gain",
                "hackrf_rx_vga_gain",
                "pluto_tx_gain",
                "pluto_rx_gain",
                "rtl_rx_gain",
                "sdr_auto_correct",
                "sdr_rx_correction_hz",
            )
        },
        backend=None,
        input_frames=[],
        encode=[],
        decode=[],
        displayed=[],
        errors=[],
    )
    active = {
        "started": False,
        "sent": False,
        "finished": False,
        "tx_done": None,
        "drain_gops": 0,
        "screenshot_gop": None,
    }
    window.rx._errorArrived.connect(state["errors"].append)

    def record_tx_start(tx):
        if tx.phase.value == "sending" and "tx_stream_started" not in state:
            state["tx_stream_started"] = time.monotonic()

    window.tx._stateArrived.connect(record_tx_start)
    cancel = threading.Event()
    sent, received = [], []
    original_show = window.rx.preview._show_frame

    def shown(frame):
        original_show(frame)
        state["displayed"].append(time.monotonic())

    window.rx.preview._show_frame = shown

    def frames(_mode, **_kwargs):
        pending = queue.Queue(20)
        epoch = time.monotonic()

        def feed():
            for index, frame in enumerate(source):
                deadline = epoch + index / mode.fps
                if cancel.wait(max(0, deadline - time.monotonic())):
                    return
                state["input_frames"].append(
                    dict(index=index, scheduled=deadline, available=time.monotonic())
                )
                try:
                    pending.put_nowait(np.array(frame))
                except queue.Full:
                    state["errors"].append(
                        "Paced RGB input overflowed its two-second queue"
                    )
                    return

        producer = threading.Thread(
            target=feed, daemon=True, name="validation-rgb-source"
        )
        producer.start()
        try:
            for _ in source:
                yield pending.get(timeout=3)
        finally:
            cancel.set()
            producer.join(timeout=3)

    def finish(reason=""):
        if active["finished"]:
            return
        active["finished"] = True
        timer.stop()
        cancel.set()
        if reason:
            state["errors"].append(reason)
        window.tx.cancel()
        if window.tx._thread is not None:
            window.tx._thread.join(timeout=8)
        video, audio, audio_rate = window.rx.engine._received_media()
        if window.settings.waveform_mode == "q250_av":
            state["audio_frames"] = len(audio) if audio is not None else 0
            state["audio_channels"] = audio.shape[1] if audio is not None else 0
            state["audio_rate"] = audio_rate
        state.update(
            gops=window.rx.engine.state.gops,
            tx_phase=window.tx.engine.state.phase.value,
            tx_message=window.tx.engine.state.message,
            requested_gops=window.settings.gops,
            displayed_frames=len(state["displayed"]),
            playout_health=dict(window.rx.preview.health),
            tx_timings=window.tx.engine.gop_timings,
            rx_health=window.rx.engine.health,
        )
        if video is not None:
            np.save(output / "received.npy", video)
            state["received_frames"] = len(video)
            state["video_pixel_range"] = int(video.max()) - int(video.min())
        np.save(output / "sent-latents.npy", np.asarray(sent))
        np.save(output / "received-latents.npy", np.asarray(received))
        window.grab().save(str(output / "gui.png"))
        window.close()
        if len(sent) == len(received) == window.settings.gops:
            tx, rx = np.asarray(sent), np.asarray(received)
            similarity = (
                rx / np.maximum(np.linalg.norm(rx, axis=1, keepdims=True), 1e-12)
            ) @ (tx / np.maximum(np.linalg.norm(tx, axis=1, keepdims=True), 1e-12)).T
            state["latent_cosines"] = np.diag(similarity).tolist()
            state["correct_chronology"] = bool(
                np.array_equal(similarity.argmax(1), np.arange(len(tx)))
            )
        displayed = state["displayed_frames"] == len(source)
        if mode.name == "Q250":
            displayed = (state["displayed_frames"] > 0
                         and state["displayed_frames"] + state["playout_health"]["trimmed_frames"] == len(source)
                         and state.get("received_frames") == len(source)
                         and state.get("video_pixel_range", 0) > 0)
        state["passed"] = bool(
            not state["errors"]
            and state["gops"] == window.settings.gops
            and state["tx_phase"] == "done"
            and displayed
            and (window.settings.waveform_mode != "q250_av"
                 or (state["audio_channels"] == 2 and state["audio_rate"] == 48000
                     and state["audio_frames"] == window.settings.gops * 12000))
            and state.get("correct_chronology", False)
            and min(state.get("latent_cosines", [0])) > 0.8
        )
        (output / "validation.json").write_text(json.dumps(state, indent=2) + "\n")
        app.exit(0 if state["passed"] else 1)

    def poll():
        if time.monotonic() - started > window.settings.gops + 120:
            finish("GUI hardware validation watchdog expired")
            return
        if not active["started"]:
            codec = window.station.codec
            if codec is None:
                if window._last_codec_error:
                    finish(window._last_codec_error)
                return
            state["backend"], state["device"] = codec.backend, str(codec.device)
            state["runtime_notice"] = getattr(codec, "runtime_notice", "")
            state["providers"] = (
                codec._encoder_session.get_providers()
                if codec.backend == "onnxruntime"
                else []
            )
            encode, decode = codec.encode_gop, codec.decode_gop

            def record_encode(values):
                before = time.monotonic()
                z = encode(values)
                state["encode"].append(dict(start=before, end=time.monotonic()))
                sent.append(z.copy())
                return z

            def record_decode(z, weights=None):
                before = time.monotonic()
                result = decode(z, weights)
                state["decode"].append(dict(start=before, end=time.monotonic()))
                received.append(z.copy())
                return result

            codec.encode_gop, codec.decode_gop = record_encode, record_decode
            active["started"] = True
            window.tx.engine._camera_frames = frames
            window.tx.cam_radio.setChecked(True)
            if not window.rx.start():
                finish(window.rx.status.text())
                return
            return
        if not active["sent"]:
            # Listen opens the remote radio asynchronously. Start the timed
            # source when RX has samples, including with a low-latency sender.
            if mode.name == "Q250" and not window.rx.engine.health.get("captured_iq_samples"):
                if state["errors"]:
                    finish()
                return
            active["sent"] = True
            window.tx.send()
            return
        if not window.tx.transmitting() and window.tx.engine.state.phase.value in {
            "done",
            "failed",
            "cancelled",
        }:
            # A brief gap in the preview queue can occur while DirectML is
            # decoding the next GOP. Let receive progress renew the drain time.
            gops = window.rx.engine.state.gops
            if active["tx_done"] is None or (mode.name == "Q250" and gops != active["drain_gops"]):
                active["tx_done"] = time.monotonic()
                active["drain_gops"] = gops
            if (
                time.monotonic() - active["tx_done"] > 4
                and not window.rx.preview._frames
            ):
                finish()
        gop = window.rx.engine.state.gops
        if (
            gop
            and gop % 5 == 0
            and active["screenshot_gop"] != gop
            and window.tx.transmitting()
        ):
            active["screenshot_gop"] = gop
            window.grab().save(str(output / "gui-live.png"))

    timer = QTimer(window)
    timer.timeout.connect(poll)
    timer.start(100)
    window._validation_timer = timer
