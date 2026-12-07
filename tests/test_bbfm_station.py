from collections import deque
from itertools import chain
import struct
import subprocess
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from aetv import bbfm
from aetv import bbfm_serial as wire
from aetv import bbfm_station as station
from aetv.bbfm_inference import select_provider
from aetv.bbfm_station import FMDiscriminator, IQ_RATE, TUNE_OFFSET
from aetv.ffmpeg import ffmpeg_executable


@pytest.mark.parametrize("media", ["recording.wav", "voice keyer.mp4"])
def test_keyer_reads_audio_from_media(monkeypatch, tmp_path, media):
    path = tmp_path / media
    inputs = ["-f", "lavfi", "-i", "sine=frequency=440:duration=0.5:sample_rate=22050"]
    if path.suffix == ".mp4":
        inputs += ["-f", "lavfi", "-i", "color=s=16x16:d=0.5", "-c:v", "mpeg4", "-c:a", "alac"]
    subprocess.run([ffmpeg_executable(), "-loglevel", "error", *inputs, "-ac", "2", str(path)], check=True)
    bench = station.Station()
    settings = station.StationSettings("", frequency_hz=432750000, tx_source="pluto")
    def capture(active, released, aborted, notify, *, speech):
        assert active is settings and not released() and not aborted()
        audio = np.concatenate(list(speech))
        assert audio.dtype == np.float32 and audio.shape == (24000,)
        assert np.fft.rfftfreq(len(audio), 1 / 48000)[abs(np.fft.rfft(audio)).argmax()] == 440
        return 4000
    monkeypatch.setattr(bench, "transmit", capture)
    assert bench.transmit_file(settings, path, lambda: False, lambda _: None) == 4000


@pytest.mark.parametrize("route,cancel", [("dm32", False), ("dm32", True), ("pluto", False)])
def test_keyer_preserves_sample_order_across_overs(monkeypatch, tmp_path, route, cancel):
    from scipy.io import wavfile
    path = tmp_path / "long.wav"
    expected = np.random.default_rng(492).uniform(-.2, .2, 31 * station.VOICE_RATE).astype(np.float32)
    wavfile.write(path, station.VOICE_RATE, expected)
    overs = []
    cancelled = Event()
    bench = station.Station()
    def capture(settings, released, aborted, notify, *, speech):
        overs.append(np.concatenate(list(speech)))
        if cancel:
            cancelled.set()
        return len(overs[-1]) // 6
    monkeypatch.setattr(bench, "transmit", capture)
    bench.transmit_file(station.StationSettings("", tx_source=route), path, cancelled.is_set, lambda _: None)
    assert len(overs) == (2 if route == "dm32" and not cancel else 1)
    if route == "dm32":
        assert all(len(over) <= station.MAX_SPEECH_SECONDS * station.VOICE_RATE for over in overs)
    actual = np.concatenate(overs)
    np.testing.assert_equal(actual, expected[:len(actual)] if cancel else expected)


@pytest.mark.parametrize("kind", ["missing", "corrupt", "video-only"])
def test_keyer_rejects_unusable_media_before_tx(monkeypatch, tmp_path, kind):
    path = tmp_path / "clip.mp4"
    if kind == "corrupt":
        path.write_bytes(b"invalid")
    elif kind == "video-only":
        subprocess.run([ffmpeg_executable(), "-loglevel", "error", "-f", "lavfi", "-i", "color=s=16x16:d=0.1",
                        "-an", "-c:v", "mpeg4", str(path)], check=True)
    bench = station.Station()
    monkeypatch.setattr(bench, "transmit", lambda *_args, **_kwargs: pytest.fail("unexpected TX"))
    with pytest.raises(station.KeyerMediaError, match="clip.mp4"):
        bench.transmit_file(station.StationSettings(""), path, lambda: False, lambda _: None)


def test_cancelling_during_file_preparation_reaps_decoder_without_tx(monkeypatch, tmp_path):
    from scipy.io import wavfile
    path = tmp_path / "announcement.wav"
    wavfile.write(path, 48000, np.zeros(48000, np.float32))
    cancelled = Event()
    processes = []
    popen = subprocess.Popen

    def start_decoder(command, **options):
        # Real-time input keeps the child alive until the preparation is cancelled.
        child = popen([command[0], "-re", *command[1:]], **options)
        processes.append(child)
        cancelled.set()
        return child

    binary = ffmpeg_executable()
    monkeypatch.setattr(station, "ffmpeg_executable", lambda: binary)
    monkeypatch.setattr(station.subprocess, "Popen", start_decoder)
    bench = station.Station()
    monkeypatch.setattr(bench, "transmit", lambda *_args, **_kwargs: pytest.fail("unexpected TX"))
    assert bench.transmit_file(station.StationSettings(""), path, cancelled.is_set, lambda _: None) == 0
    assert len(processes) == 1 and processes[0].poll() is not None


def test_pluto_tx_fm_roundtrip_and_powerdown(monkeypatch):
    power = SimpleNamespace(value="1")
    sent = []

    class Radio:
        _ctrl = SimpleNamespace(find_channel=lambda *args: SimpleNamespace(attrs={"powerdown": power}))

        def tx(self, block):
            assert len(block) == 240000
            if power.value == "0":
                sent.append(block)

        def disable_dds(self):
            pass

        def tx_destroy_buffer(self):
            self.closed = True

    radio = Radio()
    monkeypatch.setattr(station, "open_pluto", lambda _: radio)
    settings = station.StationSettings("", frequency_hz=432750000, tx_source="pluto", pluto_tx_correction=6000)
    t = np.arange(2823)
    pcm = np.rint(76 * np.sin(2 * np.pi * t * 575 / 8000)).astype(np.int8)
    chunks = (part.tobytes() for part in np.array_split(pcm, 13))
    assert station._pluto_tx(chunks, settings, lambda: False, lambda _: None) == len(pcm)
    assert radio.tx_lo == 432656000 and radio.tx_cyclic_buffer is False
    assert power.value == "1" and radio.closed and radio.tx_hardwaregain_chan0 == -89.75
    rx = FMDiscriminator(station.PLUTO_OFFSET, fullscale_hz=2600, rate=station.PLUTO_RATE)
    audio = np.frombuffer(b"".join(rx.feed_iq(block / 2048) for block in sent[:4]), np.int8)
    # The FIRs add fixed delay; phase and amplitude must survive every DMA boundary.
    from scipy.signal import correlate, correlation_lags
    lag = correlation_lags(len(audio), len(pcm))[np.argmax(correlate(audio.astype(float), pcm.astype(float)))]
    assert 0 <= lag < 180
    assert np.corrcoef(audio[lag + 100:lag + len(pcm) - 100], pcm[100:-100])[0, 1] > .99


def test_pluto_failed_write_still_unkeys(monkeypatch):
    power = SimpleNamespace(value="1")
    def fail_when_keyed(_):
        if power.value == "0":
            raise OSError("USB lost")
    radio = SimpleNamespace(_ctrl=SimpleNamespace(find_channel=lambda *_: SimpleNamespace(attrs={"powerdown": power})),
                            tx=fail_when_keyed, disable_dds=lambda: None, tx_destroy_buffer=lambda: None)
    monkeypatch.setattr(station, "open_pluto", lambda _: radio)
    with pytest.raises(OSError, match="USB lost"):
        station._pluto_tx([bytes(800)], station.StationSettings("", frequency_hz=440140000), lambda: False, lambda _: None)
    assert power.value == "1" and radio.tx_hardwaregain_chan0 == -89.75


def test_discriminator_recovers_modem_across_unaligned_usb_reads():
    rng = np.random.default_rng(14)
    latents = rng.normal(0, .32, size=(6, bbfm.LATENT_FRAMES, bbfm.LATENT_DIM))
    profile = bbfm.SPECTRAL_TIGHT_PROTECTION
    transmitter = bbfm.Transmitter(drive=.82, protection=profile)
    source = b"".join(chain((bytes(800),), map(transmitter.block, latents),
                            (transmitter.finish(), bytes(800))))
    # The test waveform uses the frequency deviation represented by a
    # typical pulse train received through the DM32 TX RAM path.
    audio = np.frombuffer(source, np.int8).astype(np.float64) / 127
    time = np.arange(audio.size * 128)
    deviation = 3500 * np.interp(time / 128, np.arange(audio.size), audio)
    angle = 2 * np.pi / IQ_RATE * np.cumsum(deviation + TUNE_OFFSET)
    iq = np.empty(2 * len(time), np.uint8)
    iq[0::2] = np.rint(127.5 + 95 * np.cos(angle)).astype(np.uint8)
    iq[1::2] = np.rint(127.5 + 95 * np.sin(angle)).astype(np.uint8)

    detector = FMDiscriminator()
    receiver = bbfm.PassbandReceiver(protection=profile)
    decoded = deque(maxlen=len(latents))
    for start in range(0, len(iq), 31_306):
        pcm = detector.feed(iq[start:start + 31_306].tobytes())
        decoded.extend(block.coordinates for block in receiver.push_blocks(pcm))
    assert receiver.stats.frames == len(latents) * bbfm.FRAMES
    assert receiver.stats.erased == 0
    assert len(decoded) == len(latents)
    assert np.mean((np.asarray(decoded) - latents) ** 2) < .02


def test_dm32_tune_waits_for_readback_and_rejects_split_tx(monkeypatch):
    cable = object.__new__(wire.Cable)
    old = {"rx_hz": "440140000", "tx_hz": "440140000"}
    target = {"rx_hz": "432750000", "tx_hz": "432750000"}
    replies = iter([old, old, target, {**target, "tx_hz": "437750000"}])
    monkeypatch.setattr(cable, "_core_view", lambda: next(replies))
    commands = []

    def exchange(command, payload):
        commands.append((command, payload))
        return b"\x00"

    monkeypatch.setattr(cable, "_exchange", exchange)
    cable.tune(432_750_000)
    with pytest.raises(OSError, match="simplex"):
        cable.tune(432_750_000, transmit=True)
    assert commands == [(wire.RADIO, struct.pack("<BI", wire.VFO_SET, 432_750_000))]


def test_dm32_rejects_acknowledged_tune_without_frequency_change(monkeypatch):
    cable = object.__new__(wire.Cable)
    monkeypatch.setattr(cable, "_exchange", lambda *_: b"\x00")
    monkeypatch.setattr(cable, "_core_view", lambda: {"rx_hz": "440140000", "tx_hz": "440140000"})
    ticks = iter([0., 2.])
    monkeypatch.setattr(wire.time, "monotonic", lambda: next(ticks))
    with pytest.raises(OSError, match="did not tune"):
        cable.tune(432_750_000)


def test_provider_preference_and_explicit_failure():
    providers = ["CPUExecutionProvider", "DmlExecutionProvider"]
    ort = type("ORT", (), {"get_available_providers": staticmethod(lambda: providers)})
    assert select_provider(ort, "auto") == "DmlExecutionProvider"
    assert select_provider(ort, "cpu") == "CPUExecutionProvider"
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider is unavailable"):
        select_provider(ort, "cuda")


def test_decoder_output_padding_preserves_samples_and_weights(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from aetv.bbfm_inference import normalize_decoder_padding, session_for
    h = onnx.helper
    weights = np.arange(20, dtype=np.float32).reshape(2, 1, 10) / 20
    node = h.make_node("ConvTranspose", ["x", "w"], ["y"], pads=[3, 3], strides=[5], output_padding=[1])
    graph = h.make_graph([node], "decoder", [h.make_tensor_value_info("x", 1, [1, 2, 7])],
                         [h.make_tensor_value_info("y", 1, [1, 1, 35])], [onnx.numpy_helper.from_array(weights, "w")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    path = tmp_path / "decoder.onnx"
    onnx.save(model, path)
    x = {"x": np.random.default_rng(9).normal(size=(1, 2, 7)).astype(np.float32)}
    expected = session_for(ort, path, "CPUExecutionProvider").run(None, x)[0]
    if "DmlExecutionProvider" in ort.get_available_providers():
        # A Windows runner can have the DirectML wheel and no DirectX adapter.
        # Probe with a separate trivial graph so a decoder failure still fails the test.
        probe = h.make_model(h.make_graph([h.make_node("Relu", ["x"], ["y"])], "device",
                             [h.make_tensor_value_info("x", 1, [1])], [h.make_tensor_value_info("y", 1, [1])]),
                             opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        device = ort.InferenceSession(probe.SerializeToString(), options, providers=["DmlExecutionProvider"])
        if "DmlExecutionProvider" in device.get_providers():
            dml = session_for(ort, path, "DmlExecutionProvider")
            np.testing.assert_allclose(dml.run(None, x)[0], expected, atol=1e-5)
    assert normalize_decoder_padding(model) and not normalize_decoder_padding(model)
    onnx.save(model, path)
    np.testing.assert_allclose(session_for(ort, path, "CPUExecutionProvider").run(None, x)[0], expected)


def test_keyer_stereo_downmix_keeps_full_scale_in_range(monkeypatch, tmp_path):
    from scipy.io import wavfile
    path = tmp_path / "dual-mono.wav"
    mono = (.95 * np.sin(np.arange(4800) * .05)).astype(np.float32)
    wavfile.write(path, 48000, np.column_stack([mono, mono]))
    bench = station.Station()
    def capture(*args, speech):
        np.testing.assert_allclose(np.concatenate(list(speech)), mono, atol=1e-6)
        return len(mono)
    monkeypatch.setattr(bench, "transmit", capture)
    assert bench.transmit_file(station.StationSettings(""), path, lambda: False, lambda _: None) == len(mono)


def test_rtl_transfer_stall_retries_in_sync_and_marks_discontinuity(monkeypatch):
    from aetv import bbfm_station as station

    routes = []

    def stream(settings, stopped, notify, *, synchronous, monitor=None):
        routes.append(synchronous)
        if not synchronous:
            yield b"earlier samples"
            raise station._RTLStall()
        yield b"samples after retry"

    monkeypatch.setattr(station, "_rtl_stream", stream)
    messages = []
    assert list(station._rtl_pcm(None, lambda: False, messages.append)) == [
        b"earlier samples", None, b"samples after retry",
    ]
    assert routes == [False, True]
    assert "synchronous" in messages[0]


def test_tx_refusal_explains_matching_channel_and_low_power(monkeypatch):
    from contextlib import nullcontext

    import serial

    from aetv import bbfm_station as station
    from aetv.bbfm_serial import OPEN_TIMED, StatusError

    monkeypatch.setattr(serial, "Serial", lambda *_args, **_kw: nullcontext(object()))
    monkeypatch.setattr(station, "Cable", lambda _port: object())
    with pytest.raises(OSError, match="wide FM simplex, the exact frequency, and lowest power"):
        with station.open_cable("test"):
            raise StatusError(OPEN_TIMED, 7)


def bypass_report(flags, *, rf_active=0xc700, rf_restored=0xc000):
    return b"\0" + struct.pack("<BHHHIII", flags, 0xc000, rf_active, rf_restored, 0x58, 0x18, 0x58)


AVAILABLE = bypass_report(wire.BYPASS_AVAILABLE)
ACTIVE = bypass_report(wire.BYPASS_AVAILABLE | wire.BYPASS_ACTIVE)
RESTORED = bypass_report(wire.BYPASS_AVAILABLE | wire.BYPASS_RESTORED)
IDLE_STATUS = bytes(6)
RX_STATUS = b"\0\1" + bytes(4)
SAMPLES = b"\0\0\0" + bytes(800)


class ScriptedCable:
    """The station uses its actual Cable framing and each raw operation in order."""

    def __init__(self, steps):
        self.steps = deque([(wire.INFO, b"\0FM25\x02"), (wire.RX_FLAT_INFO, b"\0RXF\x01"), *steps])
        self.reply = b""
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True
        assert not self.steps
        assert not self.reply

    def write(self, message):
        cmd, seq, size, op = struct.unpack_from("<BBHB", message, 2)
        assert cmd == wire.COMMAND
        assert size == len(message) - 8
        assert message[-2:] == wire._crc(message[2:-2])
        assert message[7:-2] == (b"\x03" if op in (wire.OPEN_RX, wire.OPEN_RX_BYPASS) else b"")
        if op == wire.READ and self.steps[0][0] == wire.STOP:
            answer = bytes(3)
        else:
            expected, answer = self.steps.popleft()
            assert op == expected
        bad_crc = answer is None
        answer = AVAILABLE if bad_crc else answer
        frame = struct.pack("<BBH", cmd | 0x80, seq, len(answer)) + answer
        self.reply = b"\xa5\x5a" + frame + (b"!!" if bad_crc else wire._crc(frame))
        return len(message)

    def read(self, count):
        data, self.reply = self.reply[:count], self.reply[count:]
        return data


@pytest.fixture
def listen_on_cable(monkeypatch):
    import serial

    class Decoder:
        provider = "CPUExecutionProvider"

        def reset(self):
            pass

        def receive(self, chunks, report, *, on_burst_end=None, pcm_tracking=False):
            assert pcm_tracking == (report is not None)
            for _ in chunks:
                pass
            return iter(())

    class Speaker:
        health = dict(starvations=0, dropped_blocks=0)

        def end_burst(self):
            pass

        def __init__(self, *_args, **_kwargs):
            pass

        def check(self):
            pass

        def close(self, *, drain):
            pass

    def run(steps, *, observations=1, mode="kvae", stop_on_active=False):
        stop = Event()
        port = ScriptedCable(steps)
        messages, equalizers, gaps = [], [], []
        monkeypatch.setattr(serial, "Serial", lambda *_args, **_kwargs: port)
        original = station.Station._receive

        def decode(model, chunks, receiver, *, voice_eq, on_burst_end=None):
            equalizers.append(receiver._pilot_equalizer)
            return model.receive(chunks, None)

        def observe(chunks):
            for chunk in chunks:
                gaps.append(chunk is None)
                if len(gaps) == observations:
                    stop.set()
                yield chunk

        def tracked(self, settings, model, chunks, report, **kwargs):
            yield from original(self, settings, model, observe(chunks), report, **kwargs)

        def notify(message):
            messages.append(message)
            if stop_on_active and "bypass active" in message:
                stop.set()

        monkeypatch.setattr(station.Station, "_mode", lambda *_args: Decoder())
        monkeypatch.setattr(station.Station, "_receive", tracked)
        monkeypatch.setattr(station, "decode_stream", decode)
        monkeypatch.setattr(station, "AudioPlaybackStream", Speaker)
        settings = station.StationSettings("", port="test-cable", radio_gain=3, mode=mode, dm32_pilot_mmse=True)
        assert list(station.Station().listen(settings, stop.is_set, notify, lambda _: None)) == []
        assert port.closed
        return messages, equalizers, gaps

    return run


def raw_open():
    return [(wire.OPEN_RX_BYPASS, b"\0"), (wire.STATUS, RX_STATUS), (wire.RX_BYPASS_INFO, ACTIVE)]


def raw_close(*, report=RESTORED):
    return [(wire.STOP, b"\0"), (wire.STATUS, IDLE_STATUS), (wire.RX_BYPASS_INFO, report)]


@pytest.mark.parametrize("mode", ["kvae", "rade"])
def test_station_enables_bypass_for_both_modes_and_skips_legacy_mmse(listen_on_cable, mode):
    # Radio service can report idle before the register restore has finished.
    delayed_restore = raw_close(report=ACTIVE) + [(wire.STATUS, IDLE_STATUS), (wire.RX_BYPASS_INFO, RESTORED)]
    messages, equalizers, gaps = listen_on_cable(
        [(wire.RX_BYPASS_INFO, AVAILABLE), *raw_open(), (wire.READ, SAMPLES), *delayed_restore], mode=mode)
    assert "BK4819 filter bypass active" in messages[-1]
    assert equalizers == ([None] if mode == "kvae" else [])
    assert gaps == [False]


@pytest.mark.parametrize("report", [b"\x02", b"\x04", b"\0" + bytes(19)])
def test_station_uses_legacy_rx_and_mmse_on_verified_unsupported_hardware(listen_on_cable, report):
    messages, equalizers, gaps = listen_on_cable([
        (wire.RX_BYPASS_INFO, report), (wire.OPEN_RX, b"\0"), (wire.STATUS, RX_STATUS),
        (wire.READ, SAMPLES), (wire.STOP, b"\0")])
    assert "Legacy RX" in messages[-1]
    assert isinstance(equalizers[0], station.PilotMMSE)
    assert gaps == [False]


@pytest.mark.parametrize("report, error", [
    (None, "reply CRC"),
    (b"\0\x01", "report length"),
    (b"\0\x02" + bytes(18), "report flags"),
    (b"\x02\x00", "error reply"),
    (b"\x07", "status 7"),
])
def test_station_does_not_fallback_on_failed_bypass_probe(listen_on_cable, report, error):
    with pytest.raises(OSError, match=error):
        listen_on_cable([(wire.RX_BYPASS_INFO, report)])


def test_station_does_not_fallback_when_bypass_open_is_refused(listen_on_cable):
    with pytest.raises(OSError, match="refused RX filter bypass"):
        listen_on_cable([(wire.RX_BYPASS_INFO, AVAILABLE), (wire.OPEN_RX_BYPASS, b"\x07"),
                         (wire.OPEN_RX_BYPASS, b"\x07")])


def test_station_retries_open_if_previous_tx_is_releasing(listen_on_cable):
    messages, equalizers, _ = listen_on_cable([
        (wire.RX_BYPASS_INFO, AVAILABLE), (wire.OPEN_RX_BYPASS, b"\x07"), *raw_open(),
        (wire.READ, SAMPLES), *raw_close()])
    assert "BK4819 filter bypass active" in messages[-1]
    assert equalizers == [None]


def test_station_stops_bypass_if_open_acknowledgement_is_corrupted(listen_on_cable):
    with pytest.raises(OSError, match="reply CRC"):
        listen_on_cable([(wire.RX_BYPASS_INFO, AVAILABLE), (wire.OPEN_RX_BYPASS, None), *raw_close()])


def test_station_stops_bypass_if_active_register_readback_fails(listen_on_cable):
    open_steps = raw_open()
    open_steps[-1] = (wire.RX_BYPASS_INFO, bypass_report(3, rf_active=0xc300))
    with pytest.raises(OSError, match="bypass failed readback"):
        listen_on_cable([(wire.RX_BYPASS_INFO, AVAILABLE), *open_steps, *raw_close()])


def test_station_surfaces_unconfirmed_restore_even_on_cancel(listen_on_cable):
    with pytest.raises(OSError, match="restoration could not be confirmed"):
        listen_on_cable([(wire.RX_BYPASS_INFO, AVAILABLE), *raw_open(), *raw_close(report=AVAILABLE)],
                        stop_on_active=True)


def test_station_reacquires_after_retune_without_mixing_pcm_routes(listen_on_cable):
    messages, equalizers, gaps = listen_on_cable([
        (wire.RX_BYPASS_INFO, AVAILABLE), *raw_open(),
        (wire.READ, SAMPLES), (wire.READ, b"\x07"), (wire.STATUS, IDLE_STATUS), *raw_close(),
        (wire.OPEN_RX_BYPASS, b"\x07"), *raw_open(), (wire.READ, SAMPLES), *raw_close()],
        observations=3)
    assert equalizers == [None]
    assert gaps == [False, True, False]
    assert any("Waiting for idle wide FM" in msg for msg in messages)
    assert sum("bypass active" in msg for msg in messages) == 2
