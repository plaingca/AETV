import asyncio
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from aetv.kiwi import (
    IQ_GPS_HEADER,
    SND_FLAG_COMPRESSED,
    SND_FLAG_LITTLE_ENDIAN,
    _IMA_INDEX_ADJUST_TABLE,
    _IMA_STEP_SIZE_TABLE,
    AudioToPassband,
    ImaAdpcmDecoder,
    IqToPassband,
    KiwiCapture,
    KiwiPermanentError,
    KiwiReceiver,
    _decode_snd_audio,
    _decode_snd_iq,
    _FractionalResampler,
    _clear_redirect_cache,
    great_circle_km,
    normalize_kiwi_host,
    parse_directory,
    probe_receiver,
    check_receiver_connection,
)
from aetv.gui.rx_panel import ReceivePanel
from aetv.ringbuffer import RingBuffer
from aetv.settings import StationSettings


def test_receiverbook_directory_is_parsed_without_global_probing():
    blob = '''
    <script>var receivers = [{
      "label": "British Columbia",
      "location": {"coordinates": [-120.38, 50.70], "type": "Point"},
      "receivers": [{
        "label": "VE7 test Kiwi", "version": "1.902.0",
        "url": "http://ve7.example:8073/", "type": "KiwiSDR"
      }]
    }];</script>
    '''
    radios = parse_directory(blob)
    assert len(radios) == 1
    assert radios[0].host == "ve7.example:8073"
    assert radios[0].lat == 50.70
    assert radios[0].lon == -120.38


def test_canonical_kiwi_directory_metadata_is_parsed_without_probing():
    blob = '''
    var kiwisdr_com = [{
      "status": "active", "offline": "no", "name": "VE7FSR KiwiSDR",
      "users": "1", "users_max": "4", "ext_api": "3",
      "gps": "(49.123, -122.456)", "loc": "South Surrey, BC",
      "url": "http://ve7fsr.dyndns-home.com:8073"
    },];
    '''
    radios = parse_directory(blob)
    assert len(radios) == 1
    assert radios[0].host == "ve7fsr.dyndns-home.com:8073"
    assert radios[0].ext_api == 3
    assert radios[0].free == 3
    assert radios[0].usable


def test_canonical_directory_rejects_impossible_operator_coordinates():
    blob = '''
    var kiwisdr_com = [{
      "offline": "no", "name": "bad GPS", "users": "0", "users_max": "8",
      "ext_api": "4", "gps": "(48.555999, 3555999.000000)",
      "loc": "France", "url": "http://bad.example:8073"
    },];
    '''
    assert parse_directory(blob) == []


def test_live_probe_rejects_impossible_operator_coordinates(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return (
                b"gps=(48.555999, 3555999.000000)\nusers=0\nusers_max=8\n"
                b"ext_api=4\noffline=no\n"
            )

    monkeypatch.setattr("aetv.kiwi.urllib.request.urlopen", lambda *_args, **_kwargs: Response())
    assert probe_receiver("bad.example:8073") is None


def test_live_probe_retains_websocket_capable_redirect_host(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return "http://21264.proxy2.kiwisdr.com:8073/status"

        def read(self):
            return (
                b"gps=(49.25, -123.10)\nusers=0\nusers_max=8\n"
                b"ext_api=4\noffline=no\n"
            )

    monkeypatch.setattr(
        "aetv.kiwi.urllib.request.urlopen", lambda *_args, **_kwargs: Response()
    )

    receiver = probe_receiver("21264.proxy.kiwisdr.com:8073")

    assert receiver is not None
    assert receiver.host == "21264.proxy2.kiwisdr.com:8073"


def test_capture_opens_snd_socket_on_resolved_proxy_host(monkeypatch):
    receiver = KiwiReceiver(
        "21264.proxy2.kiwisdr.com:8073",
        lat=49.25,
        lon=-123.1,
        ext_api=4,
        users_max=8,
        free=8,
        offline="no",
    )
    monkeypatch.setattr("aetv.kiwi.probe_receiver", lambda *_args: receiver)
    capture = KiwiCapture(
        "21264.proxy.kiwisdr.com:8073", 7.088, 1600, 8000, ring=None
    )
    opened = []

    async def open_uri(_websockets, uri):
        opened.append(uri)

    capture._session_uri = open_uri

    asyncio.run(capture._session())

    assert opened[0].startswith("ws://21264.proxy2.kiwisdr.com:8073/")
    assert capture.status.host == "21264.proxy2.kiwisdr.com:8073"


def test_pasted_kiwi_urls_are_normalized_for_websocket_use():
    assert normalize_kiwi_host("http://207.102.144.154:8073/") == "207.102.144.154:8073"
    assert normalize_kiwi_host("https://ve7fsr.dyndns-home.com/") == "https://ve7fsr.dyndns-home.com"
    assert normalize_kiwi_host("http://websdr.sm7iun.se/") == "websdr.sm7iun.se:80"
    assert normalize_kiwi_host("http://21264.proxy.kiwisdr.com") == "21264.proxy.kiwisdr.com:8073"
    assert normalize_kiwi_host("ve7fsr.dyndns-home.com:8073") == "ve7fsr.dyndns-home.com:8073"
    assert normalize_kiwi_host("ve7fsr.dyndns-home.com") == "ve7fsr.dyndns-home.com:8073"
    assert normalize_kiwi_host("https://ve7fsr.dyndns-home.com") == "https://ve7fsr.dyndns-home.com"


def test_kiwi_iq_network_samples_are_big_endian():
    interleaved = np.array([16384, -8192, -32768, 32767], dtype=np.int16)
    iq = _decode_snd_iq(interleaved.astype(">i2").tobytes())
    assert np.allclose(iq.real, [0.5, -1.0])
    assert np.allclose(iq.imag, [-0.25, 32767 / 32768])
    assert IQ_GPS_HEADER == 10


def test_fractional_kiwi_clock_is_streamed_without_second_long_batches():
    rate = 11998.881265
    converter = IqToPassband(rate, 24000, -5000)
    outputs = []
    phase = 0.0
    for _ in range(48):
        n = np.arange(512)
        # A 1 kHz USB tone appears at -4 kHz in IQ centred 5 kHz up.
        iq = np.exp(1j * (phase - 2 * np.pi * 4000 * n / rate))
        phase = float((phase - 2 * np.pi * 4000 * 512 / rate) % (2 * np.pi))
        outputs.append(converter(iq))
    nonempty = [chunk for chunk in outputs if len(chunk)]
    assert nonempty
    assert len(nonempty[0]) < 1200  # no former 24k-sample startup batch
    audio = np.concatenate(nonempty)
    assert len(audio) > 47000
    spectrum = np.abs(np.fft.rfft(audio[-24000:] * np.hanning(24000)))
    peak_hz = int(np.argmax(spectrum))
    assert abs(peak_hz - 1000) <= 1


def test_fractional_resampler_is_independent_of_tiny_chunk_boundaries():
    samples = np.random.default_rng(47).standard_normal(12000)
    whole = _FractionalResampler(7999.272, 8000)(samples)
    resampler = _FractionalResampler(7999.272, 8000)
    pieces = []
    start = 0
    for size in [1, 0, 2, 1, 7, 512] * 24:
        pieces.append(resampler(samples[start:start + size]))
        start += size
    pieces.append(resampler(samples[start:]))
    split = np.concatenate(pieces)
    assert len(split) == len(whole)
    assert np.allclose(split, whole, atol=1e-10)


def test_kiwi_tune_finishes_with_keepalive_without_deprecated_override():
    class FakeSocket:
        def __init__(self):
            self.sent = []

        async def send(self, message):
            self.sent.append(message)

    socket = FakeSocket()
    capture = KiwiCapture("kiwi.example:8073", 7.2, 5000, 24000, ring=None)
    asyncio.run(capture._tune(socket, 11998.881265))
    assert not any("OVERRIDE inactivity_timeout" in message for message in socket.sent)
    assert any(message.startswith("SET mod=iq ") for message in socket.sent)
    assert any(message.startswith("SET agc=0 ") for message in socket.sent)
    assert "SET compression=0" in socket.sent
    assert socket.sent[-1] == "SET keepalive"


def test_browser_only_kiwi_reports_external_api_error(monkeypatch):
    receiver = KiwiReceiver(
        "browser-only.example:8073",
        ext_api=0,
        users=1,
        users_max=4,
        free=3,
        offline="no",
    )
    monkeypatch.setattr("aetv.kiwi.probe_receiver", lambda *_args: receiver)
    capture = KiwiCapture(
        receiver.host, 7.13, 1600, 8000, ring=None
    )
    with pytest.raises(RuntimeError, match="external API is disabled"):
        asyncio.run(capture._session())


def test_typing_kiwi_host_pins_manual_selection():
    class Toggle:
        checked = True

        def setChecked(self, checked):
            self.checked = checked

    class TextWidget:
        text = ""
        style = ""

        def setText(self, text):
            self.text = text

        def setStyleSheet(self, style):
            self.style = style

    class ReceiverList:
        index = 0

        def setCurrentIndex(self, index):
            self.index = index

    toggle = Toggle()
    status = TextWidget()
    recommendation = TextWidget()
    receiver_list = ReceiverList()
    panel = SimpleNamespace(
        auto_kiwi=toggle,
        _kiwi_force_auto=True,
        _recommended_receiver=object(),
        station=SimpleNamespace(
            settings=SimpleNamespace(kiwi_auto_select=True)
        ),
        listening=lambda: False,
        status=status,
        kiwi_list=receiver_list,
        kiwi_recommendation=recommendation,
    )
    panel._show_manual_kiwi = lambda host: ReceivePanel._show_manual_kiwi(
        panel, host
    )
    ReceivePanel._on_manual_kiwi_host_edited(panel, "108.180.193.61:8073")
    assert not toggle.checked
    assert not panel._kiwi_force_auto
    assert panel._recommended_receiver is None
    assert not panel.station.settings.kiwi_auto_select
    assert receiver_list.index == -1
    assert "108.180.193.61:8073" in recommendation.text
    assert "will not replace it" in recommendation.text
    assert "manual Kiwi pinned" in status.text


def test_manual_kiwi_tx_dial_keeps_flex_frequency_aligned():
    emitted = []
    panel = SimpleNamespace(
        kiwi_dial=SimpleNamespace(value=lambda: 7.13),
        station=SimpleNamespace(
            settings=SimpleNamespace(kiwi_dial_mhz=21.088, freq_mhz=21.088)
        ),
        dialFrequencyChanged=SimpleNamespace(emit=emitted.append),
        _emit_dial_frequency=lambda freq: panel.dialFrequencyChanged.emit(float(freq)),
        _recommended_receiver=object(),
        auto_kiwi=SimpleNamespace(isChecked=lambda: False),
        source=SimpleNamespace(currentData=lambda: "kiwi"),
    )
    ReceivePanel._on_kiwi_dial_changed(panel)
    assert panel.station.settings.kiwi_dial_mhz == 7.13
    assert panel.station.settings.freq_mhz == 7.13
    assert emitted == [7.13]
    assert panel._recommended_receiver is None


def test_list_audio_devices_windows_uses_create_no_window(monkeypatch):
    import json
    import subprocess
    from aetv import audio_io

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps([
                {
                    "index": 0,
                    "name": "Speakers",
                    "channels": 2,
                    "default_samplerate": 48000.0,
                    "is_default": True,
                }
            ]),
        )

    monkeypatch.setattr(audio_io.os, "name", "nt")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(audio_io, "_audio_helper_command", lambda: ["AETV-Audio.exe"])
    monkeypatch.setattr(audio_io.subprocess, "run", fake_run)

    devices = audio_io.list_audio_devices("output")

    assert len(devices) == 1
    assert calls[0][0] == ["AETV-Audio.exe", "--audio-probe", "output"]
    assert calls[0][1]["creationflags"] == 0x08000000


def test_rf_pair_selector_retains_current_path_when_all_candidates_are_bad():
    class Widget:
        text = ""
        enabled = True

        def setText(self, text):
            self.text = text

        def setStyleSheet(self, _style):
            pass

        def setEnabled(self, enabled):
            self.enabled = enabled

    messages = []
    settings = SimpleNamespace(kiwi_host="manual.example:8073", kiwi_dial_mhz=7.088)
    panel = SimpleNamespace(
        find_button=Widget(),
        start_button=Widget(),
        listening=lambda: False,
        station=SimpleNamespace(codec=object(), settings=settings),
        status=Widget(),
        kiwi_recommendation=Widget(),
        logMessage=SimpleNamespace(emit=messages.append),
        _start_after_kiwi_pick=True,
    )
    receiver = KiwiReceiver("bad.example:8073", loc="Bad path")
    estimate = SimpleNamespace(calibrated_snr_db=5.9)
    ReceivePanel._on_rf_pairs(panel, [(receiver, 21.088, estimate)], "", "test")
    assert settings.kiwi_host == "manual.example:8073"
    assert settings.kiwi_dial_mhz == 7.088
    assert not panel._start_after_kiwi_pick
    assert "no viable AETV path" in panel.status.text
    assert messages == [panel.status.text]


def test_legacy_firmware_missing_ext_api_is_usable_in_directory_and_probe(monkeypatch):
    blob = '''
    var kiwisdr_com = [{
      "status": "active", "offline": "no", "name": "Legacy v1.707 Kiwi",
      "users": "1", "users_max": "4",
      "gps": "(48.10, -122.20)", "loc": "Marysville, WA",
      "url": "http://22050.proxy.kiwisdr.com"
    },];
    '''
    radios = parse_directory(blob)
    assert len(radios) == 1
    assert radios[0].host == "22050.proxy.kiwisdr.com:8073"
    assert radios[0].ext_api is None
    assert radios[0].usable

    class LegacyResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return "http://22050.proxy.kiwisdr.com:8073/status"

        def read(self):
            return b"gps=(48.10, -122.20)\nusers=0\nusers_max=4\noffline=no\n"

    monkeypatch.setattr("aetv.kiwi.urllib.request.urlopen", lambda *_args, **_kwargs: LegacyResponse())
    probed = probe_receiver("22050.proxy.kiwisdr.com:8073")
    assert probed is not None
    assert probed.ext_api is None
    assert probed.usable

    capture = KiwiCapture("22050.proxy.kiwisdr.com:8073", 7.088, 1600, 8000, ring=None)
    opened = []

    async def open_uri(_websockets, uri):
        opened.append(uri)

    capture._session_uri = open_uri
    asyncio.run(capture._session())
    assert opened and opened[0].startswith("ws://22050.proxy.kiwisdr.com:8073/kiwi/")


def test_https_redirect_upgrades_to_wss_and_matching_origin(monkeypatch):
    _clear_redirect_cache("websdr.example:80")

    class HttpsRedirectResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return "https://websdr.example/status"

        def read(self):
            return b"gps=(55.7, 13.0)\nusers=0\nusers_max=8\next_api=4\noffline=no\n"

    monkeypatch.setattr(
        "aetv.kiwi.urllib.request.urlopen", lambda *_args, **_kwargs: HttpsRedirectResponse()
    )
    receiver = probe_receiver("http://websdr.example/")
    assert receiver is not None
    assert receiver.host == "https://websdr.example"
    assert receiver.scheme == "https"

    captured_connect = {}

    class FakeWs:
        def __init__(self):
            self.sent = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, msg):
            self.sent.append(msg)

        async def recv(self):
            return b"MSG too_busy=0"

    class FakeWebsockets:
        @staticmethod
        def connect(uri, **kwargs):
            captured_connect["uri"] = uri
            captured_connect["origin"] = kwargs.get("origin")
            return FakeWs()

    capture = KiwiCapture("http://websdr.example/", 7.088, 1600, 8000, ring=None)

    async def run():
        import websockets
        monkeypatch.setattr(websockets, "connect", FakeWebsockets.connect)
        await capture._session()

    asyncio.run(run())
    assert captured_connect["uri"].startswith("wss://websdr.example:443/kiwi/")
    assert captured_connect["origin"] == "https://websdr.example:443"


def test_proxy_redirect_uses_resolved_host_for_origin_and_auth_encoding(monkeypatch):
    receiver = KiwiReceiver(
        "21264.proxy2.kiwisdr.com:8073",
        lat=49.25,
        lon=-123.1,
        ext_api=4,
        users_max=8,
        free=8,
        offline="no",
    )
    monkeypatch.setattr("aetv.kiwi.probe_receiver", lambda *_args: receiver)

    def run_auth_case(password: str):
        recorded = {"sent": []}

        class FakeWs:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

            async def send(self, msg):
                recorded["sent"].append(msg)

            async def recv(self):
                return b"MSG too_busy=4"

        def fake_connect(uri, **kwargs):
            recorded["uri"] = uri
            recorded["origin"] = kwargs.get("origin")
            return FakeWs()

        import websockets
        monkeypatch.setattr(websockets, "connect", fake_connect)
        cap = KiwiCapture("21264.proxy.kiwisdr.com:8073", 7.088, 1600, 8000, ring=None, password=password)
        asyncio.run(cap._session())
        return recorded

    empty_pw = run_auth_case("")
    assert empty_pw["uri"].startswith("ws://21264.proxy2.kiwisdr.com:8073/kiwi/")
    assert empty_pw["origin"] == "http://21264.proxy2.kiwisdr.com:8073"
    assert empty_pw["sent"][0] == "SET auth t=kiwi p=#"

    with_pw = run_auth_case("a b#c")
    assert with_pw["sent"][0] == "SET auth t=prot p=a%20b%23c"


def test_usb_mode_selected_for_narrowband_and_iq_for_wideband():
    class FakeSocket:
        def __init__(self):
            self.sent = []

        async def send(self, msg):
            self.sent.append(msg)

    for bp, expected_mod in [
        ((300.0, 2700.0), "SET mod=usb low_cut=100 high_cut=2950 freq=7088.000"),
        ((900.0, 5050.0), "SET mod=usb low_cut=700 high_cut=5300 freq=7088.000"),
    ]:
        sock = FakeSocket()
        cap = KiwiCapture("kiwi.example:8073", 7.088, 1600, 8000, ring=None, passband_hz=bp)
        assert cap.use_usb is True
        asyncio.run(cap._tune(sock, 11998.9))
        assert expected_mod in sock.sent
        comp_idx = sock.sent.index("SET compression=0")
        mod_idx = sock.sent.index(expected_mod)
        assert comp_idx < mod_idx, "SET compression=0 must be sent before SET mod=usb"
        assert sock.sent.count("SET compression=0") >= 2

    iq_sock = FakeSocket()
    cap_v7 = KiwiCapture("kiwi.example:8073", 7.088, 5000, 24000, ring=None, passband_hz=(500.0, 9500.0))
    assert cap_v7.use_usb is False
    asyncio.run(cap_v7._tune(iq_sock, 11998.9))
    assert any(m.startswith("SET mod=iq ") for m in iq_sock.sent)


def _encode_ima_adpcm(samples_i16: np.ndarray) -> bytes:
    """Standard IMA-ADPCM encoder matching KiwiSDR nibble packing."""
    prev = 0
    index = 0
    out = bytearray()
    nibble_buf = None
    for s in samples_i16.astype(np.int32):
        step = _IMA_STEP_SIZE_TABLE[index]
        diff = int(s) - prev
        code = 0
        if diff < 0:
            code = 8
            diff = -diff
        mask = 4
        temp_step = step
        for bit in (4, 2, 1):
            if diff >= temp_step:
                code |= bit
                diff -= temp_step
            temp_step >>= 1
        # Update decoder state identically to ImaAdpcmDecoder
        delta = step >> 3
        if code & 1:
            delta += step >> 2
        if code & 2:
            delta += step >> 1
        if code & 4:
            delta += step
        if code & 8:
            delta = -delta
        prev = max(-32768, min(32767, prev + delta))
        index = max(0, min(88, index + _IMA_INDEX_ADJUST_TABLE[code]))
        if nibble_buf is None:
            nibble_buf = code
        else:
            out.append(nibble_buf | (code << 4))
            nibble_buf = None
    return bytes(out)


def test_usb_audio_pcm_and_ima_adpcm_streaming_clock_accuracy():
    rate = 11998.881265
    converter = AudioToPassband(rate, 8000)
    outputs = []
    phase = 0.0
    for _ in range(48):
        n = np.arange(512)
        chunk = 0.5 * np.sin(phase + 2.0 * np.pi * 1500.0 * n / rate)
        phase = float((phase + 2.0 * np.pi * 1500.0 * 512 / rate) % (2.0 * np.pi))
        outputs.append(converter(chunk))
    audio = np.concatenate([c for c in outputs if len(c)])
    assert len(audio) > 15000
    window = audio[-8000:] * np.hanning(8000)
    peak_hz = int(np.argmax(np.abs(np.fft.rfft(window))))
    assert abs(peak_hz - 1500) <= 1

    pcm = np.array([16384, -8192, -32768, 32767], dtype=np.int16)
    decoded_be = _decode_snd_audio(pcm.astype(">i2").tobytes(), little_endian=False)
    decoded_le = _decode_snd_audio(pcm.astype("<i2").tobytes(), little_endian=True)
    assert np.allclose(decoded_be, [0.5, -0.25, -1.0, 32767 / 32768.0])
    assert np.allclose(decoded_le, decoded_be)

    t = np.arange(1024, dtype=np.float64)
    sine_i16 = np.round(12000.0 * np.sin(2.0 * np.pi * 1000.0 * t / 12000.0)).astype(np.int16)
    encoded = _encode_ima_adpcm(sine_i16)
    adpcm = ImaAdpcmDecoder()
    decoded_adpcm = _decode_snd_audio(encoded, compressed=True, adpcm=adpcm)
    corr = np.corrcoef(sine_i16.astype(np.float64) / 32768.0, decoded_adpcm.astype(np.float64))[0, 1]
    assert corr > 0.995


def _make_snd_packet(flags: int, seq: int, smeter: int, payload: bytes) -> bytes:
    return b"SND" + struct.pack("<BI", flags, seq) + struct.pack(">H", smeter) + payload


def test_snd_frame_handles_usb_compressed_and_badp_redirect_errors(monkeypatch):
    ring = RingBuffer(2.0, 8000)
    pcm_samples = (8000.0 * np.sin(2.0 * np.pi * 1200.0 * np.arange(512) / 12000.0)).astype(np.int16)
    adpcm_bytes = _encode_ima_adpcm(pcm_samples)
    frames_usb = [
        b"MSG sample_rate=12000.0",
        _make_snd_packet(0, 1, 700, pcm_samples.astype(">i2").tobytes()),
        _make_snd_packet(SND_FLAG_COMPRESSED | SND_FLAG_LITTLE_ENDIAN, 2, 720, adpcm_bytes),
    ]

    def make_ws_factory(scripted_frames):
        class FakeWs:
            def __init__(self):
                self._idx = 0
                self.sent = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

            async def send(self, msg):
                self.sent.append(msg)

            async def recv(self):
                if self._idx < len(scripted_frames):
                    item = scripted_frames[self._idx]
                    self._idx += 1
                    await asyncio.sleep(0)
                    return item
                await asyncio.sleep(0.02)
                raise asyncio.TimeoutError

        def fake_connect(*_args, **_kwargs):
            return FakeWs()

        return fake_connect

    import websockets, aetv.kiwi as kiwi_mod
    monkeypatch.setattr(websockets, "connect", make_ws_factory(frames_usb))
    cap = KiwiCapture("kiwi.example:8073", 7.088, 1600, 8000, ring=ring, passband_hz=(300.0, 2700.0))

    async def stop_after_stream():
        task = asyncio.create_task(cap._session_uri(websockets, "ws://kiwi.example:8073/kiwi/1/SND"))
        for _ in range(50):
            if ring.total_written >= 500:
                cap._stop.set()
                break
            await asyncio.sleep(0.02)
        await task

    asyncio.run(stop_after_stream())
    assert cap.status.mode == "usb"
    assert "(ADPCM)" in cap.status.message
    assert cap.status.compressed is True
    assert round(cap.status.rssi_db, 1) == round(720 / 10.0 - 127.0, 1)
    assert cap._tuned_message(compressed=False).startswith("Kiwi tuned USB (PCM):")
    samples, total = ring.snapshot()
    assert total >= 500
    assert np.max(np.abs(samples)) > 0.05

    # Error handling cases
    monkeypatch.setattr("aetv.kiwi.probe_receiver", lambda *_args: None)
    for frame, exc_type, match in [
        (b"MSG badp=5", RuntimeError, "one connection per IP"),
        (b"MSG badp=1", KiwiPermanentError, "password required"),
        (b"MSG down=1", KiwiPermanentError, "down for maintenance"),
    ]:
        monkeypatch.setattr(websockets, "connect", make_ws_factory([frame]))
        err_cap = KiwiCapture("kiwi.example:8073", 7.088, 1600, 8000, ring=None)
        with pytest.raises(exc_type, match=match):
            asyncio.run(err_cap._session_uri(websockets, "ws://kiwi.example:8073/kiwi/1/SND"))

    # too_busy exits cleanly with >= 8s retry backoff
    monkeypatch.setattr(websockets, "connect", make_ws_factory([b"MSG too_busy=4"]))
    busy_cap = KiwiCapture("kiwi.example:8073", 7.088, 1600, 8000, ring=None)
    asyncio.run(busy_cap._session_uri(websockets, "ws://kiwi.example:8073/kiwi/1/SND"))
    assert busy_cap._retry_delay >= 8.0
    assert "slots full (limit 4)" in busy_cap.status.message

    # Redirect hop followed once inside _session()
    seen_uris = []

    class RedirectHopWs:
        def __init__(self, uri):
            self.uri = uri

        async def __aenter__(self):
            seen_uris.append(self.uri)
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, _msg):
            pass

        async def recv(self):
            if "redir.example" not in self.uri:
                return b"MSG redirect=https://redir.example/"
            return b"MSG too_busy=2"

    _clear_redirect_cache("origin.example:8073")
    monkeypatch.setattr(websockets, "connect", lambda uri, **_kw: RedirectHopWs(uri))
    redir_cap = KiwiCapture("origin.example:8073", 7.088, 1600, 8000, ring=None)
    asyncio.run(redir_cap._session())
    assert len(seen_uris) == 2
    assert seen_uris[0].startswith("ws://origin.example:8073/kiwi/")
    assert seen_uris[1].startswith("wss://redir.example:443/kiwi/")

    # Handshake timeout watchdog
    monkeypatch.setattr(kiwi_mod, "_HANDSHAKE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(websockets, "connect", make_ws_factory([]))
    to_cap = KiwiCapture("kiwi.example:8073", 7.088, 1600, 8000, ring=None)
    with pytest.raises(TimeoutError, match="handshake timed out"):
        asyncio.run(to_cap._session_uri(websockets, "ws://kiwi.example:8073/kiwi/1/SND"))


def test_rx_panel_formats_legacy_and_browser_only_receivers():
    class TextWidget:
        text = ""
        style = ""

        def setText(self, text):
            self.text = text

        def setStyleSheet(self, style):
            self.style = style

        def setEnabled(self, _enabled):
            pass

    class ComboList:
        def __init__(self):
            self.items = []
            self.current_index = -1

        def clear(self):
            self.items.clear()

        def addItem(self, label, data):
            self.items.append((label, data))

        def findData(self, value):
            for idx, (_label, data) in enumerate(self.items):
                if data == value:
                    return idx
            return -1

        def setCurrentIndex(self, idx):
            self.current_index = idx

    panel = SimpleNamespace(
        find_button=TextWidget(),
        start_button=TextWidget(),
        listening=lambda: False,
        station=SimpleNamespace(codec=object(), settings=SimpleNamespace(kiwi_dial_mhz=7.088, kiwi_host="")),
        status=TextWidget(),
        kiwi_recommendation=TextWidget(),
        kiwi_list=ComboList(),
        kiwi_host=SimpleNamespace(text=lambda: "", setText=lambda _t: None),
        auto_kiwi=SimpleNamespace(isChecked=lambda: False),
        _kiwi_force_auto=False,
        _recommended_receiver=None,
        _start_after_kiwi_pick=False,
        _receivers=[],
        logMessage=SimpleNamespace(emit=lambda _m: None),
        set_probe_receiver=lambda _r: None,
    )
    receivers = [
        KiwiReceiver("legacy.example:8073", loc="Legacy", ext_api=None, users=0, users_max=4, free=4, offline="no", km=100.0),
        KiwiReceiver("browser.example:8073", loc="Browser", ext_api=0, users=0, users_max=4, free=4, offline="no", km=150.0),
        KiwiReceiver("api.example:8073", loc="API", ext_api=4, users=0, users_max=4, free=4, offline="no", km=200.0),
    ]
    ReceivePanel._on_kiwi_list(panel, receivers, "", "test")
    labels = [label for label, _data in panel.kiwi_list.items]
    assert any("legacy API" in lbl for lbl in labels)
    assert any("browser only (ext_api=0)" in lbl for lbl in labels)
    assert any("API 4" in lbl for lbl in labels)
    assert "2 usable Kiwi paths" in panel.status.text


def test_map_projection_and_great_circle_geometry():
    from aetv.gui.kiwi_map import great_circle_points, latlon_to_mercator, mercator_to_latlon, range_ring_points

    for lat, lon in ((49.2685, -124.7874), (-34.2737, 138.7710), (55.7, 13.0)):
        x, y = latlon_to_mercator(lat, lon)
        lat2, lon2 = mercator_to_latlon(x, y)
        assert abs(lat2 - lat) < 1e-6
        assert abs(lon2 - lon) < 1e-6

    ring = range_ring_points(49.2685, -124.7874, 1000.0, steps=36)
    for r_lat, r_lon in ring:
        assert abs(great_circle_km(49.2685, -124.7874, r_lat, r_lon) - 1000.0) < 1.0

    # Pacific crossing between Tokyo and Port Alberni splits at the antimeridian.
    segments = great_circle_points(35.68, 139.77, 49.27, -124.79, steps=48)
    assert len(segments) >= 2
    for seg in segments:
        for i in range(1, len(seg)):
            assert abs(seg[i][1] - seg[i - 1][1]) <= 180.0


def test_kiwi_map_dialog_filters_and_selects_receiver():
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from aetv.gui.kiwi_map import KiwiMapDialog

    app = QApplication.instance() or QApplication([])
    picked = []
    panel = SimpleNamespace(select_kiwi_receiver=lambda r: picked.append(r))
    station = SimpleNamespace(settings=StationSettings(kiwi_lat=49.2685, kiwi_lon=-124.7874, callsign="VA7EET"))
    receivers = [
        KiwiReceiver(
            "21264.proxy.kiwisdr.com:8073", loc="Burnaby, BC",
            lat=49.25, lon=-123.0, ext_api=3, users=2, users_max=8, free=6, offline="no", km=130.0,
        ),
        KiwiReceiver(
            "w7pua-2.ddns.net:8073", loc="Adair Village, Oregon",
            lat=44.67, lon=-123.22, ext_api=2, users=3, users_max=8, free=5, offline="no", km=524.0,
        ),
        KiwiReceiver(
            "kj6ei.ddns.net:8073", loc="Salt Spring Island, BC",
            lat=48.8, lon=-123.5, ext_api=0, users=6, users_max=7, free=1, offline="no", km=101.0,
        ),
        KiwiReceiver(
            "full.example:8073", loc="Seattle, WA",
            lat=47.6, lon=-122.3, ext_api=4, users=4, users_max=4, free=0, offline="no", km=240.0,
        ),
    ]
    dialog = KiwiMapDialog(
        station, panel, enable_tiles=False, preload_receivers=receivers
    )
    dialog.map_widget.resize(640, 480)
    assert dialog.receiver_list.count() == 2
    # Direct receiver is sorted first ahead of proxy receiver.
    assert dialog.receiver_list.item(0).data(256) == "w7pua-2.ddns.net:8073"

    dialog.direct_only.setChecked(True)
    assert dialog.receiver_list.count() == 1
    assert dialog.receiver_list.item(0).data(256) == "w7pua-2.ddns.net:8073"

    dialog.direct_only.setChecked(False)
    dialog.usable_only.setChecked(False)
    assert dialog.receiver_list.count() == 4

    dialog.search_box.setText("oregon")
    assert dialog.receiver_list.count() == 1

    sx, sy = dialog.map_widget.latlon_to_screen(44.67, -123.22)
    hit = dialog.map_widget.pin_at(QPointF(sx, sy))
    assert hit is not None and hit.host == "w7pua-2.ddns.net:8073"

    dialog.use_selected()
    assert len(picked) == 1
    assert picked[0].host == "w7pua-2.ddns.net:8073"
    dialog.close()
    app.processEvents()


def test_receiver_connection_reports_ready_and_proxy_refusal(monkeypatch):
    import websockets

    class ReadyWs:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, _msg):
            pass

        async def recv(self):
            return b"MSG sample_rate=11998.9"

    monkeypatch.setattr(
        "aetv.kiwi.probe_receiver",
        lambda *_a: KiwiReceiver("w7pua-2.ddns.net:8073", ext_api=2, users=4, users_max=8, free=4, offline="no"),
    )
    monkeypatch.setattr(websockets, "connect", lambda *_a, **_kw: ReadyWs())
    ok, msg = check_receiver_connection("w7pua-2.ddns.net:8073")
    assert ok is True
    assert "Ready" in msg and "4/8 free" in msg

    monkeypatch.setattr(
        "aetv.kiwi.probe_receiver",
        lambda *_a: KiwiReceiver("kj6ei.ddns.net:8073", ext_api=0, users=1, users_max=7, free=6, offline="no"),
    )
    ok_ext, msg_ext = check_receiver_connection("kj6ei.ddns.net:8073")
    assert ok_ext is False
    assert "ext_api=0" in msg_ext

    monkeypatch.setattr("aetv.kiwi.probe_receiver", lambda *_a: None)

    def raise_refused(*_a, **_kw):
        raise ConnectionRefusedError(111, "Connection refused")

    monkeypatch.setattr(websockets, "connect", raise_refused)
    ok_proxy, msg_proxy = check_receiver_connection("21264.proxy.kiwisdr.com:8073")
    assert ok_proxy is False
    assert "proxy.kiwisdr.com refused connection" in msg_proxy


def test_manual_kiwi_start_is_never_blocked_by_auto_select():
    assert StationSettings().kiwi_auto_select is False

    class TextBox:
        def __init__(self, value=""):
            self._value = value
            self.style = ""

        def text(self):
            return self._value

        def setText(self, v):
            self._value = v

        def setStyleSheet(self, s):
            self.style = s

    class Toggle:
        def __init__(self, checked):
            self._checked = checked

        def isChecked(self):
            return self._checked

        def setChecked(self, v):
            self._checked = v

    class SourceCombo:
        def currentData(self):
            return "kiwi"

        def findData(self, v):
            return 2 if v == "kiwi" else -1

        def setCurrentIndex(self, _i):
            pass

    started = []
    settings = StationSettings(rx_source="kiwi", kiwi_host="", kiwi_auto_select=True)
    panel = SimpleNamespace(
        station=SimpleNamespace(settings=settings, codec=object()),
        source=SourceCombo(),
        kiwi_host=TextBox(""),
        auto_kiwi=Toggle(True),
        _kiwi_force_auto=True,
        _recommended_receiver=None,
        _rf_pair_thread=None,
        _kiwi_thread=None,
        _probe_receiver=None,
        _receivers=[],
        kiwi_recommendation=TextBox(),
        status=TextBox(),
        statusChanged=SimpleNamespace(emit=lambda _m: None),
        logMessage=SimpleNamespace(emit=lambda _m: None),
        listening=lambda: False,
        preview=SimpleNamespace(clear=lambda: None),
        raw_input_meter=SimpleNamespace(reset_level=lambda: None),
        from_radio_meter=SimpleNamespace(reset_level=lambda: None),
        engine=SimpleNamespace(start=lambda: started.append(True)),
        _apply_panel_settings=lambda: setattr(settings, "kiwi_host", panel.kiwi_host.text()),
        _set_listening=lambda _on: None,
        set_probe_receiver=lambda r: setattr(panel, "_probe_receiver", r),
        _refresh_kiwis=lambda **_kw: pytest.fail("should not trigger auto-selector when kiwi_host is set"),
    )
    chosen = KiwiReceiver(
        "w7pua-2.ddns.net:8073", loc="Adair Village, OR", km=524.0, ext_api=2, users_max=8, free=5, offline="no"
    )
    ReceivePanel.select_kiwi_receiver(panel, chosen)
    assert panel.kiwi_host.text() == "w7pua-2.ddns.net:8073"
    assert not panel.auto_kiwi.isChecked()
    assert not settings.kiwi_auto_select

    # Even if auto_kiwi is checked while a host is already entered, start() runs directly.
    panel.auto_kiwi.setChecked(True)
    assert ReceivePanel.start(panel) is True
    assert started == [True]


def test_tile_manager_uses_esri_dark_gray_and_osm_fallback(tmp_path, monkeypatch):
    from PySide6.QtCore import QByteArray, QBuffer, QIODevice
    from PySide6.QtGui import QColor, QImage
    from aetv.gui import kiwi_map

    # Confirm Carto (now API-key gated) is gone and cache dir bumped.
    for base_tpl, overlay_tpl in kiwi_map._TILE_LAYERS:
        assert "cartocdn" not in base_tpl
        assert overlay_tpl is None or "cartocdn" not in overlay_tpl
    assert "arcgisonline.com" in kiwi_map._TILE_LAYERS[0][0]
    assert "openstreetmap.org" in kiwi_map._TILE_LAYERS[1][0]

    def png_bytes(color: QColor) -> bytes:
        img = QImage(8, 8, QImage.Format.Format_ARGB32)
        img.fill(color)
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "PNG")
        return bytes(ba)

    base_png = png_bytes(QColor(40, 42, 46, 255))
    overlay_png = png_bytes(QColor(255, 255, 255, 128))
    osm_png = png_bytes(QColor(180, 210, 230, 255))

    monkeypatch.setattr(kiwi_map, "config_dir", lambda: tmp_path)
    app = _get_qapp() if "_get_qapp" in globals() else None
    if app is None:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])

    mgr = kiwi_map._TileManager(enabled=False)
    assert mgr._cache_dir == tmp_path / "map_tiles_v2"
    mgr.enabled = True

    # 1. Primary path composites Esri Base + Reference overlay and caches PNG.
    seen = []

    def fake_dl_esri(url: str):
        seen.append(url)
        if "World_Dark_Gray_Base" in url:
            return base_png
        if "World_Dark_Gray_Reference" in url:
            return overlay_png
        return None

    monkeypatch.setattr(mgr, "_download_bytes", fake_dl_esri)
    disk = mgr._cache_dir / "4_2_5.png"
    mgr._fetch_worker((4, 2, 5), disk)
    assert disk.is_file()
    assert any("World_Dark_Gray_Base/MapServer/tile/4/5/2" in u for u in seen)
    assert any("World_Dark_Gray_Reference/MapServer/tile/4/5/2" in u for u in seen)
    pix = mgr.get_tile(4, 2, 5)
    assert pix is not None and not pix.isNull()

    # 2. Fallback path uses OpenStreetMap when Esri base fails.
    seen_fb = []

    def fake_dl_osm(url: str):
        seen_fb.append(url)
        return osm_png if "openstreetmap.org" in url else None

    monkeypatch.setattr(mgr, "_download_bytes", fake_dl_osm)
    disk_fb = mgr._cache_dir / "4_2_6.png"
    mgr._fetch_worker((4, 2, 6), disk_fb)
    assert disk_fb.is_file()
    assert any("tile.openstreetmap.org/4/2/6.png" in u for u in seen_fb)
    pix_fb = mgr.get_tile(4, 2, 6)
    assert pix_fb is not None and not pix_fb.isNull()
