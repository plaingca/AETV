"""Checkpoint load and V7 encode/decode smoke test."""

import hashlib
import io
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

import aetv.codec as codec_module
from aetv.codec import (
    AETVCodec,
    DEFAULT_MODE,
    RELEASE_CHECKPOINTS,
    RELEASE_RUNTIME_FILES,
    download_default_checkpoint,
    download_runtime_bundle,
    inspect_release_model,
    resolve_checkpoint,
    resolve_runtime_bundle,
)
from aetv.config import AETV_MODES
from aetv.modem import demodulate_gop_stream, modulate_gop_stream

WIDE_CHECKPOINT = Path("models") / "v8-flex8k-ota-rxfix.pt"


def test_default_mode_is_the_standard_channel_release():
    assert DEFAULT_MODE == "V8"
    assert set(RELEASE_CHECKPOINTS) == {"V7", "V8", "V9", "AC16", "Q250", "HF-SC22"}
    assert set(RELEASE_RUNTIME_FILES) == set(RELEASE_CHECKPOINTS)


def test_resolve_checkpoint_from_environment(tmp_path, monkeypatch):
    checkpoint = tmp_path / "custom.pt"
    checkpoint.touch()
    monkeypatch.setenv("AETV_CHECKPOINT", str(checkpoint))
    assert resolve_checkpoint() == checkpoint.resolve()


def test_default_checkpoint_download_is_atomic_and_verified(tmp_path, monkeypatch):
    payload = b"published model bytes"
    monkeypatch.setitem(
        codec_module.RELEASE_CHECKPOINTS,
        "TEST",
        {
            "filename": "test.pt",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    )
    calls = []

    def fake_urlopen(request, timeout, context):
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        calls.append((request.full_url, timeout))
        return io.BytesIO(payload)

    monkeypatch.setattr(codec_module.urllib.request, "urlopen", fake_urlopen)
    target = tmp_path / "models" / "test.pt"

    assert download_default_checkpoint("TEST", destination=target) == target.resolve()
    assert target.read_bytes() == payload
    assert not list(target.parent.glob("*.download"))
    assert len(calls) == 1
    # A valid cached file is reused without touching the network.
    assert download_default_checkpoint("TEST", destination=target) == target.resolve()
    assert len(calls) == 1


def test_runtime_bundle_downloads_every_component_once(tmp_path, monkeypatch):
    payloads = {
        "test.runtime.json": b'{"format":"aetv-onnx-v1"}',
        "test.encoder.onnx": b"encoder",
        "test.decoder.onnx": b"decoder",
    }
    monkeypatch.setitem(
        codec_module.RELEASE_RUNTIME_FILES,
        "TEST",
        {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in payloads.items()
        },
    )
    calls = []

    def fake_urlopen(request, timeout, context):
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        name = request.full_url.rsplit("/", 1)[-1].split("?", 1)[0]
        calls.append((name, timeout))
        return io.BytesIO(payloads[name])

    monkeypatch.setattr(codec_module.urllib.request, "urlopen", fake_urlopen)
    target = tmp_path / "runtime"
    progress = []
    manifest = download_runtime_bundle(
        "TEST", destination=target, progress=lambda done, total, detail: progress.append(
            (done, total, detail)
        )
    )
    assert manifest == (target / "test.runtime.json").resolve()
    assert {path.name: path.read_bytes() for path in target.iterdir()} == payloads
    assert len(calls) == 3
    assert progress[-1][0] == progress[-1][1] == sum(map(len, payloads.values()))
    assert download_runtime_bundle("TEST", destination=target) == manifest
    assert len(calls) == 3


def test_runtime_download_reports_slow_http_data_before_full_chunk(tmp_path, monkeypatch):
    # The server withholds the remainder until the UI has seen the first KiB.
    # read(1 MiB) used to leave the UI stale until the entire response arrived.
    payload = b"x" * 4096
    progress_seen = threading.Event()
    progress_before_remainder = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload[:1024])
            self.wfile.flush()
            progress_before_remainder.append(progress_seen.wait(5))
            self.wfile.write(payload[1024:])

        def log_message(self, *_args):
            pass

    monkeypatch.setitem(codec_module.RELEASE_RUNTIME_FILES, "TEST", {
        "test.runtime.json": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
    })
    updates = []
    original_urlopen = codec_module.urllib.request.urlopen
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def open_local(_request, timeout, context):
            assert updates[-1][2].startswith("Connecting to huggingface.co")
            return original_urlopen(f"http://127.0.0.1:{server.server_port}/model", timeout=timeout)

        monkeypatch.setattr(codec_module.urllib.request, "urlopen", open_local)

        def progress(done, total, detail):
            updates.append((done, total, detail))
            if 0 < done < total:
                progress_seen.set()

        try:
            manifest = download_runtime_bundle("TEST", destination=tmp_path, progress=progress)
        finally:
            server.shutdown()
            worker.join(5)
    assert progress_before_remainder == [True]
    assert manifest.read_bytes() == payload
    assert any(detail.startswith("Waiting for data:") for _, _, detail in updates)
    assert updates[-1][:2] == (len(payload), len(payload))


def test_runtime_connection_timeout_reports_stage_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setitem(codec_module.RELEASE_RUNTIME_FILES, "TEST", {
        "test.runtime.json": {"bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()},
    })
    updates = []

    def timed_out(_request, timeout, context):
        assert timeout == 60
        assert updates[-1].startswith("Connecting to huggingface.co")
        raise TimeoutError("connection timed out")

    monkeypatch.setattr(codec_module.urllib.request, "urlopen", timed_out)
    with pytest.raises(RuntimeError, match="connection timed out"):
        download_runtime_bundle("TEST", destination=tmp_path, progress=lambda _done, _total, detail: updates.append(detail))
    assert list(tmp_path.iterdir()) == []


def test_release_model_inventory_requires_every_checksum(tmp_path, monkeypatch):
    payloads = {
        "test.runtime.json": b'{"format":"aetv-onnx-v1"}',
        "test.encoder.onnx": b"encoder",
        "test.decoder.onnx": b"decoder",
    }
    monkeypatch.setitem(
        codec_module.RELEASE_RUNTIME_FILES,
        "TEST",
        {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in payloads.items()
        },
    )
    monkeypatch.setitem(
        codec_module.RELEASE_CHECKPOINTS,
        "TEST",
        {"filename": "test.pt", "bytes": 1, "sha256": "unused"},
    )
    monkeypatch.setattr(codec_module, "model_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(codec_module.importlib.util, "find_spec", lambda _name: None)
    for name, data in payloads.items():
        (tmp_path / name).write_bytes(data)

    status = inspect_release_model("TEST")
    assert status.installed
    assert status.backend == "ONNX Runtime"
    assert status.path == (tmp_path / "test.runtime.json").resolve()

    (tmp_path / "test.decoder.onnx").write_bytes(b"corrupt")
    status = inspect_release_model("TEST")
    assert not status.installed
    assert "checksum" in status.problem


def test_runtime_resolution_searches_the_default_user_cache(tmp_path, monkeypatch):
    payloads = {
        "v8-hf3k-face-gan.runtime.json": b"{}",
        "v8-hf3k-face-gan.encoder.onnx": b"encoder",
        "v8-hf3k-face-gan.decoder.onnx": b"decoder",
    }
    monkeypatch.setitem(
        codec_module.RELEASE_RUNTIME_FILES,
        "V8",
        {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in payloads.items()
        },
    )
    monkeypatch.setattr(codec_module, "model_cache_dir", lambda: tmp_path)
    for name, data in payloads.items():
        (tmp_path / name).write_bytes(data)

    assert resolve_runtime_bundle(mode="V8", allow_download=False) == (
        tmp_path / "v8-hf3k-face-gan.runtime.json"
    ).resolve()


def test_explicit_missing_checkpoint_is_never_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(
        codec_module,
        "download_default_checkpoint",
        lambda _mode: pytest.fail("explicit paths must not trigger a download"),
    )
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path / "missing.pt", mode="V8")


def test_runtime_bundle_can_be_selected_without_pytorch(tmp_path, monkeypatch):
    manifest = tmp_path / "test.runtime.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("AETV_RUNTIME_MODEL", str(manifest))
    assert resolve_runtime_bundle(mode="V8") == manifest.resolve()

    result = subprocess.run(
        [sys.executable, "-c", "import sys, aetv; assert 'torch' not in sys.modules"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_station_runtime_imports_without_pytorch():
    script = """
import builtins

real_import = builtins.__import__

def import_without_torch(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise ModuleNotFoundError("No module named 'torch'")
    return real_import(name, *args, **kwargs)

builtins.__import__ = import_without_torch
import aetv.station
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not WIDE_CHECKPOINT.is_file(), reason="models/v8-flex8k-ota-rxfix.pt not installed"
)
def test_v7_codec_and_modem_loopback():
    codec = AETVCodec(WIDE_CHECKPOINT, device="cpu", mode="V7")
    assert codec.mode.name == "V7"
    assert codec.mode.latents_per_gop == AETV_MODES["V7"].latents_per_gop
    rng = np.random.default_rng(0)
    frames = rng.integers(
        0,
        256,
        (codec.mode.gop_frames, codec.mode.height, codec.mode.width, 3),
        dtype=np.uint8,
    )
    latents = codec.encode_gop(frames)
    assert latents.shape == (codec.mode.latents_per_gop,)
    audio = modulate_gop_stream([latents], mode_name="V7", callsign="N0CALL")
    demod = demodulate_gop_stream(audio, band="U", drift_track="off")
    assert len(demod.gops_latents) >= 1
    recon = codec.decode_gop(demod.gops_latents[0], demod.gops_weights[0])
    assert recon.shape == frames.shape
    assert recon.dtype == np.uint8


def test_q250_audio_installs_separately_from_video_and_uses_pinned_revision(tmp_path, monkeypatch):
    from aetv.q250_audio import audio_manifest

    mode = codec_module.Q250_AUDIO_MODE
    manifest_name = codec_module.Q250_AUDIO_MANIFEST
    payloads = {manifest_name: b"manifest", "jscc-encode.onnx": b"audio encoder", "vae-decode.onnx": b"decoder v2"}
    metadata = {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in payloads.items()}
    monkeypatch.setattr(codec_module, "Q250_AUDIO_RUNTIME_FILES", metadata)
    monkeypatch.setenv("AETV_MODEL_DIR", str(tmp_path))
    calls = []

    def fetch(request, **kwargs):
        prefix = f"https://huggingface.co/{codec_module.HF_Q250_AUDIO_REPO}/resolve/{codec_module.HF_Q250_AUDIO_REVISION}/"
        assert request.full_url.startswith(prefix)
        filename = request.full_url.removeprefix(prefix).split("?", 1)[0]
        calls.append(filename)
        return io.BytesIO(payloads[filename])

    monkeypatch.setattr(codec_module.urllib.request, "urlopen", fetch)
    manifest = download_runtime_bundle(mode)
    assert calls == ["jscc-encode.onnx", "vae-decode.onnx", manifest_name]
    assert manifest == (tmp_path / codec_module.Q250_AUDIO_SUBDIR / manifest_name).resolve()
    assert audio_manifest("") == codec_module.inspect_release_model(mode).path == manifest
    assert not (tmp_path / manifest_name).exists()
    # Existing 0.1.29 caches still work offline; an explicit installation
    # upgrades just the decoder under the same filename and manifest.
    legacy = b"legacy decoder"
    monkeypatch.setattr(codec_module, "Q250_AUDIO_LEGACY_DECODER", {
        "bytes": len(legacy), "sha256": hashlib.sha256(legacy).hexdigest(),
    })
    decoder = manifest.with_name("vae-decode.onnx")
    decoder.write_bytes(legacy)
    assert audio_manifest("") == codec_module.inspect_release_model(mode).path == manifest
    decoder.write_bytes(b"x" * len(legacy))
    assert not codec_module.inspect_release_model(mode).installed
    calls.clear()
    assert download_runtime_bundle(mode) == manifest
    assert calls == ["vae-decode.onnx"]
    assert decoder.read_bytes() == payloads[decoder.name]
    (manifest.parent / "jscc-encode.onnx").write_bytes(b"broken")
    assert not codec_module.inspect_release_model(mode).installed
    with pytest.raises(FileNotFoundError, match="Model Manager"):
        audio_manifest("")
