from pathlib import Path
import subprocess
from threading import Event
import time

import numpy as np
import pytest
from scipy import signal

from aetv import bbfm, bbfm_cli, bbfm_models, bbfm_station as station
from aetv.bbfm_video import (
    DEFAULT_VIDEO_CHECKPOINT_CANDIDATES,
    VIDEO_BLOCK_COORDS,
    VIDEO_BLOCK_TAGS,
    VIDEO_GOP_BLOCKS,
    VIDEO_GOP_FRAMES,
    VIDEO_HEIGHT,
    VIDEO_LATENTS,
    VIDEO_PRIMARY_BLOCKS,
    VIDEO_REPEAT_BLOCKS,
    VIDEO_REPEAT_COUNT,
    VIDEO_SLOT_LAYOUT,
    VIDEO_SPATIAL_VALUES,
    VIDEO_WIDTH,
    VideoGopAssembler,
    VideoReceiver,
    VideoTransmitter,
    decode_video_stream,
    detect_block_phase,
    encode_video_stream,
    pack_video_gop,
    unpack_video_gop,
)
from aetv.ffmpeg import ffmpeg_executable


def _corr_peak(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.correlate(a, b, mode="full"))) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_video_sync_orthogonality_and_isolation():
    sync = bbfm.VIDEO_PROTECTION.sync
    assert sync.shape == (24,)
    assert np.count_nonzero(sync > 0) == 12
    assert np.count_nonzero(sync < 0) == 12
    assert _corr_peak(sync, bbfm.SYNC) < 0.35
    assert _corr_peak(sync, bbfm.SPECTRAL_TIGHT_PROTECTION.sync) < 0.35

    ac = np.correlate(sync, sync, mode="full") / (sync @ sync)
    sidelobe = float(np.max(np.abs(np.delete(ac, len(sync) - 1))))
    assert sidelobe <= 0.35

    # Audio KVAE receiver must ignore video bursts
    y = np.random.default_rng(1).standard_normal(VIDEO_LATENTS).astype(np.float32)
    tx = VideoTransmitter(drive=0.90)
    pcm = bytes(800) + tx.gop(y) + tx.gop(y) + tx.finish() + bytes(800)
    audio_rx = bbfm.PassbandReceiver(protection=bbfm.SPECTRAL_TIGHT_PROTECTION)
    assert list(audio_rx.push_blocks(pcm)) == []
    assert audio_rx.stats.locks == 0


def test_slot_layout_and_mrc_packing():
    assert VIDEO_SLOT_LAYOUT.shape == (VIDEO_GOP_BLOCKS, 588)
    counts = np.bincount(VIDEO_SLOT_LAYOUT.ravel(), minlength=VIDEO_SPATIAL_VALUES)
    assert np.all(counts[:VIDEO_REPEAT_COUNT] == 2)
    assert np.all(counts[VIDEO_REPEAT_COUNT:] == 1)
    assert np.all(VIDEO_REPEAT_BLOCKS == (VIDEO_PRIMARY_BLOCKS[:VIDEO_REPEAT_COUNT] + 2) % VIDEO_GOP_BLOCKS)

    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 0.8, size=VIDEO_LATENTS).astype(np.float32)
    blocks = pack_video_gop(y)
    assert blocks.shape == (VIDEO_GOP_BLOCKS, VIDEO_BLOCK_COORDS)

    for b in range(VIDEO_GOP_BLOCKS):
        idx, margin, tag_mse = detect_block_phase(blocks[b])
        assert idx == b
        assert margin > 0.8
        assert tag_mse < 1e-8

    noises = np.full_like(blocks, 0.005)
    present = np.ones(VIDEO_GOP_BLOCKS, dtype=bool)
    y_rec, w_rec, diag = unpack_video_gop(blocks, noises, present)
    assert diag["blocks_present"] == 5
    np.testing.assert_allclose(y_rec, y, atol=1e-5)
    assert np.all(w_rec > 0.80)
    assert np.median(w_rec) > 0.98

    # Drop block 2: unrepeated primary latents in block 2 get w=0, while 5x globals and repeats stay high
    present_drop = np.array([True, True, False, True, True])
    y_drop, w_drop, diag_drop = unpack_video_gop(blocks, noises, present_drop)
    assert diag_drop["blocks_present"] == 4
    assert np.all(w_drop[VIDEO_SPATIAL_VALUES:] > 0.95)
    unrepeated_b2 = np.flatnonzero(VIDEO_PRIMARY_BLOCKS == 2)
    unrepeated_b2 = unrepeated_b2[unrepeated_b2 >= VIDEO_REPEAT_COUNT]
    assert np.all(w_drop[unrepeated_b2] == 0.0)
    assert np.all(y_drop[unrepeated_b2] == 0.0)
    repeated_b2 = np.flatnonzero(VIDEO_PRIMARY_BLOCKS[:VIDEO_REPEAT_COUNT] == 2)
    assert np.all(w_drop[repeated_b2] > 0.90)


def test_video_pcm_roundtrip_tilt_fm_late_join_and_reacquire():
    rng = np.random.default_rng(42)
    latents = [rng.normal(0.0, 0.85, size=VIDEO_LATENTS).astype(np.float32) for _ in range(3)]
    tx = VideoTransmitter(drive=0.90)
    pcm = bytes(800) + b"".join(tx.gop(y) for y in latents) + tx.finish() + bytes(800)

    # 1. Clean PCM
    rx = VideoReceiver(mode="edge")
    gops, ended = rx.push_chunk(pcm)
    gops += rx.finish()
    assert ended and len(gops) == 3
    assert rx.stats.erased == 0
    for orig, (yr, wr, diag) in zip(latents, gops):
        assert diag["blocks_present"] == 5
        assert np.mean((yr - orig) ** 2) < 0.005
        assert float(np.mean(wr)) > 0.98

    # 2. Passband tilt (100 Hz HP + 2.6 kHz LP)
    x = np.frombuffer(pcm, dtype=np.int8).astype(np.float64)
    x = signal.sosfilt(signal.butter(1, 100.0, "highpass", fs=bbfm.RATE, output="sos"), x)
    x = signal.sosfilt(signal.butter(2, 2600.0, "lowpass", fs=bbfm.RATE, output="sos"), x)
    tilted_pcm = np.rint(np.clip(x, -128, 127)).astype(np.int8).tobytes()
    rx_tilt = VideoReceiver(mode="edge")
    gops_tilt, _ = rx_tilt.push_chunk(tilted_pcm)
    gops_tilt += rx_tilt.finish()
    assert len(gops_tilt) == 3

    # 3. Simulated FM discriminator @ 12 dB C/N
    rng_fm = np.random.default_rng(9)
    x_in = np.frombuffer(pcm, dtype=np.int8).astype(np.float64) / 127.0
    x_pad = np.concatenate([x_in, np.zeros(400, dtype=np.float64)])
    if_rate, dev_hz = 32_000, 2600.0
    audio_32k = signal.resample_poly(x_pad, 4, 1)
    phase = np.cumsum((2.0 * np.pi / if_rate) * dev_hz * np.clip(audio_32k, -1.0, 1.0))
    sigma = float(np.sqrt((10.0 ** (-12.0 / 10.0)) * (if_rate / 16_600.0) / 2.0))
    tx_iq = np.exp(1j * phase) + sigma * (rng_fm.standard_normal(len(phase)) + 1j * rng_fm.standard_normal(len(phase)))
    if_sig = signal.lfilter(signal.firwin(129, 8300.0, fs=if_rate), [1.0], tx_iq)
    dev = np.angle(if_sig * np.r_[if_sig[0], if_sig[:-1]].conj())
    pcm_rx = signal.lfilter(signal.firwin(97, 3650.0, fs=if_rate), [1.0], dev)[::4] * (if_rate / (2.0 * np.pi * dev_hz))
    fm_pcm = np.rint(np.clip(pcm_rx * 127.0, -128, 127)).astype(np.int8).tobytes()
    rx_fm = VideoReceiver(mode="edge")
    gops_fm, _ = rx_fm.push_chunk(fm_pcm)
    gops_fm += rx_fm.finish()
    assert len(gops_fm) == 3
    assert np.mean((gops_fm[1][0] - latents[1]) ** 2) < 0.06

    # 4. Mid-GOP late join (drop first 2 blocks = 3,200 samples after lead-in)
    late_pcm = pcm[:800] + pcm[800 + 2 * bbfm.BLOCK_SAMPLES :]
    rx_late = VideoReceiver(mode="edge", min_blocks=2)
    gops_late, _ = rx_late.push_chunk(late_pcm)
    gops_late += rx_late.finish()
    assert len(gops_late) == 3
    assert gops_late[0][2]["blocks_present"] == 3
    assert gops_late[1][2]["blocks_present"] == 5
    assert gops_late[2][2]["blocks_present"] == 5

    # 5. Back-to-back bursts separated by end marker + re-acquire
    two_bursts = pcm + pcm
    rx_two = VideoReceiver(mode="edge")
    gops_two = []
    for pos in range(0, len(two_bursts), 800):
        chunk_gops, _ = rx_two.push_chunk(two_bursts[pos : pos + 800])
        gops_two.extend(chunk_gops)
    gops_two.extend(rx_two.finish())
    assert rx_two.stats.ends == 2
    assert rx_two.stats.locks == 2
    assert len(gops_two) == 6


class _DummyVideoCodec:
    provider = "DummyVideo"

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def encode_gop(self, frames):
        # Encode spatial mean RGB into first 3 latents so color survives PCM roundtrip
        y = np.zeros(VIDEO_LATENTS, dtype=np.float32)
        y[:3] = (frames.mean(axis=(0, 1, 2)) / 127.5) - 1.0
        return y

    def decode_gop(self, y_rx, w_rx=None):
        rgb = np.clip((y_rx[:3] + 1.0) * 127.5, 0, 255).astype(np.uint8)
        out = np.empty((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
        out[:] = rgb[None, None, None, :]
        return out


def test_cli_video_encode_decode_roundtrip(monkeypatch, tmp_path):
    src_mp4 = tmp_path / "src.mp4"
    subprocess.run(
        [
            ffmpeg_executable(), "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x4080c0:s=192x108:r=4:d=2.0",
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(src_mp4),
        ],
        check=True,
    )
    pcm_path = tmp_path / "burst.s8"
    out_mp4 = tmp_path / "decoded.mp4"
    monkeypatch.setattr(bbfm_cli, "_video_codec_for", lambda _args: _DummyVideoCodec())

    from aetv.cli import build_parser

    parser = build_parser()
    enc_args = parser.parse_args(["bbfm", "video", "encode", str(src_mp4), str(pcm_path)])
    assert enc_args.func(enc_args) == 0
    assert pcm_path.is_file() and pcm_path.stat().st_size > 16000

    dec_args = parser.parse_args(["bbfm", "video", "decode", str(pcm_path), str(out_mp4)])
    assert dec_args.func(dec_args) == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000


def test_station_and_models_h3video_integration(monkeypatch, tmp_path):
    assert bbfm_models.folder_name("h3video") == "h3-bbfm-video"
    name, size, digest = bbfm_models.bundle("h3video")
    assert name == "h3-bbfm-video-onnx.zip" and size > 0 and len(digest) == 64

    dummy = _DummyVideoCodec()
    bench = station.Station()
    monkeypatch.setattr(bench, "_load_mode", lambda _settings, _encode: dummy)

    gops_in = [np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 200, dtype=np.uint8) for _ in range(2)]
    pcm = b"".join(encode_video_stream(dummy, iter(gops_in), drive=0.90))
    chunks = [pcm[i : i + 800] for i in range(0, len(pcm), 800)]

    received_frames = []
    reports = []
    settings = station.StationSettings(str(tmp_path), mode="h3video")
    decoded = list(
        bench.listen(
            settings,
            lambda: False,
            lambda _msg: None,
            reports.append,
            pcm=chunks,
            on_frame=received_frames.append,
        )
    )
    assert len(decoded) == 2 and len(received_frames) == 2
    assert decoded[0].shape == (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3)

    # Missing file raises KeyerMediaError
    with pytest.raises(station.KeyerMediaError):
        bench.transmit_file(settings, tmp_path / "missing.mp4", lambda: False, lambda _: None)


def test_gui_h3video_mode_and_display(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from aetv import bbfm_station_gui as gui

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "QSettings", lambda *_: QSettings(str(tmp_path / "gui.ini"), QSettings.IniFormat))
    window = gui.Window(overrides={"model_dir": str(tmp_path), "mode": "h3video"}, auto_models=False)
    window.show()
    app.processEvents()
    try:
        assert window.mode.currentData() == "h3video"
        assert not window.video_display.isHidden()
        assert window.download.isEnabled()
        assert window.keyer_label.text() == "Video keyer"

        gop = np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 120, dtype=np.uint8)
        window.video_display.enqueue_gop(gop)
        app.processEvents()
        assert window.video_display._current is not None

        window.mode.setCurrentIndex(window.mode.findData("kvae"))
        app.processEvents()
        assert window.video_display.isHidden()
        assert window.keyer_label.text() == "Voice keyer"
    finally:
        window.close()
        app.processEvents()
        from tests.test_bbfm_station_gui import wait_for
        wait_for(lambda: window.job is None and window.setup_job is None)


def _has_real_h3_assets() -> bool:
    from aetv.bbfm_video import DEFAULT_VIDEO_VAE_CANDIDATES

    return any((p / "config.json").is_file() for p in DEFAULT_VIDEO_VAE_CANDIDATES) and any(
        p.is_file() for p in DEFAULT_VIDEO_CHECKPOINT_CANDIDATES
    )


@pytest.mark.skipif(not _has_real_h3_assets(), reason="Local H3-VisualVAE or checkpoint not present")
def test_real_h3_bbfm_codec_roundtrip():
    from aetv.bbfm_video import H3BBFMCodec

    codec = H3BBFMCodec()
    rng = np.random.default_rng(123)
    gop = rng.integers(0, 256, size=(VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
    y = codec.encode_gop(gop)
    assert y.shape == (VIDEO_LATENTS,)
    pcm = b"".join(encode_video_stream(codec, iter([gop]), drive=0.90))
    rx = VideoReceiver(mode="edge")
    out = list(decode_video_stream(codec, [pcm[i : i + 800] for i in range(0, len(pcm), 800)], rx))
    assert len(out) == 1
    assert out[0].shape == (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3)


def test_mobile_h3_student_architecture_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from aetv.bbfm_video import load_video_codec
    from aetv.bbfm_video_mobile import MOBILE_H3_ARCHITECTURE, MobileH3JSCC

    model = MobileH3JSCC().eval()
    assert sum(1 for m in model.modules() if isinstance(m, nn.Conv3d)) == 0

    ckpt = tmp_path / "mobile.pt"
    torch.save(
        {
            "architecture": MOBILE_H3_ARCHITECTURE,
            "model_config": dict(model.config),
            "model_state_dict": model.state_dict(),
        },
        ckpt,
    )
    codec = load_video_codec(checkpoint=ckpt, device="cpu")
    gop = np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 128, dtype=np.uint8)
    y = codec.encode_gop(gop)
    assert y.shape == (VIDEO_LATENTS,)
    rec = codec.decode_gop(y)
    assert rec.shape == (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    assert rec.dtype == np.uint8


def _write_synthetic_h3_onnx_bundle(folder):
    import hashlib
    import json
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from aetv.bbfm_video_onnx import VIDEO_ONNX_FORMAT

    def _save(name, inputs, outputs, nodes, inits=()):
        graph = helper.make_graph(list(nodes), name, list(inputs), list(outputs), initializer=list(inits))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        out = folder / f"{name}.onnx"
        onnx.save(model, str(out))
        return hashlib.sha256(out.read_bytes()).hexdigest()

    files = {}
    # 1. mobile_tx: win5 (1,3,5,108,192), hs (1,1) -> flat mean broadcast to (1, 2816) + 0.25*hs
    w_mean = helper.make_node("ReduceMean", ["win5"], ["wm"], axes=[1, 2, 3, 4], keepdims=0)
    hs_flat = helper.make_node("Reshape", ["hs", "shape_1"], ["hs1"])
    hs_mul = helper.make_node("Mul", ["hs1", "k01"], ["hs_scaled"])
    tx_val = helper.make_node("Add", ["wm", "hs_scaled"], ["tx_s"])
    tx_unsq = helper.make_node("Reshape", ["tx_s", "shape_1_1"], ["tx_u"])
    tx_out = helper.make_node("Expand", ["tx_u", "shape_2816"], ["y_tx"])
    files["mobile_tx.onnx"] = _save(
        "mobile_tx",
        [
            helper.make_tensor_value_info("win5", TensorProto.FLOAT, [1, 3, 5, 108, 192]),
            helper.make_tensor_value_info("hs", TensorProto.FLOAT, [1, 1]),
        ],
        [helper.make_tensor_value_info("y_tx", TensorProto.FLOAT, [1, 2816])],
        [w_mean, hs_flat, hs_mul, tx_val, tx_unsq, tx_out],
        [
            numpy_helper.from_array(np.array([1], np.int64), "shape_1"),
            numpy_helper.from_array(np.array([1, 1], np.int64), "shape_1_1"),
            numpy_helper.from_array(np.array([0.25], np.float32), "k01"),
            numpy_helper.from_array(np.array([1, 2816], np.int64), "shape_2816"),
        ],
    )

    # 2. mobile_anchor: frame (1,3,1,108,192) -> z0 (1, 24, 7, 12)
    a_mean = helper.make_node("ReduceMean", ["frame"], ["am"], axes=[1, 2, 3, 4], keepdims=1)
    a_s = helper.make_node("Reshape", ["am", "shape_1111"], ["asq"])
    a_out = helper.make_node("Expand", ["asq", "shape_z"], ["z0_norm"])
    files["mobile_anchor.onnx"] = _save(
        "mobile_anchor",
        [helper.make_tensor_value_info("frame", TensorProto.FLOAT, [1, 3, 1, 108, 192])],
        [helper.make_tensor_value_info("z0_norm", TensorProto.FLOAT, [1, 24, 7, 12])],
        [a_mean, a_s, a_out],
        [
            numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), "shape_1111"),
            numpy_helper.from_array(np.array([1, 24, 7, 12], np.int64), "shape_z"),
        ],
    )

    # 3. rx_denoiser: outputs z_pair (1,24,2,7,12) and z1_clean (1,24,7,12)
    y_sl = helper.make_node("Slice", ["y_rx", "c0", "c2016", "c1"], ["y_main"])
    z1 = helper.make_node("Reshape", ["y_main", "shape_z"], ["z1_base"])
    hs4 = helper.make_node("Reshape", ["has_state", "shape_1111"], ["has_state_4d"])
    pz_scaled = helper.make_node("Mul", ["prev_z0", "has_state_4d"], ["pz_eff"])
    z1_c = helper.make_node("Add", ["z1_base", "pz_eff"], ["z1_clean"])
    z0_c = helper.make_node("Add", ["z1_base", "prev_z1"], ["z0_u"])
    z0_u5 = helper.make_node("Reshape", ["z0_u", "shape_z5"], ["z0_5"])
    z1_u5 = helper.make_node("Reshape", ["z1_clean", "shape_z5"], ["z1_5"])
    zp = helper.make_node("Concat", ["z0_5", "z1_5"], ["z_pair"], axis=2)
    files["rx_denoiser.onnx"] = _save(
        "rx_denoiser",
        [
            helper.make_tensor_value_info("y_rx", TensorProto.FLOAT, [1, 2816]),
            helper.make_tensor_value_info("w_rx", TensorProto.FLOAT, [1, 2816]),
            helper.make_tensor_value_info("prev_z0", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("prev_z1", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("prev_conf", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("has_state", TensorProto.FLOAT, [1, 1]),
        ],
        [
            helper.make_tensor_value_info("z_pair", TensorProto.FLOAT, [1, 24, 2, 7, 12]),
            helper.make_tensor_value_info("z1_clean", TensorProto.FLOAT, [1, 24, 7, 12]),
        ],
        [y_sl, z1, hs4, pz_scaled, z1_c, z0_c, z0_u5, z1_u5, zp],
        [
            numpy_helper.from_array(np.array([0], np.int64), "c0"),
            numpy_helper.from_array(np.array([2016], np.int64), "c2016"),
            numpy_helper.from_array(np.array([1], np.int64), "c1"),
            numpy_helper.from_array(np.array([1, 24, 7, 12], np.int64), "shape_z"),
            numpy_helper.from_array(np.array([1, 24, 1, 7, 12], np.int64), "shape_z5"),
            numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), "shape_1111"),
        ],
    )

    # 4. vit_decoder: z_pair (1,24,2,7,12) -> clip_0 (1,3,4,108,192)
    d_mean = helper.make_node("ReduceMean", ["z_pair"], ["dm"], axes=[1, 2, 3, 4], keepdims=1)
    d_sig = helper.make_node("Sigmoid", ["dm"], ["dsig"])
    d_out = helper.make_node("Expand", ["dsig", "shape_clip"], ["clip_0"])
    files["vit_decoder.onnx"] = _save(
        "vit_decoder",
        [helper.make_tensor_value_info("z_pair", TensorProto.FLOAT, [1, 24, 2, 7, 12])],
        [helper.make_tensor_value_info("clip_0", TensorProto.FLOAT, [1, 3, 4, 108, 192])],
        [d_mean, d_sig, d_out],
        [numpy_helper.from_array(np.array([1, 3, 4, 108, 192], np.int64), "shape_clip")],
    )

    # 5. px_refiner: identity refiner (rgb_base -> rgb4)
    p_out = helper.make_node("Identity", ["rgb_base"], ["rgb4"])
    files["px_refiner.onnx"] = _save(
        "px_refiner",
        [
            helper.make_tensor_value_info("rgb_base", TensorProto.FLOAT, [1, 3, 4, 108, 192]),
            helper.make_tensor_value_info("prev_rgb_last", TensorProto.FLOAT, [1, 3, 108, 192]),
            helper.make_tensor_value_info("prev_conf", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("curr_conf", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("has_state", TensorProto.FLOAT, [1, 1]),
        ],
        [helper.make_tensor_value_info("rgb4", TensorProto.FLOAT, [1, 3, 4, 108, 192])],
        [p_out],
    )

    (folder / "manifest.json").write_text(
        json.dumps({"format": VIDEO_ONNX_FORMAT, "files": files}, indent=2), encoding="utf-8"
    )


def test_onnx_h3_video_bundle_roundtrip(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from aetv import bbfm_station as station
    from aetv.bbfm_video import load_video_codec
    from aetv.bbfm_video_onnx import check_video_bundle, is_video_onnx_bundle

    bundle = tmp_path / "h3-onnx"
    bundle.mkdir()
    _write_synthetic_h3_onnx_bundle(bundle)

    assert is_video_onnx_bundle(bundle)
    check_video_bundle(bundle, verify=True)

    # Encode/decode separation + state recurrence
    tx_codec = load_video_codec(checkpoint=bundle, device="cpu", encode=True)
    rx_codec = load_video_codec(checkpoint=bundle, device="cpu", encode=False)
    gop0 = np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 102, dtype=np.uint8)
    gop1 = np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 102, dtype=np.uint8)
    y0 = tx_codec.encode_gop(gop0)
    y1 = tx_codec.encode_gop(gop1)
    # GOP 1 sets hs=1 (contiguous seam), adding 0.25 to the encoded scalar in our synthetic graph.
    assert np.isclose(float(y1[0] - y0[0]), 0.25, atol=1e-4)

    rec0 = rx_codec.decode_gop(y0)
    assert rec0.shape == (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3) and rec0.dtype == np.uint8
    assert np.any(rx_codec._rx_has_state > 0.5)

    # End-to-end Station loopback with ONNX TX & RX
    bench = station.Station()
    settings = station.StationSettings(str(bundle), mode="h3video", compute="cpu")
    pcm = b"".join(encode_video_stream(tx_codec, iter([gop0, gop1]), drive=0.90))
    chunks = [pcm[i : i + 800] for i in range(0, len(pcm), 800)]
    received = list(
        bench.listen(settings, lambda: False, lambda _m: None, lambda _r: None, pcm=chunks)
    )
    assert len(received) == 2
    assert received[0].shape == (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3)


def _write_synthetic_h3_v2_tflow_onnx_bundle(folder: Path) -> None:
    import hashlib
    import json
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from aetv.bbfm_video_onnx import VIDEO_ONNX_V2_FORMAT

    opset = [helper.make_opsetid("", 17)]

    def _save(name: str, inputs, outputs, nodes, inits=()):
        graph = helper.make_graph(nodes, name, inputs, outputs, initializer=list(inits))
        model = helper.make_model(graph, opset_imports=opset, ir_version=8)
        onnx.checker.check_model(model)
        out = folder / f"{name}.onnx"
        onnx.save(model, out)
        return hashlib.sha256(out.read_bytes()).hexdigest()

    files = {}
    # 1. tx_v2: (win5, hs, prev_z1, has_prev_z1) -> (y_tx, z1_norm, z0_norm)
    files["tx_v2.onnx"] = _save(
        "tx_v2",
        [
            helper.make_tensor_value_info("win5", TensorProto.FLOAT, [1, 3, 5, 108, 192]),
            helper.make_tensor_value_info("hs", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("prev_z1", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("has_prev_z1", TensorProto.FLOAT, [1, 1]),
        ],
        [
            helper.make_tensor_value_info("y_tx", TensorProto.FLOAT, [1, 2816]),
            helper.make_tensor_value_info("z1_norm", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("z0_norm", TensorProto.FLOAT, [1, 24, 7, 12]),
        ],
        [
            helper.make_node("ReduceMean", ["win5"], ["wm"], axes=[1, 2, 3, 4], keepdims=0),
            helper.make_node("Reshape", ["hs", "s1"], ["hs1"]),
            helper.make_node("Mul", ["hs1", "k25"], ["hs_s"]),
            helper.make_node("Add", ["wm", "hs_s"], ["txs"]),
            helper.make_node("Reshape", ["txs", "s11"], ["txu"]),
            helper.make_node("Expand", ["txu", "s2816"], ["y_tx"]),
            helper.make_node("Expand", ["hs", "s1111"], ["hs4"]),
            helper.make_node("Mul", ["prev_z1", "has_prev_z1"], ["pz"]),
            helper.make_node("ReduceMean", ["pz"], ["pzm"], axes=[1, 2, 3], keepdims=1),
            helper.make_node("Add", ["pzm", "hs4"], ["z1_pre"]),
            helper.make_node("Expand", ["z1_pre", "sz"], ["z1_norm"]),
            helper.make_node("Reshape", ["wm", "s1111"], ["w4"]),
            helper.make_node("Expand", ["w4", "sz"], ["z0_norm"]),
        ],
        [
            numpy_helper.from_array(np.array([1], np.int64), "s1"),
            numpy_helper.from_array(np.array([1, 1], np.int64), "s11"),
            numpy_helper.from_array(np.array([1, 2816], np.int64), "s2816"),
            numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), "s1111"),
            numpy_helper.from_array(np.array([1, 24, 7, 12], np.int64), "sz"),
            numpy_helper.from_array(np.array([0.25], np.float32), "k25"),
        ],
    )

    # 2. rx_denoiser: -> (z_pair, z1_clean, next_h, rx_lat_feat, vit_delta)
    files["rx_denoiser.onnx"] = _save(
        "rx_denoiser",
        [
            helper.make_tensor_value_info("y_rx", TensorProto.FLOAT, [1, 2816]),
            helper.make_tensor_value_info("w_rx", TensorProto.FLOAT, [1, 2816]),
            helper.make_tensor_value_info("prev_z0", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("prev_z1", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("prev_h", TensorProto.FLOAT, [1, 64, 7, 12]),
            helper.make_tensor_value_info("prev_conf", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("has_state", TensorProto.FLOAT, [1, 1]),
        ],
        [
            helper.make_tensor_value_info("z_pair", TensorProto.FLOAT, [1, 24, 2, 7, 12]),
            helper.make_tensor_value_info("z1_clean", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("next_h", TensorProto.FLOAT, [1, 64, 7, 12]),
            helper.make_tensor_value_info("rx_lat_feat", TensorProto.FLOAT, [1, 64, 7, 12]),
            helper.make_tensor_value_info("vit_delta", TensorProto.FLOAT, [1, 168, 2048]),
        ],
        [
            helper.make_node("Slice", ["y_rx", "c0", "c2016", "c1"], ["ym"]),
            helper.make_node("Reshape", ["ym", "sz"], ["z1_clean"]),
            helper.make_node("Reshape", ["z1_clean", "sz5"], ["z0_5"]),
            helper.make_node("Concat", ["z0_5", "z0_5"], ["z_pair"], axis=2),
            helper.make_node("Mul", ["prev_h", "k05"], ["nh"]),
            helper.make_node("Add", ["nh", "k00"], ["next_h"]),
            helper.make_node("Identity", ["prev_h"], ["rx_lat_feat"]),
            helper.make_node("ReduceMean", ["y_rx"], ["ym0"], axes=[1], keepdims=1),
            helper.make_node("Reshape", ["ym0", "s111"], ["ym3"]),
            helper.make_node("Expand", ["ym3", "svit"], ["vit_delta"]),
        ],
        [
            numpy_helper.from_array(np.array([0], np.int64), "c0"),
            numpy_helper.from_array(np.array([2016], np.int64), "c2016"),
            numpy_helper.from_array(np.array([1], np.int64), "c1"),
            numpy_helper.from_array(np.array([1, 24, 7, 12], np.int64), "sz"),
            numpy_helper.from_array(np.array([1, 24, 1, 7, 12], np.int64), "sz5"),
            numpy_helper.from_array(np.array([1, 1, 1], np.int64), "s111"),
            numpy_helper.from_array(np.array([1, 168, 2048], np.int64), "svit"),
            numpy_helper.from_array(np.array([0.5], np.float32), "k05"),
            numpy_helper.from_array(np.array([0.0], np.float32), "k00"),
        ],
    )

    # 3. vit_decoder: (z_pair, vit_delta) -> (rgb_base, vit_z1_tokens)
    files["vit_decoder.onnx"] = _save(
        "vit_decoder",
        [
            helper.make_tensor_value_info("z_pair", TensorProto.FLOAT, [1, 24, 2, 7, 12]),
            helper.make_tensor_value_info("vit_delta", TensorProto.FLOAT, [1, 168, 2048]),
        ],
        [
            helper.make_tensor_value_info("rgb_base", TensorProto.FLOAT, [1, 3, 4, 108, 192]),
            helper.make_tensor_value_info("vit_z1_tokens", TensorProto.FLOAT, [1, 84, 2048]),
        ],
        [
            helper.make_node("ReduceMean", ["z_pair"], ["dm"], axes=[1, 2, 3, 4], keepdims=1),
            helper.make_node("Sigmoid", ["dm"], ["ds"]),
            helper.make_node("Expand", ["ds", "sclip"], ["rgb_base"]),
            helper.make_node("Slice", ["vit_delta", "c0", "c84", "c1"], ["vit_z1_tokens"]),
        ],
        [
            numpy_helper.from_array(np.array([1, 3, 4, 108, 192], np.int64), "sclip"),
            numpy_helper.from_array(np.array([0], np.int64), "c0"),
            numpy_helper.from_array(np.array([84], np.int64), "c84"),
            numpy_helper.from_array(np.array([1], np.int64), "c1"),
        ],
    )

    # 4. px_enhancer -> rgb_v2
    files["px_enhancer.onnx"] = _save(
        "px_enhancer",
        [
            helper.make_tensor_value_info("rgb_base", TensorProto.FLOAT, [1, 3, 4, 108, 192]),
            helper.make_tensor_value_info("w_main", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("rx_lat_feat", TensorProto.FLOAT, [1, 64, 7, 12]),
            helper.make_tensor_value_info("vit_z1_tokens", TensorProto.FLOAT, [1, 84, 2048]),
            helper.make_tensor_value_info("prev_rgb_last", TensorProto.FLOAT, [1, 3, 108, 192]),
            helper.make_tensor_value_info("prev_conf", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("curr_conf", TensorProto.FLOAT, [1, 1]),
            helper.make_tensor_value_info("has_state", TensorProto.FLOAT, [1, 1]),
        ],
        [helper.make_tensor_value_info("rgb_v2", TensorProto.FLOAT, [1, 3, 4, 108, 192])],
        [helper.make_node("Identity", ["rgb_base"], ["rgb_v2"])],
    )

    # 5. tflow_vae_enc -> z_cond
    files["tflow_vae_enc.onnx"] = _save(
        "tflow_vae_enc",
        [helper.make_tensor_value_info("rgb_v2", TensorProto.FLOAT, [1, 3, 4, 108, 192])],
        [helper.make_tensor_value_info("z_cond", TensorProto.FLOAT, [1, 4, 4, 28, 48])],
        [
            helper.make_node("ReduceMean", ["rgb_v2"], ["rm"], axes=[1, 2, 3, 4], keepdims=1),
            helper.make_node("Expand", ["rm", "szc"], ["z_cond"]),
        ],
        [numpy_helper.from_array(np.array([1, 4, 4, 28, 48], np.int64), "szc")],
    )

    # 6. tflow_ctx -> (ctx_5f, w_up5)
    files["tflow_ctx.onnx"] = _save(
        "tflow_ctx",
        [
            helper.make_tensor_value_info("w_main", TensorProto.FLOAT, [1, 24, 7, 12]),
            helper.make_tensor_value_info("rx_lat_feat", TensorProto.FLOAT, [1, 64, 7, 12]),
            helper.make_tensor_value_info("vit_z1_tokens", TensorProto.FLOAT, [1, 84, 2048]),
        ],
        [
            helper.make_tensor_value_info("ctx_5f", TensorProto.FLOAT, [5, 100, 1024]),
            helper.make_tensor_value_info("w_up5", TensorProto.FLOAT, [1, 2, 5, 28, 48]),
        ],
        [
            helper.make_node("ReduceMean", ["w_main"], ["wm"], axes=[1, 2, 3], keepdims=1),
            helper.make_node("Reshape", ["wm", "s111"], ["wm3"]),
            helper.make_node("Expand", ["wm3", "sctx"], ["ctx_5f"]),
            helper.make_node("Reshape", ["wm", "s11111"], ["wm5"]),
            helper.make_node("Expand", ["wm5", "swu"], ["w_up5"]),
        ],
        [
            numpy_helper.from_array(np.array([1, 1, 1], np.int64), "s111"),
            numpy_helper.from_array(np.array([5, 100, 1024], np.int64), "sctx"),
            numpy_helper.from_array(np.array([1, 1, 1, 1, 1], np.int64), "s11111"),
            numpy_helper.from_array(np.array([1, 2, 5, 28, 48], np.int64), "swu"),
        ],
    )

    # 7. tflow_unet -> delta_5f
    files["tflow_unet.onnx"] = _save(
        "tflow_unet",
        [
            helper.make_tensor_value_info("z_5f", TensorProto.FLOAT, [1, 4, 5, 28, 48]),
            helper.make_tensor_value_info("z_cond_5f", TensorProto.FLOAT, [1, 4, 5, 28, 48]),
            helper.make_tensor_value_info("w_up5", TensorProto.FLOAT, [1, 2, 5, 28, 48]),
            helper.make_tensor_value_info("hp_map", TensorProto.FLOAT, [1, 1, 5, 28, 48]),
            helper.make_tensor_value_info("ctx_5f", TensorProto.FLOAT, [5, 100, 1024]),
            helper.make_tensor_value_info("ts_val", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("step_id_val", TensorProto.FLOAT, [1]),
        ],
        [helper.make_tensor_value_info("delta_5f", TensorProto.FLOAT, [1, 4, 5, 28, 48])],
        [helper.make_node("Mul", ["z_5f", "k01"], ["delta_5f"])],
        [numpy_helper.from_array(np.array([0.1], np.float32), "k01")],
    )

    # 8. tflow_vae_dec -> rgb_2x (1, 3, 4, 216, 384)
    files["tflow_vae_dec.onnx"] = _save(
        "tflow_vae_dec",
        [helper.make_tensor_value_info("z_out_4f", TensorProto.FLOAT, [1, 4, 4, 28, 48])],
        [helper.make_tensor_value_info("rgb_2x", TensorProto.FLOAT, [1, 3, 4, 216, 384])],
        [
            helper.make_node("ReduceMean", ["z_out_4f"], ["zm"], axes=[1, 2, 3, 4], keepdims=1),
            helper.make_node("Sigmoid", ["zm"], ["zs"]),
            helper.make_node("Expand", ["zs", "s2x"], ["rgb_2x"]),
        ],
        [numpy_helper.from_array(np.array([1, 3, 4, 216, 384], np.int64), "s2x")],
    )

    (folder / "manifest.json").write_text(
        json.dumps({"format": VIDEO_ONNX_V2_FORMAT, "output_resolution": [384, 216], "files": files}, indent=2),
        encoding="utf-8",
    )


def test_onnx_h3_video_v2_tflow_bundle_roundtrip(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from aetv import bbfm_station as station
    from aetv.bbfm_video import load_video_codec
    from aetv.bbfm_video_onnx import check_video_bundle, is_video_onnx_bundle

    bundle = tmp_path / "h3-v2-tflow-onnx"
    bundle.mkdir()
    _write_synthetic_h3_v2_tflow_onnx_bundle(bundle)

    assert is_video_onnx_bundle(bundle)
    check_video_bundle(bundle, verify=True)

    tx_codec = load_video_codec(checkpoint=bundle, device="cpu", encode=True)
    rx_codec = load_video_codec(checkpoint=bundle, device="cpu", encode=False)
    gop0 = np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 102, dtype=np.uint8)
    gop1 = np.full((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 102, dtype=np.uint8)
    y0 = tx_codec.encode_gop(gop0)
    y1 = tx_codec.encode_gop(gop1)
    assert np.isclose(float(y1[0] - y0[0]), 0.25, atol=1e-4)

    rec0 = rx_codec.decode_gop(y0)
    assert rec0.shape == (VIDEO_GOP_FRAMES, 216, 384, 3) and rec0.dtype == np.uint8
    assert rx_codec._rx_prev_z_tflow is not None
    rx_codec.reset()
    assert rx_codec._rx_prev_z_tflow is None

    bench = station.Station()
    settings = station.StationSettings(str(bundle), mode="h3video", compute="cpu")
    pcm = b"".join(encode_video_stream(tx_codec, iter([gop0, gop1]), drive=0.90))
    chunks = [pcm[i : i + 800] for i in range(0, len(pcm), 800)]
    received = list(
        bench.listen(settings, lambda: False, lambda _m: None, lambda _r: None, pcm=chunks)
    )
    assert len(received) == 2
    assert received[0].shape == (VIDEO_GOP_FRAMES, 216, 384, 3)
