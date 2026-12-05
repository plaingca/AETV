import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from aetv.q250_directml import _frame_convolution, audio_decoder_for_directml
from aetv.settings import StationSettings
from aetv.station import Station


@pytest.mark.parametrize("stride", [3, 5])
def test_directml_audio_decoder_preserves_edge_samples(tmp_path, stride):
    kernel = 2 * stride
    pad = (stride + 1) // 2
    x = np.array([[[1, -2, 3]]], np.float32)
    weights = np.arange(1, kernel + 1, dtype=np.float32).reshape(1, 1, kernel)
    node = helper.make_node("ConvTranspose", ["x", "w", "bias"], ["y"],
                            strides=[stride], pads=[pad, pad], output_padding=[1])
    graph = helper.make_graph(
        [node], "audio_upsample", [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 3 * stride])],
        [numpy_helper.from_array(weights, "w"), numpy_helper.from_array(np.array([0.5], np.float32), "bias")],
    )
    path = tmp_path / "vae-decode.onnx"
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    onnx.save(model, path, save_as_external_data=True, size_threshold=0, location="weights.data")
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    rewritten = audio_decoder_for_directml(path)
    conv = onnx.load_from_string(rewritten).graph.node[0]
    assert "output_padding" not in {attr.name for attr in conv.attribute}
    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.model_external_initializers_file_folder_path", str(path.parent))
    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    actual = ort.InferenceSession(rewritten, opts, providers=providers).run(None, {"x": x})[0]
    np.testing.assert_array_equal(actual, expected)


def test_station_serializes_directml_audio_with_video(monkeypatch, tmp_path):
    station = Station(StationSettings(mode="Q250"))
    station.codec = SimpleNamespace(mode=SimpleNamespace(name="Q250"), device=SimpleNamespace(type="dml"))
    shapes = {
        "vae-encode": (1, 128, 70), "jscc-encode": (1, 19200),
        "jscc-decode": (1, 128, 50), "vae-decode": (1, 2, 67200),
    }
    manifest = tmp_path / "q250-audio.json"
    manifest.write_text(json.dumps({"format": "aetv-q250-split50-v1", "models": {k: k for k in shapes}}))
    ran = []

    class Session:
        def __init__(self, graph, *, sess_options, providers):
            assert station.codec_lock.locked()
            self.name = Path(graph).name
            self.providers = providers

        def get_providers(self):
            return self.providers

        def run(self, outputs, inputs):
            assert station.codec_lock.locked()
            ran.append(self.name)
            return [np.zeros(shapes[self.name], np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    monkeypatch.setattr("aetv.q250_directml.audio_decoder_for_directml", str)
    for encode in (True, False):
        station.require_q250_audio(encode=encode, model_path=str(manifest))
    assert ran == ["vae-encode", "jscc-encode", "jscc-decode", "vae-decode"]


@pytest.mark.parametrize(("frames", "stride", "taps"), [(1, 1, 3), (5, 2, 3), (4, 1, 3), (4, 1, 1)])
def test_directml_frame_convolution_preserves_causal_filter(frames, stride, taps):
    rng = np.random.default_rng(43)
    x = rng.standard_normal((1, 2, frames, 6, 8)).astype(np.float32)
    w = numpy_helper.from_array(rng.standard_normal((3, 2, taps, 3, 3)).astype(np.float32), "w")
    bias = numpy_helper.from_array(rng.standard_normal(3).astype(np.float32), "bias")
    y_shape = (1, 3, (frames - 1) // stride + 1, 6, 8)
    conv = helper.make_node(
        "Conv", ["x", "w", "bias"], ["y"], name="conv", strides=[stride, 1, 1],
        kernel_shape=[taps, 3, 3], pads=[taps - 1, 1, 1, 0, 1, 1],
    )
    graph = helper.make_graph(
        [conv], "causal", [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, y_shape)], [w, bias],
    )
    def evaluate():
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        return ReferenceEvaluator(model).run(None, {"x": x})[0]

    expected = evaluate()
    nodes = _frame_convolution(graph, conv, w, {"x": x.shape, "y": y_shape}, anchor=frames == 1)
    del graph.node[:]
    graph.node.extend(nodes)
    np.testing.assert_allclose(evaluate(), expected, atol=5e-6, rtol=2e-5)
