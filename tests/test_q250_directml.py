import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from aetv.q250_directml import _frame_convolution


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
