"""DirectML graph adaptations for Q250 video and stereo audio."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


# The rewrites use the named layers, padding and rotary-attention layout of
# this export. A custom or newly published graph uses ordinary ONNX inference.
ENCODER_SHA256 = "ecb948fffabbb13848fd8cf7234ee31d825b5aaba91ee09fe3a1564e7a751903"
DECODER_SHA256 = "8c1eea696a21579a30dc7a4c2a8bcb636289aea415fc4ead7bd621cfc008c548"


def audio_decoder_for_directml(path: Path) -> str | bytes:
    """Fold 1D ConvTranspose output padding into the explicit end padding."""
    model = onnx.load(path, load_external_data=False)
    changed = False
    for node in model.graph.node:
        if node.op_type != "ConvTranspose" or node.domain:
            continue
        attrs = {attr.name: attr for attr in node.attribute}
        if "output_padding" not in attrs or "pads" not in attrs or "output_shape" in attrs:
            continue
        output_padding, pads = attrs["output_padding"].ints, attrs["pads"].ints
        if len(output_padding) == 1 and len(pads) == 2 and 0 < output_padding[0] <= pads[1]:
            # ORT 1.23's DirectML provider rejects output_padding on the
            # stride-3 and stride-5 layers. Cropping fewer samples from the
            # right edge preserves the values as well as the output length.
            pads[1] -= output_padding[0]
            node.attribute.remove(attrs["output_padding"])
            changed = True
    return model.SerializeToString() if changed else str(path)


class _Layer:
    def __init__(self, graph, name):
        self.graph = graph
        self.prefix = name + "/dml/"
        self.nodes = []

    def indices(self, values):
        name = self.prefix + f"index{len(self.graph.initializer)}"
        self.graph.initializer.append(numpy_helper.from_array(np.asarray(values, np.int64), name))
        return name

    def op(self, kind, inputs, label, *, output=None, **attrs):
        name = self.prefix + label
        result = output or name
        self.nodes.append(helper.make_node(kind, inputs, [result], name=name, **attrs))
        return result

    def reshape(self, tensor, shape, label):
        return self.op("Reshape", [tensor, self.indices(shape)], label)


def _frame_convolution(graph, node, weights, shapes, anchor):
    """A 3D filter is a 2D filter over the channels of adjacent frames."""
    out_channels, channels, taps, kh, kw = weights.dims
    _, _, _, height, width = shapes[node.input[0]]
    _, _, frames, out_h, out_w = shapes[node.output[0]]
    # The decoder re-encodes exactly one reconstructed frame as its next anchor.
    if anchor:
        frames = 1
    if not all((height, width, frames, out_h, out_w)):
        return [node]
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    step, sy, sx = attrs["strides"]
    lead, top, left, _, bottom, right = attrs["pads"]
    spatial = dict(kernel_shape=[kh, kw], strides=[sy, sx], pads=[top, left, bottom, right])
    layer = _Layer(graph, node.name)
    data, kernel, *bias = node.input
    major = layer.op("Transpose", [data], "time_major", perm=[0, 2, 1, 3, 4])
    if taps == 1 or (frames == 1 and lead == taps - 1):
        if taps > 1:
            kernel = layer.op("Gather", [kernel, layer.indices(taps - 1)], "last_tap", axis=2)
        plane = layer.reshape(major, [-1, channels, height, width], "batch")
        filt = layer.reshape(kernel, [out_channels, channels, kh, kw], "filter")
        result = layer.op("Conv", [plane, filt, *bias], "conv", **spatial)
    else:
        plane = layer.reshape(major, [1, -1, height, width], "time_channels")
        kernel = layer.op("Transpose", [kernel], "time_outer", perm=[0, 2, 1, 3, 4])
        kernel = layer.reshape(kernel, [out_channels, taps * channels, kh, kw], "filter")
        axis = layer.indices([1])
        outputs = []
        for frame in range(frames):
            first = frame * step - lead
            begin = layer.indices([max(0, first) * channels])
            end = layer.indices([(first + taps) * channels])
            window = layer.op("Slice", [plane, begin, end, axis], f"window{frame}")
            filt = kernel
            if first < 0:
                # The missing past frames are all zero. Omit their filter taps.
                start = layer.indices([-first * channels])
                stop = layer.indices([taps * channels])
                filt = layer.op("Slice", [kernel, start, stop, axis], f"filter{frame}")
            outputs.append(layer.op("Conv", [window, filt, *bias], f"conv{frame}", **spatial))
        result = outputs[0] if frames == 1 else layer.op("Concat", outputs, "stack", axis=0)
    result = layer.reshape(result, [1, frames, out_channels, out_h, out_w], "unbatch")
    layer.op("Transpose", [result], "restore", output=node.output[0], perm=[0, 2, 1, 3, 4])
    return layer.nodes


def _group_norm(graph, norm, named, producers, consumers, initializers, shapes):
    prefix = norm.name.rsplit("/", 1)[0] + "/"
    per_frame = prefix.startswith("/encoder/")
    affine = named[prefix + "Add"]
    output = named[prefix + "Transpose_1"].output[0] if per_frame else affine.output[0]
    scale = producers[affine.input[0]].input[1]
    channels = int(np.prod(initializers[scale].dims))
    groups = len(numpy_helper.to_array(producers[norm.input[1]].attribute[0].t))
    activation = 0
    users = consumers.get(output, [])
    sigmoid = next((n for n in users if n.op_type == "Sigmoid"), None)
    if sigmoid is not None and len(users) == 2:
        silu = next((n for n in users if n.op_type == "Mul" and sigmoid.output[0] in n.input), None)
        if silu is not None:
            activation, output = 1, silu.output[0]
    if per_frame:
        transpose = named[prefix + "Transpose"]
        data = transpose.output[0]
        _, _, frames, height, width = shapes[transpose.input[0]]
        frames = frames or 1  # single-frame recurrent decoder anchor
        flat = [frames, channels, height, width]
        restored = [1, frames, channels, height, width]
    else:
        data = named[prefix + "Reshape"].input[0]
        _, _, frames, height, width = shapes[data]
        flat = [1, channels, frames * height, width]
        restored = [1, channels, frames, height, width]
    layer = _Layer(graph, norm.name)
    x = layer.reshape(data, flat, "input")
    gamma = layer.reshape(scale, [channels], "gamma")
    beta = layer.reshape(affine.input[1], [channels], "beta")
    value = layer.op("GroupNorm", [x, gamma, beta], "group_norm", domain="com.microsoft",
                     groups=groups, epsilon=norm.attribute[0].f, activation=activation, channels_last=0)
    value = layer.op("Reshape", [value, layer.indices(restored)], "output", output=None if per_frame else output)
    if per_frame:
        layer.op("Transpose", [value], "restore", output=output, perm=[0, 2, 1, 3, 4])
    return output, layer.nodes


def directml_graph(model, *, decoder):
    graph = model.graph
    named = {node.name: node for node in graph.node}
    producers = {value: node for node in graph.node for value in node.output}
    initializers = {value.name: value for value in graph.initializer}
    consumers = {}
    for node in graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)
        if node.op_type == "Conv" and node.name.startswith("/encoder/"):
            pad = producers[node.input[0]]
            if pad.op_type == "Concat" and producers[pad.input[0]].op_type == "Expand":
                # The export implements causal padding by concatenating two
                # zero planes. Expose it to shape inference and the 2D filters.
                node.input[0] = pad.input[-1]
                next(a for a in node.attribute if a.name == "pads").ints[0] = 2
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in inferred.graph.value_info}
    del inferred
    replacements = {}
    for node in graph.node:
        if node.op_type == "Conv" and node.input[1] in initializers and len(initializers[node.input[1]].dims) == 5:
            anchor = decoder and node.name.startswith(("/encoder/", "/quant_conv/"))
            replacements[node.output[0]] = _frame_convolution(graph, node, initializers[node.input[1]], shapes, anchor)
        elif node.op_type == "InstanceNormalization" and node.name.startswith(("/encoder/", "/px_refiner/body/")):
            out, nodes = _group_norm(graph, node, named, producers, consumers, initializers, shapes)
            replacements[out] = nodes
        elif node.name.startswith("/decoder/transformer_blocks.") and node.name.endswith("/attn/Reshape_1"):
            # After rotary embedding, Q, K and V are already [1, tokens, 32, 64].
            # The native operator applies the same 1/sqrt(64) scaling.
            prefix = node.name.rsplit("/", 1)[0] + "/"
            layer = _Layer(graph, node.name)
            qkv = [layer.reshape(named[prefix + name].input[0], [0, 0, -1], name)
                   for name in ("Transpose", "Transpose_2", "Transpose_1")]
            layer.op("MultiHeadAttention", qkv, "attention", output=node.output[0],
                     domain="com.microsoft", num_heads=32)
            replacements[node.output[0]] = layer.nodes
    revised = [replacement for node in graph.node for replacement in replacements.get(node.output[0], [node])]
    del graph.node[:]
    graph.node.extend(revised)
    if not any(op.domain == "com.microsoft" for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return model.SerializeToString()


def create_sessions(ort, encoder_path: Path, decoder_path: Path, decoder_model, sha256_file):
    if sha256_file(encoder_path) != ENCODER_SHA256 or sha256_file(decoder_path) != DECODER_SHA256:
        return None
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # The large operators run on the GPU. Leave host cores available to the
    # four-channel radio receiver, especially when TX and RX run together.
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("ep.dml.enable_graph_capture", "1")
    options.add_session_config_entry("session.model_external_initializers_file_folder_path", str(decoder_path.parent))
    # ORT 1.23 builds the fixed-shape DML partitions under this session option.
    # Inputs and outputs live on the CPU. Run without replaying device addresses
    # so ORT waits for readback while the radio and Qt threads can hold the GIL.
    run_options = ort.RunOptions()
    run_options.add_run_config_entry("gpu_graph_id", "-1")
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    sessions = []
    for path, decoder in ((encoder_path, False), (decoder_path, True)):
        graph = (onnx.load_from_string(decoder_model) if decoder and isinstance(decoder_model, bytes)
                 else onnx.load(path, load_external_data=False))
        session = ort.InferenceSession(directml_graph(graph, decoder=decoder), options, providers=providers)
        if "DmlExecutionProvider" not in session.get_providers():
            raise RuntimeError("DirectML could not initialize the Q250 session")
        # Compile and validate both graphs before starting the hardware.
        warm = {v.name: np.zeros(v.shape, np.float16) for v in session.get_inputs()}
        if "weights" in warm:
            warm["weights"].fill(1)
        if not all(np.isfinite(v).all() for v in session.run(None, warm, run_options)):
            raise RuntimeError("DirectML Q250 graph warm-up returned non-finite values")
        sessions.append(session)
    return sessions[0], sessions[1], run_options
