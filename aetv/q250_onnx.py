"""Keep the published Q250 decoder's large spatial averages finite on GPU."""

from pathlib import Path


def decoder_with_fp32_pooling(path: Path) -> bytes | None:
    """Patch FP16 pixel-refiner pooling while preserving weight file offsets."""
    import onnx

    graph = onnx.load(path, load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(graph)
    types = {value.name: value.type.tensor_type.elem_type for value in inferred.graph.value_info}
    revised = []
    for node in graph.graph.node:
        if (node.op_type == "ReduceMean" and node.name.startswith("/px_refiner/")
                and types.get(node.input[0]) == onnx.TensorProto.FLOAT16):
            source, target = node.input[0], node.output[0]
            input32, output32 = f"{source}/pool_fp32", f"{target}/pool_fp32"
            revised.append(onnx.helper.make_node("Cast", [source], [input32], to=onnx.TensorProto.FLOAT))
            node.input[0], node.output[0] = input32, output32
            revised.append(node)
            revised.append(onnx.helper.make_node("Cast", [output32], [target], to=onnx.TensorProto.FLOAT16))
        else:
            revised.append(node)
    if len(revised) == len(graph.graph.node):
        return None
    del graph.graph.node[:]
    graph.graph.node.extend(revised)
    return graph.SerializeToString()
