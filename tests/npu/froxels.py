# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "onnx>=1.18"]
# ///
"""Regenerate Vela's portable, scene-independent FP16 lighting graph.

uv run tests/npu/froxels.py
The weights encode optical equations, not training data. No vendor operators,
custom kernels, geometry, captured lighting, environment or camera constants.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
from onnx import numpy_helper as nh


# Match the stock 1280x720 / 16px froxel pass on all three axes.
DEFAULT_GRID = (80, 45, 64)


def export(path, width, height, depth):
    nodes, constants = [], []

    def constant(value, dtype=np.float16):
        name = f"k{len(constants)}"
        constants.append(nh.from_array(np.atleast_1d(value).astype(dtype), name))
        return name

    def op(kind, *args, **attrs):
        name = f"{kind}{len(nodes)}"
        args = [x if isinstance(x, str) else constant(x) for x in args]
        nodes.append(h.make_node(kind, args, [name], name=name, **attrs))
        return name

    def field(index, count=1):
        span = (index * depth, (index + count) * depth, 1)
        return op("Slice", "input", *(constant(x, np.int64) for x in span))

    def project(x, matrix):
        return op(
            "Conv", x, matrix[:, :, None, None], np.zeros(len(matrix)),
            kernel_shape=[1, 1], pads=[0] * 4, strides=[1, 1], dilations=[1, 1], group=1,
        )

    def mul(a, b):
        return op("Mul", a, b)

    def add(a, b):
        return op("Add", a, b)

    def sub(a, b):
        return op("Sub", a, b)

    def rgb(x):
        return op("Concat", x, x, x, axis=1)

    def absorption(tau):
        # Evaluate 1-exp(-tau) directly so thin media survive FP16 cancellation.
        # Reduce to [0, 1/8], then double optical depth six times. Avoid Exp,
        # CumSum and recurrent loops on providers which cannot lower them.
        x = mul(1 / 64, sub(tau, op("Relu", sub(tau, 8))))
        a = mul(x, sub(1, mul(x, sub(0.5, mul(x, 1 / 6)))))
        for _ in range(6):
            a = mul(a, sub(2, a))
        return a

    # Channel-major fields: one column of logarithmic depth samples per ray.
    tau, albedo, emission = field(0), field(1, 3), field(4, 3)
    ambient, local, local_path = field(7, 3), field(10, 3), field(13)
    sun, sun_path = field(14, 3), field(17)
    lamps = mul(local, rgb(sub(1, absorption(local_path))))
    key = mul(sun, rgb(sub(1, absorption(sun_path))))
    source = add(emission, mul(albedo, add(ambient, add(lamps, key))))

    # Convolutions implement the exclusive differences and inclusive prefix
    # sums in parallel. A change of camera, medium or light needs no retraining.
    prefix = np.tril(np.ones((depth, depth)))
    alpha = absorption(project(tau, prefix))
    delta = project(alpha, np.eye(depth) - np.eye(depth, k=-1))
    scatter = project(mul(source, rgb(op("Relu", delta))), np.kron(np.eye(3), prefix))
    result = op("Concat", scatter, sub(1, alpha), axis=1)

    def tensor(name, count):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1, count * depth, height, width])

    graph = h.make_graph(nodes, "vela_froxels", [tensor("input", 18)], [tensor(result, 4)], constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("src/lighting/neural/froxels.onnx"))
    for name, size in zip(("width", "height", "depth"), DEFAULT_GRID):
        parser.add_argument(f"--{name}", type=int, default=size)
    args = parser.parse_args()
    export(args.output, args.width, args.height, args.depth)
