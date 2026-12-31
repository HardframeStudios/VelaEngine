"""Pinned data-only checkpoints. Parse GraphDef constants, never import upstream code.

The ONNX exports return the last convolution's packed subpixels (before
DepthToSpace) or SCI's additive illumination field (before clipping/division).
These pointwise operations can be fused with the final composite. Validate the
split against the unmodified upstream models, including packing order.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx import numpy_helper as nh
from tensorboard.compat.proto import graph_pb2

GITHUB = "https://raw.githubusercontent.com/"
FSRCNN = GITHUB + "Saafke/FSRCNN_Tensorflow/6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d/models/"
ESPCN = GITHUB + "fannymonori/TF-ESPCN/5c628eca82028161a53e1265cc3a5b571ab8625f/export/"
SCI = GITHUB + "Kazuhito00/SCI-ONNX-Sample/c5d4c7d33e1cbac2a2d7e50cc602ddc78a0ab979/model/"
ZOO = "https://huggingface.co/onnxmodelzoo/super-resolution-10/resolve/395472c4b6b92f788357237983d83fd913cfe7e3/"


@dataclass(frozen=True)
class Checkpoint:
    url: str
    digest: str
    license: str
    scale: int

    def read(self, root: Path, download: bool):
        path = root / self.url.rsplit("/", 1)[1]
        cached = path.is_file()
        if not cached and not download:
            raise FileNotFoundError(f"missing {path}; pass --download to fetch {self.url}")
        limit = 1 << 20
        with path.open("rb") if cached else urlopen(self.url, timeout=45) as f:
            data = f.read(limit)
        if sha256(data).hexdigest() != self.digest:
            raise ValueError(f"wrong SHA-256 for {path.name}; refusing to parse weights")
        if not cached:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data


CATALOG = {
    "fsrcnn-small": Checkpoint(
        FSRCNN + "FSRCNN-small_x2.pb",
        "429e4793d049c1ae16ddbbc322fd11c3c08831c0c20137390b4d098976a2b0d9",
        "Apache-2.0",
        2,
    ),
    "fsrcnn": Checkpoint(
        FSRCNN + "FSRCNN_x2.pb",
        "366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c",
        "Apache-2.0",
        2,
    ),
    "espcn": Checkpoint(
        ESPCN + "ESPCN_x2.pb",
        "59f77351e1d7c0057bf6fe088b4a8a07e42c468c8c8aebb674a6b4ea1823221d",
        "Apache-2.0",
        2,
    ),
    "subpixel": Checkpoint(
        ZOO + "super-resolution-10.onnx",
        "85f36ff88cc504a24af5e0602148bc56a8aa09a58eca8c0da2756f3e8186035e",
        "Apache-2.0",
        3,
    ),
    "sci-easy": Checkpoint(
        SCI + "sci_easy_512x512.onnx",
        "06175c0a0d2d5a65b1e9c6d498a605fa4e52f34137665aa21bc2e2f623d5e13f",
        "MIT",
        1,
    ),
    "sci-medium": Checkpoint(
        SCI + "sci_medium_512x512.onnx",
        "01371b63fda08c9c52131d7ba8f897346c7842bec28bcc25f22ca542df224348",
        "MIT",
        1,
    ),
    "sci-difficult": Checkpoint(
        SCI + "sci_difficult_512x512.onnx",
        "154126037b968c11836e4e39cbf4f92b5282a3aca970b440eb3715255d4c3221",
        "MIT",
        1,
    ),
}


def tensorflow_body(data):
    # These three frozen TF graphs use stride one, SAME padding and NHWC.
    # FSRCNN's ReLU(x) + alpha * (x - abs(x)) / 2 is channel PReLU.
    graph = graph_pb2.GraphDef.FromString(data)
    params, nodes, values = [], [], {}
    for node in graph.node:
        if node.op == "Const" and node.name.startswith(("alpha", "f", "b")):
            tensor = node.attr["value"].tensor
            array = (
                np.frombuffer(tensor.tensor_content, "<f4")
                if tensor.tensor_content
                else np.array(tensor.float_val, np.float32)
            )
            values[node.name] = array.reshape([d.size for d in tensor.tensor_shape.dim])
    count = sum(n.op == "Conv2D" for n in graph.node)
    value = "input"
    for i in range(1, count + 1):
        w, b, alpha, conv = f"f{i}", f"b{i}", f"alpha{i}", f"conv{i}"
        weight = values[w].transpose(3, 2, 0, 1)
        # The last scalar bias follows DepthToSpace in FSRCNN; broadcast it before the shuffle.
        bias = np.broadcast_to(values[b], weight.shape[0])
        params.extend([nh.from_array(weight, w), nh.from_array(bias, b)])
        k = weight.shape[-1]
        nodes.append(
            h.make_node(
                "Conv",
                [value, w, b],
                [conv],
                kernel_shape=[k, k],
                pads=[k // 2] * 4,
                strides=[1, 1],
                dilations=[1, 1],
                group=1,
            )
        )
        value = f"out{i}"
        if alpha in values:
            params.append(nh.from_array(values[alpha][:, None, None], alpha))
            nodes.append(h.make_node("PRelu", [conv, alpha], [value]))
        elif i < count:
            nodes.append(h.make_node("Relu", [conv], [value]))
        elif "alpha1" not in values:
            nodes.append(h.make_node("Tanh", [conv], [value]))
        else:
            value = conv
    return nodes, params, "input", value


def export(name, data, shape, half=True):
    spec = CATALOG[name]
    if spec.scale == 2:
        nodes, params, src, dst = tensorflow_body(data)
    else:
        graph = onnx.load_from_string(data).graph
        params = graph.initializer
        # Both upstream graphs have a seven-node convolutional trunk.
        nodes = graph.node[:7]
        src, dst = graph.input[0].name, nodes[-1].output[0]
    kind = onnx.TensorProto.FLOAT16 if half else onnx.TensorProto.FLOAT
    if half:
        params = [nh.from_array(nh.to_array(p).astype(np.float16), p.name) for p in params]
    channels = 3 if spec.scale == 1 else spec.scale**2
    result = h.make_graph(
        nodes,
        name,
        [h.make_tensor_value_info(src, kind, shape)],
        [h.make_tensor_value_info(dst, kind, [1, channels, *shape[-2:]])],
        params,
    )
    model = h.make_model(result, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def sci_kernels(data):
    """Little-endian vec4 columns for the GPU-only SCI control, FP16-rounded."""
    graph = onnx.load_from_string(data).graph
    params = {p.name: nh.to_array(p).astype(np.float16) for p in graph.initializer}
    layers = [node for node in graph.node if node.op_type == "Conv"]
    if len(layers) != 3:
        raise ValueError("expected three SCI convolutions")
    packed = np.zeros((3, 28, 4), dtype="<f4")
    for i, node in enumerate(layers):
        _, w, b = node.input
        packed[i, :27, :3] = params[w].transpose(2, 3, 1, 0).reshape(27, 3)
        packed[i, 27, :3] = params[b]
        packed[i, 27, 3] = i
    return b"SCI1" + packed.tobytes()


def reconstruct(source, output, scale):
    # SCI predicts additive light, not the enhanced RGB image. Apply the
    # original division at native resolution even for a low-res prediction.
    if scale == 1:
        light = output.transpose(1, 2, 0)
        if light.shape != source.shape:
            light = cv.resize(light, source.shape[1::-1], interpolation=cv.INTER_LINEAR)
        return np.clip(source / np.clip(source + light, 1e-4, 1), 0, 1)
    _, h0, w0 = output.shape
    luma = output.transpose(1, 2, 0).reshape(h0, w0, scale, scale).transpose(0, 2, 1, 3)
    return luma.reshape(h0 * scale, w0 * scale)


def verify(name, data, directory):
    # Check the original graphs, not just CPU vs NPU on our own conversion.
    spec = CATALOG[name]
    side = {1: 512, 2: 64, 3: 224}[spec.scale]
    channels = 3 if spec.scale == 1 else 1
    rgb = np.random.default_rng(57).random((side, side, channels), dtype=np.float32)
    tensor = rgb.transpose(2, 0, 1)[None]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1

    def cpu(blob):
        session = ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])
        return session.run(None, {session.get_inputs()[0].name: tensor})[-1][0]

    split = reconstruct(rgb, cpu(export(name, data, tensor.shape, half=False)), spec.scale)
    if spec.scale == 2:
        original = cv.dnn_superres.DnnSuperResImpl_create()
        original.readModel(str(directory / spec.url.rsplit("/", 1)[1]))
        original.setModel(name.split("-")[0], 2)
        reference = original.upsample(rgb[:, :, 0] * 255)
        # OpenCV quantizes its output to uint8 for single-channel input.
        error = float(np.max(abs(np.clip(split, 0, 1) - reference.astype(np.float32) / 255)))
        limit = 1.1 / 255
    else:
        original = cpu(data)
        reference = original.transpose(1, 2, 0) if spec.scale == 1 else original[0]
        error = float(np.max(abs(split - reference)))
        limit = 1e-4
    if not np.isfinite(error) or error > limit:
        raise ValueError(f"{name}: original-vs-export max error {error:.6f} > {limit:.6f}")
    return error
