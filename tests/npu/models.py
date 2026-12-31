"""Deterministic, static ONNX fixtures. Generation and scoring are outside timed regions."""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
from onnx import numpy_helper as nh


@dataclass
class Workload:
    name: str
    data: np.ndarray  # NCHW, width contiguous
    layers: list[tuple[np.ndarray, np.ndarray]]  # OIHW, bias
    truth: np.ndarray | None = None

    @property
    def ops(self):
        # Two operations per MAC. Not a measure of physical TOPS or of copies/ReLU.
        return 2 * self.data.shape[-2] * self.data.shape[-1] * sum(w.size for w, _ in self.layers)

    def export(self, directory: Path, precision: str):
        dtype = np.float16 if precision == "fp16" else np.float32
        kind = onnx.TensorProto.FLOAT16 if precision == "fp16" else onnx.TensorProto.FLOAT
        path = directory / f"{self.name}-{precision}.onnx"
        nodes, params, value = [], [], "input"
        for i, (weight, bias) in enumerate(self.layers):
            kernel = weight.shape[-1]
            w, b, conv = f"w{i}", f"b{i}", f"conv{i}"
            params.extend([nh.from_array(weight.astype(dtype), w), nh.from_array(bias.astype(dtype), b)])
            # Spell out zero padding too: some Core ML importers require 'pad' even for 1x1.
            nodes.append(
                h.make_node(
                    "Conv",
                    [value, w, b],
                    [conv],
                    name=conv,
                    kernel_shape=[kernel] * 2,
                    pads=[kernel // 2] * 4,
                    strides=[1, 1],
                    dilations=[1, 1],
                    group=1,
                )
            )
            value = conv
            if i + 1 < len(self.layers):
                value = f"relu{i}"
                nodes.append(h.make_node("Relu", [conv], [value], name=value))
        output_shape = [1, self.layers[-1][0].shape[0], *self.data.shape[-2:]]
        graph = h.make_graph(
            nodes,
            self.name,
            [h.make_tensor_value_info("input", kind, self.data.shape)],
            [h.make_tensor_value_info(value, kind, output_shape)],
            params,
        )
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model)
        if precision == "int8":
            quantize(model, path, self.data.shape)
        else:
            onnx.save(model, path)
        self.data.astype(dtype).tofile(path.with_suffix(".bin"))
        return path, dtype


def quantize(model, path, shape):
    # QDQ, not an int8 cast. Calibrate with a separate batch from the same distribution.
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Calibration(CalibrationDataReader):
        def __init__(self):
            rng = np.random.default_rng(689)
            self.batches = (rng.standard_normal(shape, dtype=np.float32) for _ in range(4))

        def get_next(self):
            batch = next(self.batches, None)
            return None if batch is None else {"input": batch}

    # Keep the original graph (no CPU-specific fused ops) but infer all QDQ shapes.
    quant_pre_process(model, path, skip_optimization=True, skip_symbolic_shape=True)
    quantize_static(
        onnx.load(path),
        path,
        Calibration(),
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    onnx.checker.check_model(path)


def synthetic(network, sites, width):
    rng = np.random.default_rng(1975)
    dims = (width, width) if network == "gemm" else (16, width, width, 4)
    layers = []
    for inputs, outputs in pairwise(dims):
        w = rng.standard_normal((outputs, inputs, 1, 1), dtype=np.float32) / inputs**0.5
        b = rng.standard_normal(outputs, dtype=np.float32) * 0.05
        layers.append((w, b))
    # Keep FP16 rows aligned for the sweep, without a million-wide tensor.
    cols = min(1024, sites)
    while sites % cols:
        cols -= 1
    data = rng.standard_normal((1, dims[0], sites // cols, cols), dtype=np.float32)
    return Workload(f"{network}-{width}x{sites}", data, layers)


def frame(path):
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    h, w, _ = rgb.shape
    if h % 2 or w % 2:
        raise ValueError("expected even image dimensions")
    blocks = rgb.reshape(h // 2, 2, w // 2, 2, 3)
    return rgb, blocks.mean(axis=(1, 3))


def fit_upscaler(training):
    """Fit a spatial 2x subpixel filter. No test frames, downloaded models or temporal data."""
    rng = np.random.default_rng(325)
    rgb, low = frame(training)
    height, width = low.shape[:2]
    # First 27 channels preserve the raw patch. The remaining rectified filters
    # respond to local contrasts. Fit the 12 RGB subpixel outputs by ridge regression.
    filters = rng.standard_normal((37, 27))
    filters -= filters.mean(axis=1, keepdims=True)
    filters /= np.linalg.norm(filters, axis=1, keepdims=True)
    filters = np.vstack([np.eye(27), filters])
    y = rng.integers(height, size=50000)
    x = rng.integers(width, size=len(y))
    patches = np.lib.stride_tricks.sliding_window_view(
        np.pad(low, ((1, 1), (1, 1), (0, 0))), (3, 3), axis=(0, 1)
    )
    features = np.maximum(0, patches[y, x].reshape(len(y), 27) @ filters.T)
    design = np.column_stack((features, np.ones(len(y))))
    target = rgb.reshape(height, 2, width, 2, 3)[y, :, x].reshape(len(y), 12)
    fit = np.linalg.solve(design.T @ design + 0.01 * np.eye(design.shape[1]), design.T @ target)
    return [(filters.reshape(-1, 3, 3, 3), np.zeros(len(filters))), (fit[:-1].T[:, :, None, None], fit[-1])]


def image_score(truth, prediction):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    prediction = np.clip(prediction, 0, 1)
    return {
        "rgb_psnr_db": float(peak_signal_noise_ratio(truth, prediction, data_range=1)),
        "rgb_ssim": float(
            structural_similarity(
                truth,
                prediction,
                channel_axis=2,
                data_range=1,
                gaussian_weights=True,
                use_sample_covariance=False,
            )
        ),
    }


def upscale_case(layers, path):
    from PIL import Image

    truth, low = frame(path)
    controls = {}
    for method in [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC]:
        resized = [
            Image.fromarray(plane).resize(truth.shape[1::-1], method) for plane in low.transpose(2, 0, 1)
        ]
        controls[method.name] = image_score(truth, np.stack(resized, axis=2))
    return Workload(f"upscale-{path.stem}", low.transpose(2, 0, 1)[None], layers, truth), controls


def reconstruct(workload, output):
    # Depth-to-space is intentionally outside the timing; a renderer would read
    # the four packed RGB subpixels in its resolve. This is not an end-to-end FPS.
    _, _, h, w = workload.data.shape
    pixels = output.reshape(12, h, w).transpose(1, 2, 0).reshape(h, w, 2, 2, 3)
    return pixels.transpose(0, 2, 1, 3, 4).reshape(2 * h, 2 * w, 3)
