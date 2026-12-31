"""Camera-dependent second pass for weather.py --transport.

No custom operators. One NCHW site packs 16 independent XZ surface cells and
one world-space ray. Convolutions along channels implement prefix integrals
without a serial scan, a recurrent network or a GPU compute shader. The first
(weather) model is learned; these weights encode the optical equations.
"""

import itertools
import json
import struct
import subprocess as sp

import lab
import numpy as np
import onnx
import weather_model
from onnx import helper as h
from onnx import numpy_helper as nh
from scipy.ndimage import gaussian_filter

DEPTHS = 16
STEPS = 2 * DEPTHS
LIGHT = 11
# From grass to canopy. Broad-leaf patches and rocks use the same effective
# filled fraction of their bounding boxes; the shader accounts for leaf pairs.
SKY_DEPTH = (0.20, 0.32, 0.34)
FILLED_FRACTION = 0.29
BOUNDS = {
    # width, floor, height, far distance, extinction per metre
    "garden": (128.0, -0.5, 5.4, 68.0, 0.105),
    "terrain": (1600.0, -80.0, 135.0, 710.0, 0.0092),
}


def understory(path, side):
    """Projected blocker area per square metre, not a baked AO result.

    Splat actual Garden bounds at three probe heights. Broaden the footprint
    for wide patches, but limit their reach: these are local occluders. Tree
    crowns enter separately through the learned gap and transmission fields.
    """
    x, z, radius, top = np.fromfile(path, "<f4").reshape(-1, 4).T
    span = BOUNDS["garden"][0]
    spacing = span / side
    area = np.zeros((3, side, side), np.float32)
    grid = np.linspace(-span / 2, span / 2, side + 1)
    for level, y in zip(area, (0.0, 0.55, 2.0)):
        projected = 2 * radius * np.clip(top - y, 0, 1.5)
        for lo, hi, width in ((0, 0.4, 0.24), (0.4, 0.85, 0.4), (0.85, np.inf, 0.62)):
            keep = (lo <= radius) & (radius < hi)
            cells = np.histogram2d(z[keep], x[keep], bins=grid, weights=projected[keep])[0]
            level += gaussian_filter(cells, width / spacing, mode="constant") / spacing**2
    return area.reshape(3, DEPTHS, side // 8, side // 2)


def export(path, scene, side, blockers=None, *, fog_only=False):
    nodes, params = [], []
    conv_weights = 0

    def constant(value, dtype=np.float16):
        name = f"k{len(params)}"
        params.append(nh.from_array(np.atleast_1d(value).astype(dtype), name))
        return name

    def op(kind, *inputs, **attrs):
        name = f"{kind}{len(nodes)}"
        args = [x if isinstance(x, str) else constant(x) for x in inputs]
        nodes.append(h.make_node(kind, args, [name], name=name, **attrs))
        return name

    def planes(start, count):
        indices = [constant(v, np.int64) for v in (start, start + count, 1)]
        return op("Slice", "input", *indices)

    def project(x, matrix, bias=None):
        nonlocal conv_weights
        conv_weights += matrix.size
        return op(
            "Conv",
            x,
            matrix[:, :, None, None],
            np.zeros(len(matrix)) if bias is None else bias,
            kernel_shape=[1, 1],
            pads=[0] * 4,
            strides=[1, 1],
            dilations=[1, 1],
            group=1,
        )

    def add(a, b):
        return op("Add", a, b)

    def sub(a, b):
        return op("Sub", a, b)

    def mul(a, b):
        return op("Mul", a, b)

    def unit(x):
        return sub(1.0, op("Relu", sub(1.0, op("Relu", x))))

    def color(r, g, b):
        return np.repeat([r, g, b], DEPTHS)[None, :, None, None]

    def rgb(x):
        return op("Concat", x, x, x, axis=1)

    def absorb(tau):
        # A short polynomial for 1-exp(-tau/8), doubled three times. Avoid
        # cancellation for thin mist and an unsupported FP16 Exp operator.
        u = mul(0.125, sub(tau, op("Relu", sub(tau, 1.55))))
        alpha = mul(u, sub(1.0, mul(u, sub(0.5, mul(1 / 6, u)))))
        for _ in range(3):
            alpha = mul(alpha, sub(2.0, alpha))
        return alpha

    levels = 4 if side == 256 else 10
    # Both graphs consume the same contiguous ray/light suffix. Keeping the
    # quadrature here in one place prevents drift between fast and full views.
    start = 0 if fog_only else (5 + levels) * DEPTHS
    channels = start + 6 * STEPS + LIGHT
    _, base, height, distance, extinction = BOUNDS[scene]
    low, high, w0, w1, edge, beam = (planes(start + i * STEPS, STEPS) for i in range(6))
    cosine = op("Relu", planes(channels - 10, 1))
    rgb_weights = np.eye(3).repeat(DEPTHS, axis=0)
    sun, sky = (project(planes(channels - i, 3), rgb_weights) for i in (9, 6))

    # Independently integrate extinction to every sample along the eye ray.
    widths = 0.977 * distance * extinction * np.diff(np.linspace(0, 1, STEPS + 1) ** 2)
    density = mul(op("Relu", add(mul(low, w0), mul(high, w1))), edge)
    prefix = np.tril(np.ones((STEPS, STEPS)))
    alpha = absorb(project(density, prefix * widths))

    # Differences of accumulated opacity are T_before * (1 - T_segment).
    # Modulate each interval by its own warm sun lobe, not an endpoint sample.
    delta = project(alpha, np.eye(STEPS) - np.eye(STEPS, k=-1))
    sunlight = project(mul(delta, add(0.48, mul(1.04, unit(beam)))), prefix[1::2])
    opacity = project(alpha, np.eye(STEPS)[1::2])
    power = cosine
    for _ in range(3):
        power = mul(power, power)
    phase = add(0.013, mul(0.082, mul(cosine, power)))
    ambient = mul(mul(sky, color(0.76, 0.92, 1.14)), rgb(opacity))
    scatter = add(ambient, mul(sun, rgb(mul(sunlight, phase))))
    fog = [mul(scatter, color(0.5, 1, 1)), opacity]

    def with_surfaces():
        cloud, shadow, bounce, gap = (unit(planes(i * DEPTHS, DEPTHS)) for i in range(4))
        elevation = planes(channels - LIGHT, 1)
        ground = project(planes(channels - 3, 3), rgb_weights)

        # Plane-parallel column shadow: integrate only the fraction of each
        # interval above the height field. The capped air mass approximates
        # 1/sin(elevation) at 0.25, 0.5 and 1. No terrain or CSM readback.
        scale = 200 if scene == "terrain" else 5.2
        dz = height / (levels - 1)
        repeat = np.tile(np.eye(DEPTHS), (levels - 1, 1))
        bias = np.repeat((base + 0.5 * scale) / dz + np.arange(1, levels), DEPTHS)
        elevation_map = planes(4 * DEPTHS, DEPTHS)
        above = unit(project(elevation_map, -repeat * (scale / dz), bias))
        # Overlap adjacent planes instead of multiplying by a mostly-zero
        # 144×160 matrix on the portable CPU and GPU backends.
        size = (levels - 1) * DEPTHS
        low_density = op("Relu", planes(5 * DEPTHS, size))
        high_density = op("Relu", planes(6 * DEPTHS, size))
        vertical = project(mul(add(low_density, high_density), above), repeat.T * (0.5 * dz * extinction))
        mass = add(sub(3.0, mul(2.0, elevation)), mul(6.0, op("Relu", sub(0.5, elevation))))
        mass = sub(mass, mul(8.0, op("Relu", sub(0.25, elevation))))
        loss = absorb(mul(vertical, mass))
        transmission = sub(1.0, loss)

        # Diffuse irradiance is affine in bent-normal Y. Compute its two ends,
        # plus direct visibility below and above the canopy, once per world site.
        direct = add(0.54, mul(0.46, cloud))
        through = mul(direct, transmission)
        if scene == "garden":
            through = mul(through, add(0.18, mul(0.82, shadow)))
        else:
            direct = through
        tint = add(color(0.62, 0.81, 1.17), mul(color(0.40, 0.32, -0.01), rgb(gap)))
        fill = mul(mul(sky, color(0.17, 0.42, 0.17)), rgb(mul(sub(1.0, gap), cloud)))
        # Return a soft, approximately isotropic fraction of the lost direct
        # beam as diffuse skylight instead of leaving black patches under fog.
        fill = add(fill, mul(mul(sun, color(0.031, 0.04, 0.053)), rgb(mul(loss, cloud))))
        reflected = mul(mul(sun, color(0.053, 0.086, 0.096)), rgb(mul(bounce, transmission)))
        lower = add(mul(ground, tint), add(fill, mul(0.38, reflected)))
        upper = add(mul(sky, tint), add(fill, reflected))
        if scene == "garden":
            canopy = add(color(0.59, 0.71, 0.89), mul(color(0.41, 0.29, 0.11), rgb(shadow)))
            lower, upper = mul(canopy, lower), mul(canopy, upper)

        outputs = [lower, through, upper, direct, *fog]
        if blockers is not None:
            # Cosine-weighted sky / lateral obstruction. Fill from scattering
            # weakens the occlusion as the sun column becomes more opaque.
            sites = blockers.reshape(1, 3 * DEPTHS, side // 8, side // 2)
            sky_block = mul(color(*SKY_DEPTH), rgb(sub(1.0, gap)))
            local = add(sky_block, sites * FILLED_FRACTION)
            contrast = rgb(add(0.65, mul(0.35, transmission)))
            visibility = sub(1.0, absorb(mul(local, contrast)))
            outputs.extend([visibility, elevation_map])
        return outputs

    outputs = fog if fog_only else with_surfaces()
    output = op("Concat", *outputs, axis=1)

    def tensor(name, count):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1, count, side // 8, side // 2])

    count = (4 if fog_only else 16 if blockers is not None else 12) * DEPTHS
    graph = h.make_graph(nodes, path.stem, [tensor("input", channels)], [tensor(output, count)], params)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    # Same convention as models.Workload.ops: two ops per convolution MAC.
    return 2 * (side * side // DEPTHS) * conv_weights


def test_pose(scene):
    """A low sun straight ahead at a reproducible eye height."""
    if scene == "garden":
        eye = [0, 1.46, 0]
        colors = [9.3, 3.35, 1.12, 0.246, 0.188, 0.33, 0.113, 0.065, 0.058]
    else:
        eye = [18, 23, 20]
        colors = [6.4, 3.45, 1.59, 0.35, 0.41, 0.57, 0.13, 0.095, 0.07]
    return np.array([*eye, 0.0, 0.0, -1.0, *colors], dtype="<f4")


def fixture(scene, weather, source):
    """An independent gather at a reproducible pose, including the azimuth seam."""
    view = test_pose(scene)
    eye = view[:3]
    side = weather.shape[-1]
    height, width = side // 8, side // 2
    levels = 4 if side == 256 else 10
    start = (5 + levels) * DEPTHS
    data = np.empty((start + 6 * STEPS + LIGHT, height, width), np.float32)
    data[: 4 * DEPTHS] = weather[:4].reshape(-1, height, width)
    data[4 * DEPTHS : 5 * DEPTHS] = np.fromfile(source, dtype=np.float16, count=side * side).reshape(
        -1, height, width
    )
    unique = [8, 9, 10, 11, 13, 14, 15, 17, 18, 19][:levels]
    data[5 * DEPTHS : start] = weather[unique].reshape(-1, height, width)
    q = np.arange(width, dtype=np.float32) * 4 / (width - 1) - 2
    x = 1 - abs(q)
    z = np.copysign(1 - abs(x), q)
    y = np.arange(height, dtype=np.float32)[:, None] * 2 / (height - 1) - 1
    y *= abs(y)
    horizontal = np.sqrt(1 - y * y) / np.hypot(x, z)
    sx, sy, sz = view[3:6]
    data[-LIGHT] = sy
    data[-10] = (sx * x + sz * z) * horizontal + sy * y
    data[-9:] = view[6:, None, None]
    span, floor, thickness, far, _ = BOUNDS[scene]
    low, high, a, b, edge, beam = data[start:-LIGHT].reshape(6, STEPS, height, width)

    def smooth(v):
        f = np.clip(v, 0, 1)
        return f * f * (3 - 2 * f)

    for k in range(STEPS):
        d = far * (0.023 + 0.977 * ((k / STEPS) ** 2 + ((k + 1) / STEPS) ** 2) / 2)
        u = np.floor(side * (0.5 + (eye[0] + d * horizontal * x) / span)).astype(int)
        v = np.floor(side * (0.5 + (eye[2] + d * horizontal * z) / span)).astype(int)
        margin = np.minimum(np.minimum(u, v), side - 1 - np.maximum(u, v))
        edge[k] = smooth((margin + 0.5) / (side * 0.095))
        u, v = np.clip(u, 0, side - 1), np.clip(v, 0, side - 1)
        h0 = np.clip((eye[1] + d * y - floor) / thickness, 0, 1)
        fade = smooth(h0 / 0.08) * smooth((1 - h0) / 0.19)
        level = h0 * (levels - 1)
        i = np.minimum(level.astype(int), levels - 2)
        a[k], b[k] = fade * (1 - level + i), fade * (level - i)
        channels = 8 + i + i // 3
        low[k], high[k] = weather[channels, v, u], weather[channels + 1, v, u]
        beam[k] = weather[2, v, u]
    return data.astype(np.float16)


def reference(scene, inputs, blockers=None):
    """Float32 serial Beer–Lambert solution, independent of the ONNX approximation."""
    x = inputs.astype(np.float32)
    shape = (DEPTHS, *x.shape[1:])
    cloud, shadow, bounce, gap = np.clip(x[: 4 * DEPTHS].reshape(4, *shape), 0, 1)
    start = len(x) - LIGHT - 6 * STEPS
    low, high, a, b, edge, beam = x[start:-LIGHT].reshape(6, STEPS, *x.shape[1:])
    y = (x[4 * DEPTHS : 5 * DEPTHS] - 0.5) * (200 if scene == "terrain" else 5.2)
    column = np.maximum(0, x[5 * DEPTHS : start].reshape(-1, *shape))
    _, base, height, far, extinction = BOUNDS[scene]
    dz = height / (len(column) - 1)
    depth = np.zeros_like(y)
    for i, (lower, upper) in enumerate(itertools.pairwise(column)):
        length = np.clip(base + (i + 1) * dz - y, 0, dz)
        depth += length * (lower + upper) / 2
    mass = np.interp(x[-LIGHT, 0, 0], [0.25, 0.5, 1.0], [4.0, 2.0, 1.0])
    transmission = np.exp(-np.minimum(depth * extinction * mass, 1.55))
    sun, sky, ground = x[-9:, 0, 0].reshape(3, 3, 1, 1, 1)

    def rgb(r, g, b):
        return np.array([r, g, b], dtype=np.float32)[:, None, None, None]

    direct = 0.54 + cloud * 0.46
    tint = rgb(0.62, 0.81, 1.17) * (1 - gap) + rgb(1.02, 1.13, 1.16) * gap
    canopy = rgb(0.59, 0.71, 0.89) * (1 - shadow) + shadow if scene == "garden" else 1
    fill = sky * rgb(0.17, 0.42, 0.17) * (1 - gap) * cloud
    fill += sun * rgb(0.031, 0.04, 0.053) * (1 - transmission) * cloud
    bounce_light = sun * rgb(0.053, 0.086, 0.096) * bounce * transmission
    lower = (ground * tint + fill + 0.38 * bounce_light) * canopy
    upper = (sky * tint + fill + bounce_light) * canopy
    through = direct * transmission
    if scene == "garden":
        through *= 0.18 + 0.82 * shadow
    else:
        direct = through
    widths = np.diff(far * (0.023 + 0.977 * (np.arange(STEPS + 1) / STEPS) ** 2))
    density = np.maximum(0, low * a + high * b) * edge
    tau = np.minimum(1.55, np.cumsum(widths[:, None, None] * extinction * density, axis=0))
    opacity = -np.expm1(-tau)
    illuminated = np.diff(opacity, axis=0, prepend=0) * (0.48 + 1.04 * np.clip(beam, 0, 1))
    phase = 0.013 + 0.082 * np.maximum(x[-10], 0) ** 9
    air = sky * rgb(0.76, 0.92, 1.14) * opacity[1::2] + sun * phase * illuminated.cumsum(axis=0)[1::2]
    result = [*lower, through, *upper, direct, *(air * rgb(0.5, 1, 1)), opacity[1::2]]
    if blockers is not None:
        area = blockers * FILLED_FRACTION + rgb(*SKY_DEPTH) * (1 - gap)
        optical = np.minimum(area * (0.65 + 0.35 * transmission), 1.55)
        result.extend([*np.exp(-optical), x[4 * DEPTHS : 5 * DEPTHS]])
    return np.stack(result)


def usable(row, selection):
    endpoint = selection.get("endpoint", {})
    if endpoint.get("provider") == "CoreMLExecutionProvider":
        expected = "NeuralEngine" if endpoint["kind"] == "NPU" else "GPU"
        return row["status"] == "measured" and set(row["plan_ops"]) == {expected}
    return row["status"] not in ("rejected", "plan_mismatch")


def probe(args, scene, request, graph, stem, weather, blockers=None, *, fog_only=False):
    """Require each graph to run on the requested endpoint before selecting it."""
    inputs = fixture(scene, weather, args.out / request["case"]["input"])
    truth = reference(scene, inputs, blockers)
    name = f"{stem}-transport"
    if fog_only:
        inputs = inputs[-(6 * STEPS + LIGHT) :]
        truth = truth[8:12]
        name = f"{stem}-fog"
    inputs.tofile(args.out / f"{name}.bin")
    case = dict(request["case"], model=graph.name, input=f"{name}.bin", output=f"{name}.raw")
    row = lab.invoke(args, {**request, "case": case}, name)
    if not usable(row, case["selection"]):
        print(name, row["status"], row.get("plan_ops"), flush=True)
        return row
    values = np.fromfile(args.out / case["output"], dtype=np.float16).astype(np.float32).reshape(truth.shape)
    diff = np.abs(truth - values)
    offset = 0 if fog_only else 8
    row["mae"] = {
        "inscatter": float(diff[offset : offset + 3].mean()),
        "opacity": float(diff[offset + 3].mean()),
    }
    if not fog_only:
        row["mae"]["irradiance_visibility"] = float(diff[:8].mean())
    if blockers is not None and not fog_only:
        row["mae"]["ambient"] = float(diff[12:15].mean())
    row["max_error"] = float(diff.max())
    if not np.isfinite(values).all() or row["max_error"] > 0.015:
        raise ValueError(f"{name}: transport diverged: {row['max_error']}")
    opacity = values[offset + 3]
    if np.min(np.diff(opacity, axis=0)) < -0.002 or opacity.max() < 0.1:
        raise ValueError(f"{name}: empty or non-monotonic opacity")
    print(f"{name}: {row['inference']} {row['plan_ops']} MAE {row['mae']}", flush=True)
    return row


def check_stream(args, scene, path):
    """Check both graphs together, layout, camera response and independent light controls."""
    case = json.loads(path.read_text())["case"]
    side = 256 if args.quality == "balanced" else 512
    view = test_pose(scene)
    above = view.copy()
    above[1] = 2 * BOUNDS[scene][3]
    dark = view.copy()
    dark[6:] = 0
    moved = view.copy()
    moved[0] += BOUNDS[scene][3] / 5
    noon = view.copy()
    noon[3:6] = [0, 1, 0]
    command = struct.pack("<8i2f", *([0] * 8), weather_model.RAIN, weather_model.COLD)
    dry = struct.pack("<8i2f", *([0] * 8), 0.06, 0.04)
    split = "fog_transport" in case
    full = b"\x00" if split else b""
    commands = view.tobytes() + b"".join(
        full + command + pose.tobytes() for pose in (moved, above, dark, noon)
    )
    commands += full + dry + view.tobytes() + full + command + view.tobytes()
    if split:
        # Repeat the same poses on cached weather, including the empty volume.
        # Relight once with a stationary eye and once after a camera change.
        commands += b"".join(b"\x02" + pose.tobytes() for pose in (moved, above, view))
        commands += b"".join(b"\x01" + pose.tobytes() for pose in (dark, noon, moved))
        commands += b"\x02" + view.tobytes() + full + dry + view.tobytes() + b"\x02" + view.tobytes()
    with (args.out / f"{scene}-transport-stream.log").open("w") as log:
        data = sp.check_output([lab.RUNNER, path, "--weather-stream"], input=commands, stderr=log)
    target = case["selection"].get("endpoint", {}).get("kind", "CPU")
    ambient = args.replace_gtao and scene == "garden"
    layers = 6 if ambient else 5
    tag = b"WTA3" if ambient else b"WTR2"
    if split:
        tag = b"WSA4" if ambient else b"WTS4"
    header = struct.pack("<4s4sII", f"{target}1".encode(), tag, case["weather_preset"], side)
    if not data.startswith(header):
        raise ValueError("invalid transport stream header")
    frames = np.frombuffer(
        data, dtype=[("ms", "<f8"), ("rgba", "u1", (layers, side, side, 4))], offset=16, count=7
    )
    if not np.isfinite(frames["ms"]).all() or np.any(frames["ms"] <= 0):
        raise ValueError("invalid transport timing")
    initial, shifted, empty, unlit, zenith, arid, restored = frames["rgba"]
    offset = 16 + frames.nbytes
    sparse = {}
    if split:
        errors = []
        for expected in (
            shifted[4],
            empty[4],
            initial[4],
            unlit[2:],
            zenith[2:],
            shifted[2:],
            initial[4],
            arid,
            arid[4],
        ):
            ms = struct.unpack_from("<d", data, offset)[0]
            if not np.isfinite(ms) or ms <= 0:
                raise ValueError("invalid cached transport timing")
            offset += 8
            actual = np.frombuffer(data, "u1", count=expected.size, offset=offset).reshape(expected.shape)
            errors.append(int(abs(actual.astype(np.int16) - expected).max()))
            offset += expected.nbytes
        if max(errors) > 1:
            raise ValueError(f"cached transport differs from full updates: {errors}")
        sparse["cached_max_error_8bit"] = max(errors)
    if offset != len(data):
        raise ValueError("unexpected transport payload length")
    # The direction atlas repeats the seam and both poles. Verify the
    # actual packed tile layout consumed by the shader, not only the graph.
    tiles = initial[4].reshape(8, side // 8, 2, side // 2, 4)
    fog = tiles.transpose(0, 2, 1, 3, 4).reshape(DEPTHS, side // 8, side // 2, 4).astype(np.int16)
    if abs(fog[:, :, 0] - fog[:, :, -1]).max() > 1 or np.ptp(fog[:, [0, -1]], axis=2).max() > 1:
        raise ValueError("discontinuous azimuth seam or pole in the fog atlas")
    if np.diff(fog[..., 3], axis=0).min() < -1:
        raise ValueError("fog opacity fell with increasing hit distance")
    if np.array_equal(arid[2:4], initial[2:4]) or np.array_equal(arid[4], initial[4]):
        raise ValueError("changing climate did not affect both lighting and fog")
    gain = zenith[2, ..., 3].astype(np.int16) - initial[2, ..., 3]
    if gain.min() < -1 or gain.mean() <= 1 or not np.array_equal(initial[4, ..., 3], zenith[4, ..., 3]):
        raise ValueError("sun elevation did not shorten the optical path to the ground")
    if not np.array_equal(initial, restored) or not np.array_equal(initial[:4], shifted[:4]):
        raise ValueError("camera movement changed the world-space lighting")
    if empty[4].any() or np.array_equal(initial[4], shifted[4]):
        raise ValueError("ray integral did not respond to eye position")
    if unlit[2:5, :, :, :3].any() or not np.array_equal(initial[..., 3], unlit[..., 3]):
        raise ValueError("extinction and illumination are not independent")
    if ambient:
        if not np.array_equal(initial[5], shifted[5]) or not np.array_equal(initial[5], unlit[5]):
            raise ValueError("ambient visibility must be independent of view and light intensity")
        if np.array_equal(initial[5, ..., :3], arid[5, ..., :3]) or not np.array_equal(
            initial[5, ..., 3], arid[5, ..., 3]
        ):
            raise ValueError("climate must affect visibility, not floor height")

    # Compare the packed image with the direct prediction on the Python gather.
    # A few samples can straddle texel boundaries due to FP32 rounding.
    raw = args.out / case["output"].replace(".raw", "-transport.raw")
    expected = np.fromfile(raw, dtype=np.float16).astype(np.float32).reshape(layers - 2, 4, side, side)
    tiles = expected[2].reshape(4, 8, 2, side // 8, side // 2)
    expected[2] = tiles.transpose(0, 1, 3, 2, 4).reshape(4, side, side)
    encoded = (np.clip(np.moveaxis(expected, 1, -1), 0, 1) * 255 + 0.5).astype(np.uint8)
    error = abs(initial[2:].astype(np.float32) - encoded)
    if error.mean() > 0.2 or np.mean(error > 2) > 0.001:
        raise ValueError(f"unexpected packed transport: {error.mean()} mean byte error")
    return {
        **sparse,
        "packed_mae_8bit": float(error.mean()),
        "sun_transmission_gain_at_noon": float(gain.mean() / 255),
        "moved_pixels": int(np.any(initial[4] != shifted[4], axis=2).sum()),
    }
