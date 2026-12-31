"""Fit precipitation, foliage transmission and a shallow volume in scene coordinates.

The teacher is an approximation, not path-traced ground truth. Train a joint
pointwise regressor on different wind, cloud and climate states than the one
used for validation. The first, spatial, layer uses fixed optical footprints.
No framework-specific training code or external weights in the demo.
"""

import numpy as np
from models import Workload
from scipy.ndimage import gaussian_filter, grey_closing

# Four of the six dynamic planes move in the worker; only two scalars and
# four offsets ever cross the pipe on the way to the accelerator.
RAIN, COLD = 0.86, 0.32
PROFILES = {"balanced": (256, 4, 48), "high": (512, 10, 96)}


def saturate(x):
    return np.clip(x, 0.0, 1.0)


def smooth(x):
    x = saturate(x)
    return x * x * (3 - 2 * x)


def field(rng, size, frequency):
    """Periodic, multiscale water vapour / soil breakup, independent of the eye."""
    image = np.zeros((size, size), np.float32)
    for i, weight in enumerate((0.62, 0.30, 0.17, 0.09, 0.05)):
        octave = gaussian_filter(
            rng.standard_normal(image.shape, dtype=np.float32), size / (frequency * 2**i), mode="wrap"
        )
        image += weight * (octave - octave.mean()) / max(octave.std(), 1e-5)
    return saturate(0.5 + image * 0.29)


def scene_inputs(scene, size, heights, crowns):
    mountain = scene == "terrain"
    scale = size / 256
    spacing = (1600 if mountain else 128) / size
    stride = len(heights) // size
    h = heights.reshape(size, stride, size, stride).mean(axis=(1, 3))
    dz, dx = np.gradient(h, spacing)
    slope = saturate(np.hypot(dx, dz) / (1.25 if mountain else 0.45))
    # A depression that closes at either of two scales can retain water. In
    # the grove even a shallow trough fills; in the mountains drainage wins.
    bowl = grey_closing(h, size=int(6 * scale) + 1) - h
    valley = (gaussian_filter(h, 4 * scale) - h) / (7 if mountain else 0.46)
    basin = saturate(bowl / (3 if mountain else 0.085) + 0.42 * valley + 0.22 * (1 - slope))
    rng = np.random.default_rng(1347)
    grain = field(rng, size, 78)
    if mountain:
        cover = saturate(0.30 + 0.55 * valley + 0.45 * dx - 0.30 * dz)
        near, far = saturate(0.5 + dx * 0.6), saturate(0.5 + dz * 0.6)
    else:
        density = crowns.reshape(size, 512 // size, size, 512 // size).mean(axis=(1, 3))
        cover = saturate(1.7 * gaussian_filter(density, 3 * scale))
        # Optical proxies, not a replacement for the dynamic shadow map.
        # Project two height bands towards Garden's initial low sun.
        aperture = saturate(density * 1.8 + (grain - 0.5) * density * 1.7)
        near = np.roll(aperture, (round(7 * scale), -round(0.43 * scale)), axis=(0, 1))
        far = np.roll(aperture, (round(19 * scale), -round(1.15 * scale)), axis=(0, 1))
    data = np.stack(
        [
            0.5 + h / (200 if mountain else 5.2),
            slope,
            saturate(0.5 + 0.6 * valley),
            basin,
            cover,
            grain,
            field(rng, size, 12),
            field(rng, size, 32),
            near,
            far,
            np.full_like(h, RAIN),
            np.full_like(h, COLD),
        ]
    )
    return data.astype(np.float32)


def footprints(data):
    """The same footprint filters in NumPy (teacher) and ONNX (inference)."""
    large = data.shape[-1] == 512
    radius = 4 if large else 2
    size = radius * 2 + 1
    filters = np.zeros((16, 12, size, size), np.float32)
    filters[:12, :, radius, radius] = np.eye(12)
    features = list(data)
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    for channel, sigma in [(8, 0.62), (9, 1.36), (4, 1.04), (7, 1.50)]:
        sigma *= radius / 2
        kernel = np.exp(-0.5 * (x**2 + y**2) / sigma**2)
        filters[len(features), channel] = kernel / kernel.sum()
        features.append(gaussian_filter(data[channel], sigma, radius=radius, mode="constant"))
    return np.stack(features), (filters, np.zeros(16, np.float32))


def simulate(x, mountain, slices):
    """Reference maps for a session, including height-dependent condensate."""
    h, slope, valley, basin, cover, grain, bank, mist, near, far, rain, cold, a, b, shelter, vapour = x
    h = 2 * h - 1
    cloud = np.exp(-2.3 * np.maximum(0, 0.79 * bank + 0.21 * mist - 0.34))
    if mountain:
        # Wind-scoured faces and deposition in protected gullies. The snow
        # line descends through the valley as the air cools.
        drift = 0.52 * valley + 0.24 * (1 - a) + 0.24 * b
        frost = h - 0.54 + 0.86 * cold + 0.28 * (drift - 0.5) - 0.43 * slope + 0.25 * (grain - 0.5)
        bounce = cloud * (1 - 0.60 * shelter)
        shadow = np.ones_like(h)
        above = h * 100
        floor, span, thickness = -80, 135, 30
    else:
        # Optical depth along the two projected crown lobes. Filtered and
        # local densities give a sharp inner core and a soft outer fringe.
        tau = 0.27 * near + 0.12 * far + 0.96 * a + 0.86 * b
        shadow = np.exp(-tau * 1.54)
        bounce = cloud * (0.22 + 0.78 * shadow) * (1 - 0.52 * shelter)
        frost = cold - 0.70 + 0.10 * h + 0.12 * grain - 0.36 * slope
        above = h * 2.6
        floor, span, thickness = -0.5, 5.4, 1.55
    snow = smooth(0.5 + frost * 5.0) * (0.66 + 0.34 * rain)
    wet = saturate(rain * (0.54 + 0.55 * basin + 0.36 * valley + 0.20 * grain - 0.34 * slope))
    wet *= (1 - 0.35 * bounce) * (1 - 0.86 * snow)
    puddle = smooth((basin + 0.20 * grain - 0.53) * 3.0) * smooth((0.74 - slope) * 2.0)
    puddle *= smooth((rain - 0.36) * 2.1) * (1 - snow)
    moss = smooth((valley * 0.37 + cover * 0.36 + grain * 0.47 - slope * 0.32 - 0.29) * 3.5)
    moss *= (0.55 + 0.45 * wet) * (1 - snow)
    result = [cloud, shadow, bounce, 1 - shelter, wet, puddle, snow, moss]
    humidity = (0.11 + 0.89 * rain) * (0.52 + valley * 0.48)
    haze = smooth((0.34 * mist + 0.46 * vapour + 0.20 * bank - 0.16) * 1.68)
    # Four voxels per RGBA texel. Adjacent slabs share a boundary sample so
    # one bilinear fetch plus a vertical mix is enough, even at the seams.
    volume = []
    for y in np.linspace(floor, floor + span, slices, dtype=np.float32):
        level = (y - above) / thickness
        ground = smooth((level + 1.05) * 1.5)
        decay = np.exp(-np.maximum(level, 0) * (1.50 - 0.94 * haze))
        volume.append(humidity * (0.26 + 0.74 * haze) * ground * decay)
    for start in range(0, slices - 1, 3):
        result.extend(volume[start : start + 4])
    return np.stack(result)


def train(features, mountain, slices, width):
    """Two ReLU layers, fitted with Adam on unseen translations and seasons."""
    rng = np.random.default_rng(507)
    flat = features.reshape(16, -1)
    count = 65536
    samples = flat[:, rng.integers(flat.shape[1], size=count)]
    for group in [(6,), (7, 15), (8, 12), (9, 13)]:
        indices = rng.integers(flat.shape[1], size=count)
        samples[list(group)] = flat[list(group)][:, indices]
    samples[10:12] = rng.random((2, count), dtype=np.float32)
    x = np.ascontiguousarray(samples.T)
    y = np.ascontiguousarray(simulate(samples, mountain, slices).T)
    weights = []
    for inputs, outputs in [(16, width), (width, width), (width, y.shape[1])]:
        w = rng.standard_normal((inputs, outputs), dtype=np.float32) * np.float32((1.4 / inputs) ** 0.5)
        weights.extend((w, np.zeros(outputs, np.float32)))
    w1, b1, w2, b2, w3, b3 = weights
    mean = [np.zeros_like(w) for w in weights]
    variance = [np.zeros_like(w) for w in weights]
    for step in range(2200):
        idx = rng.integers(len(x), size=512)
        batch = x[idx]
        first = np.maximum(batch @ w1 + b1, 0)
        second = np.maximum(first @ w2 + b2, 0)
        d3 = (second @ w3 + b3 - y[idx]) / len(batch)
        d2 = (d3 @ w3.T) * (second > 0)
        d1 = (d2 @ w2.T) * (first > 0)
        gradients = [batch.T @ d1, d1.sum(0), first.T @ d2, d2.sum(0), second.T @ d3, d3.sum(0)]
        lr = 0.003 if step < 1450 else 0.00075
        for w, m, v, g in zip(weights, mean, variance, gradients, strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            w -= lr * m / (np.sqrt(v) + 1e-7)
    return [(w.T[:, :, None, None], b) for w, b in [(w1, b1), (w2, b2), (w3, b3)]]


def weather(scene, quality, heights, crowns):
    size, slices, width = PROFILES[quality]
    data = scene_inputs(scene, size, heights, crowns)
    features, spatial = footprints(data)
    mountain = scene == "terrain"
    layers = [spatial, *train(features, mountain, slices, width)]
    return Workload(f"weather-{scene}-{quality}", data[None], layers, simulate(features, mountain, slices))
