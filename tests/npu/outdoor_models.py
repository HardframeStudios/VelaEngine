"""Spatial filters + fitted transfer curves for three world-space caches.

A ray is a fixed convolution, not a screen-space blur. The two 1x1 layers
fit transmittance / cosine-weighted visibility on synthetic optical depths,
not on the evaluation scenes. The independent CPU control evaluates the
analytic curves on the same rays without ONNX or the fitted weights.
"""

from time import perf_counter

import numpy as np
from models import Workload

SIDE = 512
TERRAIN = 1024
RADIUS = 4
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def canopy(path):
    """Optical thickness at 25 cm/texel, including the gaps on the trail."""
    depth = np.zeros((SIDE, SIDE), np.float32)
    for x, z, radius, root_x, root_z in np.loadtxt(path, ndmin=2):
        for px, pz, r, opacity in [(x, z, radius, 1.4), (root_x, root_z, 0.48, 2.0)]:
            x0, z0 = np.maximum(0, np.floor((np.array([px, pz]) - r + 64) * 4)).astype(int)
            x1, z1 = np.minimum(SIDE, np.ceil((np.array([px, pz]) + r + 64) * 4)).astype(int)
            if x0 >= x1 or z0 >= z1 or r <= 0:
                continue
            dz, dx = np.ogrid[z0:z1, x0:x1]
            d2 = ((dx + 0.5) / 4 - 64 - px) ** 2 + ((dz + 0.5) / 4 - 64 - pz) ** 2
            depth[z0:z1, x0:x1] += opacity * np.maximum(1 - d2 / r**2, 0) ** 2
    return -np.expm1(-depth)


def bank(x, z):
    """Same integer lattice and octave transform as sunset.glsl."""
    result = np.full_like(x, 0.5)
    amplitude = 0.49
    for _ in range(7):
        ix, iz = np.floor(x), np.floor(z)
        fx, fz = x - ix, z - iz
        # GLSL goes through signed ivec2 before interpreting its bits as
        # uvec2. Direct float -> unsigned is undefined for negative cells.
        ix = ix.astype(np.int32).view(np.uint32)
        iz = iz.astype(np.int32).view(np.uint32)
        fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
        for dx in (0, 1):
            for dz in (0, 1):
                h = (ix + dx) * 1597334677 + (iz + dz) * 3812015801
                h = (h ^ (h >> 16)) * 2246822519
                h = (h ^ (h >> 13)) * 3266489917
                f = (fx if dx else 1 - fx) * (fz if dz else 1 - fz)
                result += amplitude * f * ((h >> 8).astype(np.float32) / 16777216 - 0.5)
        x, z = 1.64 * x - 1.23 * z, 1.23 * x + 1.64 * z
        amplitude *= 0.57
    return result


def clouds():
    # Stitch in the last two deck units. The overhead bank keeps the original
    # shape; all filters see the opposite edge, never zero padding.
    axis = (np.arange(SIDE, dtype=np.float32) + 0.5) * (16 / SIDE)
    x, z = np.meshgrid(axis - 4, axis - 13)
    t = np.clip((axis - 14) * 0.5, 0, 1)
    t = t * t * (3 - 2 * t)
    top = (1 - t) * bank(x, z) + t * bank(x - 16, z)
    bottom = (1 - t) * bank(x, z - 16) + t * bank(x - 16, z - 16)
    return top * (1 - t[:, None]) + bottom * t[:, None]


def transfer(name, depth):
    if name == "alpine":
        # Integral of cos(theta) above a horizon with tangent `depth`.
        return 1 / (1 + depth**2)
    return np.exp(-depth * (8.0 if name == "clouds" else 2.6))


def fit(name):
    # ReLU splines with a shared set of knots for all azimuths. Fix the
    # intercept at one: open sky must not darken a horizontal plateau.
    limit = {"clouds": 0.7, "canopy": 1.0, "alpine": 3.5}[name]
    knots = limit * (np.arange(8) / 8) ** 1.35
    depth = np.linspace(0, limit, 4096)
    activation = np.maximum(depth[:, None] - knots, 0)
    weights, *_ = np.linalg.lstsq(activation, transfer(name, depth) - 1, rcond=None)
    return knots, weights


def rays(name):
    """Return (azimuth, dx, dz, weight) for the sparse 9x9 spatial layer."""
    for i, (x, z) in enumerate(DIRECTIONS):
        for step in range(1, RADIUS + 1):
            weight = 1 / RADIUS
            if name == "alpine":
                # Average uphill grade over the first four texels.
                weight /= step * np.hypot(x, z) * (1600 / TERRAIN)
            yield i, x * step, z * step, weight


def network(name, source):
    terrain = name == "alpine"
    k = RADIUS * 2 + 1
    spatial = np.zeros((10, 1, k, k))
    bias = np.zeros(10)
    for i, dx, dz, weight in rays(name):
        spatial[i, 0, RADIUS + dz, RADIUS + dx] += weight
        if terrain:
            spatial[i, 0, RADIUS, RADIUS] -= weight
    if name == "clouds":
        bias[:8] = -0.385
    # Preserve a signed Laplacian as a biased feature and the central
    # density/elevation. Heights are in metres, not normalized UV units.
    spatial[8] = spatial[:8].mean(axis=0) if terrain else 0
    bias[8] = 2
    spatial[9, 0, RADIUS, RADIUS] = 1
    bias[9] = 100 if terrain else 0
    knots, weights = fit(name)
    width = 8 * len(knots) + 2
    hidden = np.zeros((width, 10, 1, 1))
    thresholds = np.zeros(width)
    output = np.zeros((4, width, 1, 1))
    offset = np.array([1, 0, 0, 0] if terrain else [0, 1, 0.5, 0.5], dtype=float)
    for i, (x, z) in enumerate(DIRECTIONS):
        block = slice(i * len(knots), (i + 1) * len(knots))
        hidden[block, i, 0, 0] = 1
        thresholds[block] = -knots
        if terrain:
            output[0, block, 0, 0] = weights / 8
            output[1, block.start, 0, 0] = np.pi / (8 * 2.5)
        else:
            output[1, block, 0, 0] = weights / 8
            output[2:, block, 0, 0] = np.outer([x, z], weights) / (4 * np.hypot(x, z))
    hidden[-2, 8, 0, 0] = hidden[-1, 9, 0, 0] = 1
    if terrain:
        output[2, -2, 0, 0], offset[2] = 1.5, -2.5
        output[3, -1, 0, 0] = 1 / 200
    else:
        output[0, -1, 0, 0] = 1
    layers = [(spatial, bias), (hidden, thresholds), (output, offset)]
    padded = np.pad(source, RADIUS, mode="wrap" if name == "clouds" else "edge")
    return Workload(name, padded[None, None].astype(np.float32), layers)


def reference(name, data):
    """Independent non-neural bake. No hidden layers or device transfers."""
    start = perf_counter()
    r = RADIUS
    center = data[r:-r, r:-r]
    side = len(center)
    slopes = np.zeros((8, side, side), np.float32)
    for i, dx, dz, weight in rays(name):
        sample = data[r + dz : r + dz + side, r + dx : r + dx + side]
        slopes[i] += (sample - center if name == "alpine" else sample) * float(weight)
    if name == "clouds":
        slopes -= 0.385
    uphill = np.maximum(slopes, 0)
    access = transfer(name, uphill)
    if name == "alpine":
        result = [
            access.mean(0),
            uphill.mean(0) * np.pi / 2.5,
            slopes.mean(0) * 1.5 + 0.5,
            center / 200 + 0.5,
        ]
    else:
        directions = np.array(DIRECTIONS, dtype=np.float32)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        moments = np.einsum("ij,ihw->jhw", directions, access) / 4 + 0.5
        result = [center, access.mean(0), *moments]
    field = np.clip(np.stack(result), 0, 1)
    return field, (perf_counter() - start) * 1000
