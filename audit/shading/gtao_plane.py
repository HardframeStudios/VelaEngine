"""GTAO self-occlusion on an unoccluded plane (expected visibility = 1 everywhere).
Mirrors gtao.glsl:57-175 (slices=3, steps=4, max_screen_frac=0.085, thickness 0.25, pow 2, downsample 2, acos_fast)
on a 1280x720 reverse-Z depth buffer (f32) of the garden ground plane y = -1.7 m, camera fov 61 deg, near 0.055,
far 2000, pitch -12 deg. Variant 'snap' rounds each sample offset to whole texels before reconstruction (XeGTAO).
Run: python3 audit/shading/gtao_plane.py"""
import numpy as np
W, H, FOV, NEAR, FAR = 1280, 720, 61.0, 0.055, 2000.0
fy = 1 / np.tan(np.radians(FOV) / 2); fx = fy * H / W
inv_f = np.array([1 / fx, 1 / fy])
pitch = np.radians(-12.0)
cp, sp = np.cos(pitch), np.sin(pitch)
EYE_H = 1.7

def acos_fast(x):
    x = np.clip(x, -1, 1); ax = np.abs(x)
    r = (-0.156583 * ax + 1.5707963) * np.sqrt(np.maximum(0, 1 - ax))
    return np.where(x < 0, np.pi - r, r)

# depth buffer: view space (+x right, +y up, -z forward); world = R_pitch * view
px = (np.arange(W) + 0.5) / W; py = (np.arange(H) + 0.5) / H
U, V = np.meshgrid(px, py)
ndc_x, ndc_y = U * 2 - 1, 1 - V * 2
dirv = np.stack([ndc_x * inv_f[0], ndc_y * inv_f[1], -np.ones_like(U)], -1)  # view ray at depth 1
world_y = dirv[..., 1] * cp + (-dirv[..., 2]) * sp   # y component in world for unit depth (pitch about x)
with np.errstate(divide='ignore', invalid='ignore'):
    d = np.where(world_y < -1e-6, EYE_H / -world_y, np.inf)
d = np.minimum(d, FAR)
z_ndc = np.where(np.isfinite(d) & (d < FAR), (NEAR * FAR / d - NEAR) / (FAR - NEAR), 0.0).astype(np.float32)
n_world = np.array([0.0, 1.0, 0.0])
# world->view rotation (inverse pitch): view = R^T world
n_view = np.array([0.0, n_world[1] * cp, n_world[1] * sp * -1.0])  # rotate normal into Vela view space
n_view = np.array([0.0, cp, -sp]) if False else n_view

def view_depth(z):
    return (NEAR * FAR) / np.maximum(z * (FAR - NEAR) + NEAR, 1e-7)

def posz(uv, z):
    dd = view_depth(z)
    nd = np.stack([uv[..., 0] * 2 - 1, 1 - uv[..., 1] * 2], -1)
    return np.stack([nd[..., 0] * inv_f[0] * dd, nd[..., 1] * inv_f[1] * dd, dd], -1)

def load(uv):
    p = np.clip((uv * [W, H]).astype(np.int64), [0, 0], [W - 1, H - 1])
    return z_ndc[p[..., 1], p[..., 0]]

def gtao(snap, rng):
    gx, gy = np.meshgrid(np.arange(W // 2), np.arange(H // 2))
    src = np.stack([gx * 2 + 1, gy * 2 + 1], -1)
    z0 = z_ndc[src[..., 1], src[..., 0]]
    m = (z0 > 0)          # every ground pixel
    src = src[m]; z0 = z0[m]
    uv = (src + 0.5) / [W, H]
    pos = posz(uv, z0)
    vv = -pos / np.linalg.norm(pos, axis=-1, keepdims=True)
    # Vela view normal (x, y, z) with z toward camera; posz flips z
    nv_vela = np.array([0.0, cp, -sp])   # world up in Vela view space (rows of R^T)
    vn = np.array([nv_vela[0], nv_vela[1], -nv_vela[2]]); vn = vn / np.linalg.norm(vn)
    inv_th = 1 / np.maximum(pos[:, 2] * 0.25, 0.05)
    r0 = rng.random(len(z0)); r1 = rng.random(len(z0))
    max_rad = np.array([0.085, 0.085 * W / H]); texel = 1 / np.array([W, H])
    vis = np.zeros(len(z0)); norm = np.zeros(len(z0))
    for s in range(3):
        phi = (s + r0) / 3 * np.pi
        cphi, sphi = np.cos(phi), np.sin(phi)
        sdir = np.stack([cphi, sphi, np.zeros_like(cphi)], -1)
        uvdir = np.stack([cphi, -sphi], -1)
        ortho = sdir - (sdir * vv).sum(-1, keepdims=True) * vv
        axis = np.cross(sdir, vv); axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        pn = vn - axis * (axis @ vn)[:, None]
        pl = np.maximum(np.linalg.norm(pn, axis=-1), 1e-4)
        cos_n = np.clip((pn * vv).sum(-1) / pl, 0, 1)
        sgn = np.where((ortho * pn).sum(-1) >= 0, 1.0, -1.0)
        n_ang = sgn * acos_fast(cos_n); sin_n = sgn * np.sqrt(np.maximum(0, 1 - cos_n ** 2))
        norm += pl * (n_ang * sin_n + cos_n)
        lo0, lo1 = -sin_n, sin_n; c0, c1 = lo0.copy(), lo1.copy()
        for k in range(4):
            frac = (k + r1) / 4
            rad = (frac * frac)[:, None] * max_rad + texel * 1.5
            duv = rad * uvdir
            if snap:
                duv = np.round(duv * [W, H]) / [W, H]
            for sign, idx in ((1, 0), (-1, 1)):
                u2 = uv + sign * duv
                inb = np.all((u2 > 0) & (u2 < 1), -1)
                dz = load(np.clip(u2, 0, 0.999999))
                ok = inb & (dz > 0)
                delta = posz(u2, np.where(ok, dz, 1e-3)) - pos
                d2 = (delta * delta).sum(-1)
                ok &= d2 > 1e-8
                rc = (delta * vv).sum(-1) / np.sqrt(np.maximum(d2, 1e-30))
                t = np.abs(delta[:, 2]) * inv_th
                at = np.clip(t * t, 0, 1)
                if idx == 0:
                    c0 = np.where(ok, np.maximum(c0, rc + (lo0 - rc) * at), c0)
                else:
                    c1 = np.where(ok, np.maximum(c1, rc + (lo1 - rc) * at), c1)
        h0 = -acos_fast(c1); h1 = acos_fast(c0)
        a0 = (cos_n + 2 * h0 * sin_n - np.cos(2 * h0 - n_ang)) * 0.25
        a1 = (cos_n + 2 * h1 * sin_n - np.cos(2 * h1 - n_ang)) * 0.25
        vis += pl * (a0 + a1)
    v = np.clip(vis / np.maximum(norm, 1e-4), 0.04, 1)
    return v, pos[:, 2]

rng = np.random.default_rng(3)
for snap in (False, True):
    v, dep = gtao(snap, rng)
    bands = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 200)]
    txt = " ".join(f"[{a}-{b} m] {v[(dep>=a)&(dep<b)].mean():.3f}" for a, b in bands if ((dep>=a)&(dep<b)).any())
    print(f"{'snap   ' if snap else 'shader '}: mean vis {v.mean():.4f}, p10 {np.percentile(v,10):.3f}, min {v.min():.3f}, px<0.9: {100*(v<0.9).mean():.1f}% | by depth {txt}")
