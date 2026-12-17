"""X-1 regression check: normal orientation in the HDR visibility-buffer path.
prepass.glsl:125-130 orients the smooth normal by the geometric normal (correct),
forward_lit.glsl:899 then calls shade(Surface(..., n, n, ...)) i.e. ng = n, and shade():654-658 flips again when n.v < 0.
Scene: UV sphere r=1 (seg x seg/2, smooth normals = position), perspective camera at (0,0,4) looking -Z, 512x512, fov 40 deg,
sun = +X, so every visible point with x > 0 must have N.L > 0 when lit by its true shading normal.
Run: python3 audit/shading/vis_resolve_flip.py"""
import numpy as np

def sphere(seg):
    lat = seg // 2
    verts = []
    for i in range(lat + 1):
        th = np.pi * i / lat
        for j in range(seg + 1):
            ph = 2 * np.pi * j / seg
            verts.append([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
    V = np.array(verts)
    tris = []
    for i in range(lat):
        for j in range(seg):
            a = i * (seg + 1) + j; b = a + 1; c = a + seg + 1; d = c + 1
            if i != 0: tris.append([a, c, b])
            if i != lat - 1: tris.append([b, c, d])
    return V, np.array(tris)

def render(seg, res=512, fov=40.0):
    V, T = sphere(seg)
    eye = np.array([0.0, 0.0, 4.0])
    t = np.tan(np.radians(fov) / 2)
    xs = (np.arange(res) + 0.5) / res * 2 - 1
    X, Y = np.meshgrid(xs * t, -xs * t)
    D = np.stack([X, Y, -np.ones_like(X)], -1); D /= np.linalg.norm(D, axis=-1, keepdims=True)
    D = D.reshape(-1, 3)
    best = np.full(len(D), np.inf); bn = np.zeros_like(D); bng = np.zeros_like(D)
    for tri in T:
        p0, p1, p2 = V[tri]
        e1, e2 = p1 - p0, p2 - p0
        pv = np.cross(D, e2); det = pv @ e1
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = eye - p0
        u = (pv @ tv) * inv
        q = np.cross(tv, e1)
        v = (D * q).sum(-1) * inv
        tt = (q @ e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 0) & (tt < best)
        n = (1 - u - v)[:, None] * p0 + u[:, None] * p1 + v[:, None] * p2  # smooth normal = interpolated position
        best = np.where(hit, tt, best)
        bn[hit] = n[hit]
        bng[hit] = np.cross(e1, e2)
    m = np.isfinite(best)
    P = eye + D * best[:, None]
    vdir = eye - P; vdir /= np.linalg.norm(vdir, axis=-1, keepdims=True)
    front = bn / np.maximum(np.linalg.norm(bn, axis=-1, keepdims=True), 1e-12)
    # prepass.glsl:125-130
    ng = np.where(((bng * vdir).sum(-1) < 0)[:, None], -bng, bng)
    flip = (front * ng).sum(-1) < 0
    n_pre = np.where(flip[:, None], -front, front)
    # shade() with ng = n (forward_lit.glsl:654-658, 899)
    ng2 = np.where(((n_pre * vdir).sum(-1) < 0)[:, None], -n_pre, n_pre)
    flip2 = (n_pre * ng2).sum(-1) < 0
    n_res = np.where(flip2[:, None], -n_pre, n_pre)
    sun = np.array([1.0, 0, 0])
    nl_ok = np.maximum(n_pre @ sun, 0); nl_res = np.maximum(n_res @ sun, 0)
    sunside = m & (P[:, 0] > 0)
    changed = m & flip2
    black = sunside & (nl_ok > 0) & (nl_res == 0)
    lit_wrong = m & (nl_ok == 0) & (nl_res > 0)
    err = np.abs(nl_ok - nl_res)[m]
    print(f"seg {seg:3d}: covered {m.sum():6d} px | re-flipped by resolve {changed.sum():5d} ({100*changed.sum()/m.sum():.2f}%) | "
          f"sun-side rendered black {black.sum():5d} | dark side rendered lit {lit_wrong.sum():5d} | mean |dNL| over flipped "
          f"{err[flip2[m]].mean() if changed.sum() else 0:.3f}, max {err.max():.3f}")

for s in (6, 8, 12, 24, 64):
    render(s)
