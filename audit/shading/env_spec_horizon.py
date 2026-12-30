"""Ambient specular sky/ground split (forward_lit.glsl:745-746): env_spec = mix(ground, sky, R.y*0.5+0.5).
Exact for a two-radiance environment (sky above the horizon, ground below): the BRDF-weighted fraction of
reflected directions with l.y > 0, from importance-sampled GGX (same D/G/F as common.glsl, f0 = 0.04).
Run: python3 audit/shading/env_spec_horizon.py"""
import numpy as np
rng = np.random.default_rng(7)
N = 400_000
def frac_sky(n, v, rough):
    a2 = rough ** 4
    # tangent frame around n
    t = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    t /= np.linalg.norm(t); b = np.cross(n, t)
    u1, u2 = rng.random(N), rng.random(N)
    ct = np.sqrt((1 - u1) / (1 + (a2 - 1) * u1)); st = np.sqrt(1 - ct * ct); ph = 2 * np.pi * u2
    h = (st * np.cos(ph))[:, None] * t + (st * np.sin(ph))[:, None] * b + ct[:, None] * n
    vh = h @ v
    l = 2 * vh[:, None] * h - v
    nl = l @ n; nv = max(float(v @ n), 1e-3); nh = h @ n
    ok = (nl > 0) & (vh > 0)
    G = 0.5 / (nl * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nl * nl * (1 - a2) + a2))
    F = 0.04 + 0.96 * (1 - np.clip(vh, 0, 1)) ** 5
    w = np.where(ok, F * G * nl * 4 * vh / nh, 0)   # f*cos/pdf
    return (w * (l[:, 1] > 0)).sum() / w.sum()

print("floor n=+Y: R.y = n.v; code fraction = 0.5+0.5*R.y")
n = np.array([0.0, 1.0, 0.0])
for nv in (0.9, 0.5, 0.2, 0.1):
    v = np.array([np.sqrt(1 - nv * nv), nv, 0.0])
    r = 2 * nv * n - v
    row = " ".join(f"r{rough}:{frac_sky(n, v, rough):.3f}" for rough in (0.08, 0.3, 0.6, 1.0))
    print(f"  nv={nv:3.1f} code {0.5+0.5*r[1]:.3f} | exact {row}")
print("wall n=+X, view chosen so R has elevation e; code fraction = 0.5+0.5*sin(e)")
n = np.array([1.0, 0.0, 0.0])
for e_deg in (30, 10, 0, -10):
    e = np.radians(e_deg)
    r = np.array([np.cos(e) * 0.8, np.sin(e), np.cos(e) * 0.6]); r /= np.linalg.norm(r)
    v = 2 * (r @ n) * n - r
    row = " ".join(f"r{rough}:{frac_sky(n, v, rough):.3f}" for rough in (0.08, 0.3, 0.6, 1.0))
    print(f"  e={e_deg:4d} R.y={r[1]:+.3f} code {0.5+0.5*r[1]:.3f} | exact {row}")
