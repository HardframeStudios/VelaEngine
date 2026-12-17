"""Importance-sampled Monte Carlo of the exact common.glsl eval_pbr_split directional albedo.
spec: GGX NDF sampling of h (pdf_l = D*nh/(4*vh)), diffuse: cosine sampling. N=4e6 per point, seed 1.
Run: python3 audit/shading/brdf_energy_mc.py"""
import numpy as np, sys
sys.path.insert(0, 'audit/shading')
from brdf_energy import eval_pbr_split, env_brdf_approx, PI
rng = np.random.default_rng(1)
N = 4_000_000

def spec_albedo(f0, rough, nv):
    a2 = rough ** 4
    u1, u2 = rng.random(N), rng.random(N)
    cos_t = np.sqrt((1 - u1) / (1 + (a2 - 1) * u1)); sin_t = np.sqrt(1 - cos_t ** 2)
    phi = 2 * PI * u2
    h = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], -1)
    v = np.array([np.sqrt(1 - nv ** 2), 0.0, nv])
    vh = (h * v).sum(-1)
    l = 2 * vh[:, None] * h - v
    ok = (l[:, 2] > 0) & (vh > 0)
    _, s = eval_pbr_split(0.0, f0, rough, nv, l)
    nh = h[:, 2]
    D = a2 / (PI * (nh * nh * (a2 - 1) + 1) ** 2)
    pdf = D * nh / (4 * np.maximum(vh, 1e-9))
    w = np.where(ok, s / np.maximum(pdf, 1e-30), 0.0)
    return w.mean(), w.std() / np.sqrt(N)

def diff_albedo(albedo, f0, rough, nv):
    u1, u2 = rng.random(N), rng.random(N)
    r = np.sqrt(u1); phi = 2 * PI * u2
    l = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u1)], -1)
    d, _ = eval_pbr_split(albedo, f0, rough, nv, l)
    w = d / (l[:, 2] / PI)
    return w.mean()

print("rough  nv   | diff(MC) spec(MC)±se  total | env_brdf_approx spec (f0=.04) | ambient total in shade() | metal f0=1 E_ss(MC)")
for rough in (0.08, 0.15, 0.3, 0.5, 0.75, 1.0):
    for nv in (1.0, 0.5, 0.2, 0.1, 0.05):
        s, se = spec_albedo(0.04, rough, nv)
        d = diff_albedo(1.0, 0.04, rough, nv)
        ab = env_brdf_approx(nv, rough)
        amb_s = 0.04 * ab[0] + ab[1]
        m, _ = spec_albedo(1.0, rough, nv)
        print(f"{rough:4.2f} {nv:4.2f} | {d:.4f} {s:.4f}±{se:.4f} {d+s:.4f} | {amb_s:.4f} ({amb_s/s:5.2f}x) | {0.96+amb_s:.4f} | {m:.4f}")
