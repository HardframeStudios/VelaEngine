"""White-furnace / energy tests of the exact GLSL BRDF in common.glsl + forward_lit.glsl shade().
Run: python3 audit/shading/brdf_energy.py
Quadrature: midpoint grid over the hemisphere of l (theta 1024 x phi 512), f32-faithful formulas in f64."""
import numpy as np
PI = 3.14159265

def eval_pbr_split(albedo, f0, rough, nv_raw, l):  # n=(0,0,1), v in xz plane
    # mirrors common.glsl:119-147 exactly
    v = np.array([np.sqrt(1 - nv_raw**2), 0.0, nv_raw])
    nl = np.maximum(l[..., 2], 0.0)
    h = v + l
    h = h / np.linalg.norm(h, axis=-1, keepdims=True)
    nv = max(nv_raw, 0.001)
    nh = np.maximum(h[..., 2], 0.0)
    a2 = rough**4
    denom = nh * nh * (a2 - 1) + 1
    d = a2 / np.maximum(PI * denom * denom, 1e-7)
    smith = 0.5 / np.maximum(nl * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nl * nl * (1 - a2) + a2), 1e-5)
    vh = 1 - np.clip((v * h).sum(-1), 0, 1)
    f = f0 + (1 - f0) * vh**5
    diff = albedo * (1 - f) * (nl / PI)
    spec = f * (d * smith * nl)
    return diff, spec

NT, NP = 1024, 512
th = (np.arange(NT) + 0.5) / NT * (PI / 2)
ph = (np.arange(NP) + 0.5) / NP * 2 * PI
T, P = np.meshgrid(th, ph, indexing='ij')
L = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
dW = np.sin(T) * (PI / 2 / NT) * (2 * PI / NP)

def albedo_dir(albedo, f0, rough, nv):
    """Directional albedo for radiance L_in = 1 from all l: integral of f*cos dω (cos is inside eval_pbr_split)."""
    d, s = eval_pbr_split(albedo, f0, rough, nv, L)
    return (d * dW).sum(), (s * dW).sum()

def env_brdf_approx(nv, rough):  # common.glsl:97-103
    c0 = np.array([-1.0, -0.0275, -0.572, 0.022]); c1 = np.array([1.0, 0.0425, 1.04, -0.04])
    r = rough * c0 + c1
    a004 = min(r[0] * r[0], 2 ** (-9.28 * nv)) * r[0] + r[1]
    ab = np.array([-1.04, 1.04]) * a004 + r[2:]
    return np.clip(ab, 0, 1)

def ambient_shader(albedo, f0, rough, nv):
    """forward_lit.glsl:744-751 with sky = ground = 1 (uniform white environment), AO = 1."""
    ab = env_brdf_approx(nv, rough)
    diff = 1.0 * albedo * (1 - f0)
    spec = 1.0 * (f0 * ab[0] + ab[1]) * 1.0
    return diff, spec

print("== 1. Direct BRDF (sun / local lights), white dielectric albedo=1 f0=0.04: R = diffuse+specular albedo (must be <= 1)")
for rough in (0.08, 0.3, 0.5, 1.0):
    for nv in (1.0, 0.5, 0.2, 0.05):
        d, s = albedo_dir(1.0, 0.04, rough, nv)
        print(f"rough={rough:4.2f} nv={nv:4.2f}: diffuse {d:.4f} spec {s:.4f} total {d+s:.4f}")
print("== 2. Direct BRDF, white metal f0=1: single-scatter GGX energy (1 - E = energy lost, no multiscatter compensation)")
for rough in (0.3, 0.5, 0.75, 1.0):
    for nv in (1.0, 0.5, 0.2):
        d, s = albedo_dir(0.0, 1.0, rough, nv)
        print(f"rough={rough:4.2f} nv={nv:4.2f}: E_ss {s:.4f}  lost {1-s:.4f}  (Fdez-Aguera/Turquin factor 1+f0*(1/E-1) = {1/s:.3f})")
print("== 3. Ambient path in shade() under a uniform white environment (furnace); exact = quadrature of the same BRDF")
for f0, alb in ((0.04, 1.0), (0.04, 0.8)):
    for rough in (0.08, 0.3, 0.6, 1.0):
        for nv in (1.0, 0.5, 0.2, 0.05):
            dq, sq = albedo_dir(alb, f0, rough, nv)
            da, sa = ambient_shader(alb, f0, rough, nv)
            print(f"albedo={alb} f0={f0} rough={rough:4.2f} nv={nv:4.2f}: shader ambient {da+sa:.4f} (diff {da:.4f} spec {sa:.4f}) | exact {dq+sq:.4f} (diff {dq:.4f} spec {sq:.4f}) | ratio {(da+sa)/(dq+sq):.3f}")
