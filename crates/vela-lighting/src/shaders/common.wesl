// Shared Vela lighting math helpers compiled into WESL shaders.

public fn tonemap(radiance: vec3f) -> vec3f {
    let c = max(radiance, vec3f(0.0));
    return (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
}

// Low-discrepancy spatial hash with temporal phase modulation.
public fn spatial_noise(pixel: vec2f, frame_phase: f32) -> f32 {
    let p = pixel + vec2f(5.588238 * frame_phase);
    return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}

// Low 26 bits address the retained instance, independent of the LOD draw.
public fn instance_row(draw: u32) -> u32 {
    return draw & 0x03ffffffu;
}

// Mesh split in bits 0..5, DAG exclusions in bits 8..23. Use the same
// stationary rank on every triangle of an instance, never the draw slot.
public fn lod_code(draw: u32, cluster_flags: u32) -> u32 {
    let mask = (draw >> 26u) | ((cluster_flags >> 16u) << 8u);
    return select(0u, mask | (draw << 24u), mask != 0u);
}

public fn lod_visible(pixel: vec2f, code: u32) -> bool {
    if code == 0u { return true; }
    let seed = f32(code >> 24u);
    let split = code & 31u;
    if split != 0u {
        let low = spatial_noise(pixel, seed) * 32.0 < f32(split);
        if low != ((code & 32u) != 0u) { return false; }
    }
    // A second rank lets an authored transition contain a virtual one.
    if (code & 0x00ffff00u) != 0u {
        let rank = u32(spatial_noise(pixel.yx, seed) * 255.0);
        return rank >= ((code >> 8u) & 255u) && rank < 255u - ((code >> 16u) & 255u);
    }
    return true;
}

// Fast polynomial arccos over [-1, 1] (~9.0e-3 rad peak error).
public fn acos_fast(in_x: f32) -> f32 {
    let x = clamp(in_x, -1.0, 1.0);
    let ax = abs(x);
    let r = (-0.156583 * ax + 1.5707963) * sqrt(max(0.0, 1.0 - ax));
    return select(r, 3.14159265 - r, x < 0.0);
}

// Convert Reverse-Z NDC depth (1 = near, 0 = far) to positive linear view depth.
public fn view_depth_from_ndc(z_ndc: f32, near: f32, far: f32, is_ortho: bool) -> f32 {
    let persp = (near * far) / max(z_ndc * (far - near) + near, 1e-7);
    let ortho = far - z_ndc * (far - near);
    return select(persp, ortho, is_ortho);
}

// Reconstruct Vela right-handed view position (+X right, +Y up, -Z forward).
public fn reconstruct_view_pos(uv: vec2f, view_depth: f32, inv_focal: vec2f, is_ortho: bool) -> vec3f {
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let scale = select(view_depth, 1.0, is_ortho);
    return vec3f(ndc.x * inv_focal.x * scale, ndc.y * inv_focal.y * scale, -view_depth);
}

// Build orthonormal rotation mapping unit vector `from_dir` to unit vector `to_dir`.
public fn rotation_between(from_dir: vec3f, to_dir: vec3f) -> mat3x3f {
    let e = dot(from_dir, to_dir);
    if abs(e) > 0.9997 {
        return mat3x3f(
            vec3f(1.0, 0.0, 0.0),
            vec3f(0.0, 1.0, 0.0),
            vec3f(0.0, 0.0, select(1.0, -1.0, e < 0.0)),
        );
    }
    let v = cross(from_dir, to_dir);
    let h = 1.0 / (1.0 + e);
    let vx = v.x;
    let vy = v.y;
    let vz = v.z;
    return mat3x3f(
        vec3f(e + h * vx * vx, h * vx * vy + vz, h * vx * vz - vy),
        vec3f(h * vx * vy - vz, e + h * vy * vy, h * vy * vz + vx),
        vec3f(h * vx * vz + vy, h * vy * vz - vx, e + h * vz * vz),
    );
}

// Roughness-dependent specular occlusion so glossy surfaces retain grazing reflections.
public fn specular_ao(nv: f32, ao: f32, rough: f32) -> f32 {
    return clamp(pow(max(nv + ao, 0.0), exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// Karis analytical GGX split-sum directional albedo fit (F0 * ab.x + ab.y).
public fn env_brdf_approx(nv: f32, rough: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return clamp(vec2f(-1.04, 1.04) * a004 + r.zw, vec2f(0.0), vec2f(1.0));
}

// Multi-bounce ambient occlusion approximation preserving colored inter-reflection.
public fn ao_multibounce(ao: f32, albedo: vec3f) -> vec3f {
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    return clamp(max(vec3f(ao), ao * ((ao * a + b) * ao + c)), vec3f(0.0), vec3f(1.0));
}

public struct BrdfSplit {
    diffuse: vec3f,
    specular: vec3f,
}

// Height-correlated Smith-GGX BRDF split into diffuse and specular components.
public fn eval_pbr_split(
    albedo: vec3f,
    f0: vec3f,
    rough: f32,
    n: vec3f,
    v: vec3f,
    l: vec3f,
) -> BrdfSplit {
    let nl = max(dot(n, l), 0.0);
    if nl <= 0.0 {
        return BrdfSplit(vec3f(0.0), vec3f(0.0));
    }
    let h = normalize(v + l);
    let nv = max(dot(n, v), 0.001);
    let nh = max(dot(n, h), 0.0);
    let a2 = rough * rough * rough * rough;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / max(3.14159265 * denom * denom, 1e-7);
    let smith = 0.5 / max(
        nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2),
        0.00001,
    );
    let vh = 1.0 - clamp(dot(v, h), 0.0, 1.0);
    let vh2 = vh * vh;
    let f = f0 + (vec3f(1.0) - f0) * (vh2 * vh2 * vh);
    let diff = albedo * (vec3f(1.0) - f) * (nl / 3.14159265);
    let spec = f * (d * smith * nl);
    return BrdfSplit(diff, spec);
}

// Branchless octahedral unit-normal encoding to snorm16x2 (Cigolle et al. 2014).
public fn pack_oct_normal(n: vec3f) -> u32 {
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-7);
    var oct = n.xy * inv_l1;
    if n.z < 0.0 {
        oct = (vec2f(1.0) - abs(oct.yx)) * vec2f(
            select(-1.0, 1.0, oct.x >= 0.0),
            select(-1.0, 1.0, oct.y >= 0.0),
        );
    }
    return pack2x16snorm(oct);
}

// Branchless octahedral unit-normal decoding from snorm16x2 (0 divisions, 1 inverseSqrt).
public fn unpack_oct_normal(packed: u32) -> vec3f {
    let oct = unpack2x16snorm(packed);
    let nz = 1.0 - abs(oct.x) - abs(oct.y);
    let t = max(-nz, 0.0);
    return normalize(vec3f(
        oct.x + select(t, -t, oct.x >= 0.0),
        oct.y + select(t, -t, oct.y >= 0.0),
        nz,
    ));
}

public struct Barycentrics1Rcp {
    lambda: vec3f,
    ddx: vec3f,
    ddy: vec3f,
}

// Projective cross-product perspective-correct barycentrics & analytic screen-space derivatives
// using ONE single reciprocal (`1 / sum(e)` vs 4 reciprocals in NDC/w division formulations),
// singularity-free across the w = 0 near-clip plane.
public fn eval_barycentrics_1rcp(
    c0: vec4f,
    c1: vec4f,
    c2: vec4f,
    ndc: vec2f,
    inv_viewport: vec2f,
) -> Barycentrics1Rcp {
    let xc = vec3f(c0.x, c1.x, c2.x);
    let yc = vec3f(c0.y, c1.y, c2.y);
    let wc = vec3f(c0.w, c1.w, c2.w);
    let u = fma(-wc, vec3f(ndc.x), xc);
    let v = fma(-wc, vec3f(ndc.y), yc);
    let e = cross(u, v);
    let s = e.x + e.y + e.z;
    let inv_s = select(0.0, 1.0 / s, abs(s) > 1e-20);
    let lambda = e * inv_s;
    let ex = -cross(wc, v);
    let ey = cross(wc, u);
    let sx = ex.x + ex.y + ex.z;
    let sy = ey.x + ey.y + ey.z;
    let ddx = (ex - lambda * sx) * (inv_s * 2.0 * inv_viewport.x);
    let ddy = (ey - lambda * sy) * (inv_s * -2.0 * inv_viewport.y);
    return Barycentrics1Rcp(lambda, ddx, ddy);
}
