// Shared QAVR v3 structures, transforms, quantization, PBR shading, and GTO orbitals.

import package::lighting::{env_brdf_approx, tonemap};

public struct CloudFrame {
    view: mat4x4f,
    inv_view: mat4x4f,
    proj_params: vec4f,   // fx, fy, proj_z, proj_w
    viewport: vec4f,      // width, height, near, far
    sun_view: vec4f,
    radiance: vec4f,
    sky: vec4f,
    ground: vec4f,
    config: vec4u,        // width_u, height_u, max_tiles, max_macro
    batch_u: vec4u,       // instance_offset, instance_count, template_count, pinned_prefix
    batch_bounds: vec4f,  // local bounds center xyz, bounding sphere radius
    tuning: vec4f,        // split_px, lod_density, time_seconds, ortho_flag
    extra_u: vec4u,       // max_orbital, 0, 0, 0
}

public struct Sphere {
    center_radius: vec4f,
    albedo_roughness: u32,
    emission_rg: u32,
    emission_b_metallic: u32,
    orbital: u32,
}

public struct CloudInstance {
    pos_scale: vec4f, // xyz translation, w signed uniform scale (< 0 mirrors local Z)
    rotation: vec4f,  // unit quaternion xyzw
}

public fn quat_rotate(q: vec4f, v: vec3f) -> vec3f {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Mirror-aware similarity transform matching `CloudInstance::transform_point`.
public fn transform_cloud_point(inst: CloudInstance, local_p: vec3f) -> vec3f {
    let s = inst.pos_scale.w;
    let abs_s = abs(s);
    let p = vec3f(local_p.x, local_p.y, select(local_p.z, -local_p.z, s < 0.0)) * abs_s;
    return quat_rotate(inst.rotation, p) + inst.pos_scale.xyz;
}

// Exact clipped 2D perspective projection bounds of a sphere on one view axis (Mara & McGuire 2013).
public fn axis_bounds(ca: f32, cz: f32, r: f32, near_z: f32) -> vec2f {
    let d2 = ca * ca + cz * cz;
    let r2 = r * r;
    if d2 <= r2 {
        return vec2f(-1e4, 1e4);
    }
    let t = sqrt(d2 - r2);
    let inv_d2 = 1.0 / d2;
    let near_dz = cz - near_z;
    let h = sqrt(max(0.0, r2 - near_dz * near_dz));

    let dx_l = (ca * t - cz * r) * inv_d2;
    let dz_l = (cz * t + ca * r) * inv_d2;
    let lo = select((ca - h) / near_z, dx_l / dz_l, t * dz_l > near_z);

    let dx_r = (ca * t + cz * r) * inv_d2;
    let dz_r = (cz * t - ca * r) * inv_d2;
    let hi = select((ca + h) / near_z, dx_r / dz_r, t * dz_r > near_z);
    return vec2f(lo, hi);
}

// Deterministic PCG32 per-particle hash in [0, 1) for stable sub-pixel stochastic coverage.
public fn subpixel_hash(inst_idx: u32, sphere_idx: u32) -> f32 {
    var state = inst_idx * 747796405u + sphere_idx * 2891336453u + 277803737u;
    state = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    state = (state >> 22u) ^ state;
    return f32(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// 15-bit gamma-encoded RGB555 color payload (non-zero sentinel so 0u marks empty pixels).
public fn pack_rgb555(linear_rgb: vec3f) -> u32 {
    let s = sqrt(clamp(linear_rgb, vec3f(0.0), vec3f(1.0)));
    let r = u32(round(s.r * 31.0));
    let g = u32(round(s.g * 31.0));
    let b = u32(round(s.b * 31.0));
    return max((r << 10u) | (g << 5u) | b, 1u);
}

public fn unpack_rgb555(p: u32) -> vec3f {
    let r = f32((p >> 10u) & 31u) * (1.0 / 31.0);
    let g = f32((p >> 5u) & 31u) * (1.0 / 31.0);
    let b = f32(p & 31u) * (1.0 / 31.0);
    let s = vec3f(r, g, b);
    return s * s;
}

// 17-bit half-ULP-rounded IEEE Reverse-Z depth key (exact binary16 precision, monotonic in u32).
public fn pack_depth_z17(rev_z: f32) -> u32 {
    let u = bitcast<u32>(clamp(rev_z, 1e-10, 1.0));
    return min((u + 0x1000u) >> 13u, 0x1FC00u);
}

public fn pack_micro_vis(rev_z: f32, linear_rgb: vec3f) -> u32 {
    return (pack_depth_z17(rev_z) << 15u) | pack_rgb555(linear_rgb);
}

public fn unpack_micro_depth(mv: u32) -> f32 {
    return clamp(bitcast<f32>((mv >> 15u) << 13u), 0.0, 1.0);
}

public fn shade_pbr(
    sun_view: vec3f,
    radiance: vec3f,
    sky: vec3f,
    ground: vec3f,
    inv_view: mat4x4f,
    base: vec3f,
    rough: f32,
    emission: vec3f,
    metal: f32,
    n_view: vec3f,
    v_view: vec3f,
) -> vec3f {
    let l = sun_view;
    let h = normalize(v_view + l);
    let nl = max(dot(n_view, l), 0.0);
    let nv = max(dot(n_view, v_view), 0.001);
    let nh = max(dot(n_view, h), 0.0);
    let a = rough * rough;
    let cr = cross(n_view, h);
    let nh_a = nh * a;
    let k = min(a / max(dot(cr, cr) + nh_a * nh_a, 1e-6), 453.5);
    let d_ggx = (k * k) / 3.14159265;
    let smith = 0.5 / max(mix(2.0 * nl * nv, nl + nv, a), 1e-5);
    let f0 = mix(vec3f(0.04), base, metal);
    let vh = 1.0 - clamp(dot(v_view, h), 0.0, 1.0);
    let vh2 = vh * vh;
    let f = f0 + (vec3f(1.0) - f0) * (vh2 * vh2 * vh);
    let albedo = base * (1.0 - metal);
    let direct = (albedo * (1.0 - f) / 3.14159265 + f * d_ggx * smith) * radiance * nl;

    let n_world_y = (inv_view * vec4f(n_view, 0.0)).y;
    let refl_view = reflect(-v_view, n_view);
    let refl_world_y = (inv_view * vec4f(refl_view, 0.0)).y;
    let hemi = mix(ground, sky, n_world_y * 0.5 + 0.5);
    let env_spec = mix(ground, sky, refl_world_y * 0.5 + 0.5);
    let env_brdf = env_brdf_approx(nv, rough);
    let rim = pow(1.0 - nv, 3.0);
    let ao = 0.55 + 0.45 * nv;
    let ambient = (hemi * albedo * (vec3f(1.0) - f0) + env_spec * (f0 * env_brdf.x + vec3f(env_brdf.y))) * ao;
    return tonemap(emission + ambient + direct + (base * 0.20 + emission * 0.45) * rim);
}

// Trig-free Cartesian real spherical harmonic matching `Orbital::harmonic`.
public fn orbital_harmonic(kind: u32, u: vec3f) -> f32 {
    switch kind {
        case 2u: { return 1.7320508 * u.x; }
        case 3u: { return 1.7320508 * u.y; }
        case 4u: { return 1.7320508 * u.z; }
        case 5u: { return 0.968 * (3.0 * u.z * u.z - 1.0); }
        case 6u: { return 2.236 * u.x * u.z; }
        case 7u: { return 2.236 * u.y * u.z; }
        case 8u: { return 1.118 * (u.x * u.x - u.y * u.y); }
        case 9u: { return 2.236 * u.x * u.y; }
        default: { return 1.0; }
    }
}

// Closed-form GTO / volumetric orbital emission along unit view ray `d`.
public fn eval_orbital_glow(
    orbital: u32,
    r_out: f32,
    c_view: vec3f,
    d: vec3f,
    inv_view: mat4x4f,
    time_seconds: f32,
) -> vec3f {
    let kind = (orbital >> 16u) & 0xFu;
    let opacity = f32((orbital >> 8u) & 0xFFu) * (1.0 / 255.0);
    if opacity <= 0.0 || kind == 0u || r_out <= 0.0 {
        return vec3f(0.0);
    }
    let b = dot(c_view, d);
    if b + r_out <= 0.0 {
        return vec3f(0.0);
    }
    let p_rel = b * d - c_view;
    let d2 = dot(p_rel, p_rel);
    if d2 >= r_out * r_out {
        return vec3f(0.0);
    }
    let u_view = p_rel / sqrt(max(d2, 1e-8));
    let u_world = (inv_view * vec4f(u_view, 0.0)).xyz;
    let phase = f32(orbital >> 20u) * (6.2831853 / 4096.0);
    let ang = time_seconds * 0.65 + phase;
    let sa = sin(ang);
    let ca = cos(ang);
    let u_rot = vec3f(u_world.x * ca - u_world.z * sa, u_world.y, u_world.x * sa + u_world.z * ca);
    let ylm = orbital_harmonic(kind, u_rot);
    let sigma = r_out * 0.42;
    let radial = exp(-0.5 * d2 / max(sigma * sigma, 1e-6));
    let alpha = min(radial * ylm * ylm * opacity, 0.55);
    if alpha < 0.004 {
        return vec3f(0.0);
    }
    let lobe_col = select(vec3f(0.55, 1.0, 0.28), vec3f(0.16, 0.72, 1.0), ylm >= 0.0);
    return lobe_col * (alpha * 1.45 * 0.45);
}
