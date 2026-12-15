#pragma once
// Shared GLSL #version 450 volumetric & fog math library for Vela:
// - Removable-singularity entire function phi1(-u) = (1 - exp(-u)) / u
// - Abramowitz & Stegun 7.1.26 erf(x)
// - Normalized phase suite including Jendersie & d'Eon (SIGGRAPH 2023) HG + Draine Mie
// - Dual-layer analytic height fog + ExcludeDistance froxel handoff + iX-Ray sky dissolve
// - Closed-form analytical Local Fog Volumes (Quilez quadratic sphere, Gaussian erf, OBB height)
// - Scale-invariant 2x2 Joint Bilateral Upsampling (JBU) & 3D froxel sampling

const uint STAGE_HEIGHT_FOG = 128u;
const uint STAGE_LOCAL_FOG = 256u;
const uint STAGE_GOD_RAYS = 512u;
const uint STAGE_FROXEL_FOG = 1024u;
const uint STAGE_VOLUMETRICS = 1920u;

const uint DEBUG_FOG_TRANSMITTANCE = 10u;
const uint DEBUG_VOLUMETRIC_INSCATTER = 11u;
const uint DEBUG_LOCAL_FOG_TILES = 12u;

const float INV_FOUR_PI = 0.0795774715;
const float THREE_OVER_SIXTEEN_PI = 0.0596831037;
const float SQRT_PI_OVER_2 = 0.8862269255;

struct GpuFogVolume {
    vec4 inv_row_x;
    vec4 inv_row_y;
    vec4 inv_row_z;
    vec4 density_params;
    vec4 albedo_phase;
    vec4 emissive_scale;
    uvec4 meta;
};

float phi1_neg(float u) {
    if (abs(u) < 1e-2) {
        return 1.0 + u * (-0.5 + u * (0.16666667 - u * 0.041666668));
    }
    return (1.0 - exp(clamp(-u, -85.0, 40.0))) / u;
}

float erf_approx(float x) {
    float ax = min(abs(x), 4.0);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float p = t * (0.2548296 + t * (-0.28449672 + t * (1.4214137 + t * (-1.453152 + t * 1.0614054))));
    float y = 1.0 - p * exp(-ax * ax);
    return (x < 0.0) ? -y : y;
}

float hg_phase(float mu, float g) {
    float d = max(1.0 + g * g - 2.0 * g * mu, 1e-4);
    float r = inversesqrt(d);
    return INV_FOUR_PI * (1.0 - g * g) * (r * r * r);
}

// Precomputed phase parameters: phase_a = (intensity, g1, g2, alpha), phase_b = (weight, norm_draine, ...)
float eval_phase_fn(uint mode, vec4 phase_a, vec4 phase_b, float cos_theta) {
    float mu = clamp(cos_theta, -1.0, 1.0);
    if (mode == 0u) {
        return INV_FOUR_PI;
    }
    if (mode == 1u) {
        return THREE_OVER_SIXTEEN_PI * (1.0 + mu * mu);
    }
    if (mode == 2u) {
        float k = phase_a.y;
        float d = max(1.0 - k * mu, 1e-4);
        return INV_FOUR_PI * (1.0 - k * k) / (d * d);
    }
    if (mode == 3u) {
        return hg_phase(mu, phase_a.y);
    }
    if (mode == 4u) {
        float g = phase_a.y;
        float d = max(1.0 + g * g - 2.0 * g * mu, 1e-4);
        float r = inversesqrt(d);
        return phase_b.y * (1.0 + mu * mu) * (r * r * r);
    }
    if (mode == 5u) {
        float pf = hg_phase(mu, phase_a.y);
        float pb = hg_phase(mu, phase_a.z);
        return mix(pf, pb, phase_b.x);
    }
    // Mode 6: Jendersie & d'Eon (SIGGRAPH 2023) HG + Draine Mie approximation.
    float p_hg = hg_phase(mu, phase_a.y);
    float p_d = hg_phase(mu, phase_a.z) * (1.0 + phase_a.w * mu * mu) * phase_b.y;
    return mix(p_hg, p_d, phase_b.x);
}

// Closed-form analytical optical depth for one Local Fog Volume along unit ray (origin, dir) in [0, max_t].
float eval_lfv_optical_depth(GpuFogVolume vol, vec3 ray_origin, vec3 ray_dir, float max_t) {
    float start_d = uintBitsToFloat(vol.meta.z);
    if (max_t <= start_d) {
        return 0.0;
    }
    vec4 o4 = vec4(ray_origin, 1.0);
    vec3 o_u = vec3(dot(vol.inv_row_x, o4), dot(vol.inv_row_y, o4), dot(vol.inv_row_z, o4));
    vec3 d_raw = vec3(
        dot(vol.inv_row_x.xyz, ray_dir),
        dot(vol.inv_row_y.xyz, ray_dir),
        dot(vol.inv_row_z.xyz, ray_dir)
    );
    float d_len2 = dot(d_raw, d_raw);
    if (d_len2 <= 1e-14) {
        return 0.0;
    }
    float d_len = sqrt(d_len2);
    vec3 d_u = d_raw / d_len;
    float t_start_u = start_d * d_len;
    float t_end_u = max_t * d_len;
    float unit_scale = max(vol.emissive_scale.w, 1e-4);
    uint shape = vol.meta.x;

    if (shape == 0u) {
        float b = dot(d_u, o_u);
        float c = dot(o_u, o_u) - 1.0;
        float h = b * b - c;
        if (h <= 0.0) {
            return 0.0;
        }
        float sh = sqrt(h);
        float t0 = clamp(-b - sh, t_start_u, t_end_u);
        float t1 = clamp(-b + sh, t_start_u, t_end_u);
        if (t1 <= t0) {
            return 0.0;
        }
        float i0 = -(c * t0 + b * t0 * t0 + (t0 * t0 * t0) * 0.33333334);
        float i1 = -(c * t1 + b * t1 * t1 + (t1 * t1 * t1) * 0.33333334);
        float tau_r = max(0.75 * vol.density_params.x * (i1 - i0), 0.0);
        float tau_h = 0.0;
        if (vol.density_params.y > 0.0) {
            float dt = t1 - t0;
            float y0 = o_u.y + t0 * d_u.y;
            float falloff = vol.density_params.z;
            float sigma_a = vol.density_params.y * exp(clamp(-falloff * (y0 - vol.density_params.w), -80.0, 35.0));
            tau_h = max(sigma_a * dt * phi1_neg(falloff * d_u.y * dt), 0.0);
        }
        float tau_unit = tau_r + tau_h;
        if (tau_r > 0.0 && tau_h > 0.0) {
            float tr = exp(-tau_r);
            float th = exp(-tau_h);
            tau_unit = -log(max(1.0 - (1.0 - tr) * (1.0 - th), 1e-7));
        }
        return tau_unit * unit_scale;
    }

    if (shape == 1u) {
        float b = dot(d_u, o_u);
        float o2 = dot(o_u, o_u);
        float h = b * b - (o2 - 1.0);
        if (h <= 0.0) {
            return 0.0;
        }
        float sh = sqrt(h);
        float t0 = clamp(-b - sh, t_start_u, t_end_u);
        float t1 = clamp(-b + sh, t_start_u, t_end_u);
        if (t1 <= t0) {
            return 0.0;
        }
        float tc = -b;
        float d_perp2 = max(o2 - tc * tc, 0.0);
        float inv_sigma = 3.0;
        float sigma_g = 0.33333334;
        float pref = vol.density_params.x * SQRT_PI_OVER_2 * sigma_g * exp(-d_perp2 * 9.0);
        float erf_diff = max(erf_approx((t1 - tc) * inv_sigma) - erf_approx((t0 - tc) * inv_sigma), 0.0);
        return pref * erf_diff * unit_scale;
    }

    // Shape 2: Oriented Box [-1, 1]^3 with exact slab clipping + phi1(-u) exponential height.
    float t0 = t_start_u;
    float t1 = t_end_u;
    if (abs(d_u.x) < 1e-7) {
        if (abs(o_u.x) > 1.0) { return 0.0; }
    } else {
        float inv_d = 1.0 / d_u.x;
        float a = (-1.0 - o_u.x) * inv_d;
        float b = (1.0 - o_u.x) * inv_d;
        t0 = max(t0, min(a, b));
        t1 = min(t1, max(a, b));
    }
    if (abs(d_u.y) < 1e-7) {
        if (abs(o_u.y) > 1.0) { return 0.0; }
    } else {
        float inv_d = 1.0 / d_u.y;
        float a = (-1.0 - o_u.y) * inv_d;
        float b = (1.0 - o_u.y) * inv_d;
        t0 = max(t0, min(a, b));
        t1 = min(t1, max(a, b));
    }
    if (abs(d_u.z) < 1e-7) {
        if (abs(o_u.z) > 1.0) { return 0.0; }
    } else {
        float inv_d = 1.0 / d_u.z;
        float a = (-1.0 - o_u.z) * inv_d;
        float b = (1.0 - o_u.z) * inv_d;
        t0 = max(t0, min(a, b));
        t1 = min(t1, max(a, b));
    }
    if (t1 <= t0) {
        return 0.0;
    }
    float dt = t1 - t0;
    float base_d = (vol.density_params.y > 0.0) ? vol.density_params.y : vol.density_params.x;
    float y0 = o_u.y + t0 * d_u.y;
    float falloff = vol.density_params.z;
    float sigma_a = base_d * exp(clamp(-falloff * (y0 - vol.density_params.w), -80.0, 35.0));
    return max(sigma_a * dt * phi1_neg(falloff * d_u.y * dt), 0.0) * unit_scale;
}

// Point density of a Local Fog Volume at world position `p` for froxel voxelization.
float eval_lfv_point_density(GpuFogVolume vol, vec3 p) {
    vec4 p4 = vec4(p, 1.0);
    vec3 u = vec3(dot(vol.inv_row_x, p4), dot(vol.inv_row_y, p4), dot(vol.inv_row_z, p4));
    uint shape = vol.meta.x;
    if (shape == 0u) {
        float r2 = dot(u, u);
        if (r2 >= 1.0) { return 0.0; }
        float dr = 0.75 * vol.density_params.x * (1.0 - r2);
        float dh = vol.density_params.y * exp(clamp(-vol.density_params.z * (u.y - vol.density_params.w), -80.0, 35.0));
        return max(dr + dh, 0.0);
    }
    if (shape == 1u) {
        float r2 = dot(u, u);
        if (r2 >= 1.0) { return 0.0; }
        return max(vol.density_params.x * exp(-r2 * 9.0), 0.0);
    }
    if (abs(u.x) > 1.0 || abs(u.y) > 1.0 || abs(u.z) > 1.0) {
        return 0.0;
    }
    float base_d = (vol.density_params.y > 0.0) ? vol.density_params.y : vol.density_params.x;
    return max(base_d * exp(clamp(-vol.density_params.z * (u.y - vol.density_params.w), -80.0, 35.0)), 0.0);
}

// Sanitize FP16-bound volumetric values against negative, NaN, and +Inf via IEEE-754 exponent mask.
float sanitize_finite_pos(float x) {
    uint bits = floatBitsToUint(x);
    bool bad = ((bits & 0x7F800000u) == 0x7F800000u) || !(x >= 0.0);
    return bad ? 0.0 : min(x, 65000.0);
}

vec4 sanitize_positive_finite(vec4 v) {
    return vec4(
        sanitize_finite_pos(v.x),
        sanitize_finite_pos(v.y),
        sanitize_finite_pos(v.z),
        sanitize_finite_pos(v.w)
    );
}
