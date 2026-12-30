#pragma once

// Shared QAVR v3 structures, transforms, quantization, PBR shading, and GTO orbitals.

#include "lighting.glsl"
#ifdef CLOUD_FOG
#include "fog.glsl"
#endif

layout(std140, set = 0, binding = 0) uniform CloudFrame {
    mat4 view;
    mat4 inv_view;
    vec4 proj_params;   // fx, fy, proj_z, proj_w
    vec4 viewport;      // width, height, near, far
    vec4 sun_view;      // direction to the sun, instance of a micro pixel: 0 unknown, 1 the only one, 2 in MicroVisBuf
    vec4 radiance;      // rgb = sun radiance, w = world sun direction y
    vec4 sky;
    vec4 ground;
    uvec4 config;       // width_u, height_u, max_tiles, max_macro
    uvec4 batch_u;      // instance_offset, instance_count, template_count, pinned_prefix
    vec4 batch_bounds;  // local bounds center xyz, bounding sphere radius
    vec4 tuning;        // split_px, lod_density, time_seconds, ortho_flag
    uvec4 extra_u;      // max_orbital, linear_output, ndc_shift.x bits, ndc_shift.y bits
    uvec4 tile_u;       // tile_start, tile_end, packed owner planes (0, 1 or 2), 0
    vec4 fog_layer0;    // density, height, falloff, curve_mode_f
    vec4 fog_layer1;    // density, height, falloff, sky_dissolve
    vec4 fog_inscatter; // inscatter_rgb, min_transmittance
    vec4 fog_distance;  // start_distance, cutoff_distance, max_observer_height, gaussian_density
    uvec4 fog_flags;    // active vol_flags, 0, 0, 0
} frame;

struct Sphere {
    vec4 center_radius;
    uint albedo_roughness;
    uint emission_rg;
    uint emission_b_metallic;
    uint orbital;
};

struct CloudInstance {
    vec4 pos_scale; // xyz translation, w signed uniform scale (< 0 mirrors local Z)
    vec4 rotation;  // unit quaternion xyzw
};

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

bool cloud_linear_output() {
    return (frame.extra_u.y & 1u) != 0u;
}

// Camera NDC offset from subpixel projection offsets (perspective: -z_axis.xy, ortho: w_axis.xy).
vec2 cloud_ndc_shift() {
    return vec2(uintBitsToFloat(frame.extra_u.z), uintBitsToFloat(frame.extra_u.w));
}

vec3 cloud_output(vec3 radiance) {
    return cloud_linear_output() ? clamp(radiance, vec3(0.0), vec3(65504.0)) : tonemap(radiance);
}

#ifdef CLOUD_FOG
float cloud_sun_transmission(float world_y) {
    return fog_sun_transmission_layers(
        frame.fog_flags.x,
        world_y,
        frame.radiance.w,
        frame.fog_layer0.xyz,
        frame.fog_layer1.xyz
    );
}

vec4 cloud_eval_fog_ray(float eye_y, float ray_dir_y, float cam_dist) {
    return eval_surface_fog(
        frame.fog_flags.x,
        frame.fog_distance.w,
        eye_y,
        ray_dir_y,
        cam_dist,
        frame.fog_layer0,
        frame.fog_layer1,
        frame.fog_inscatter,
        frame.fog_distance.xyz,
        frame.sky.rgb,
        frame.ground.rgb
    );
}

vec4 cloud_eval_fog(vec3 world_p, float cam_dist, bool is_ortho) {
    float eye_y = frame.inv_view[3].y;
    float ray_dir_y = is_ortho
        ? (-frame.inv_view[2].y)
        : ((world_p.y - eye_y) / max(cam_dist, 1.0e-5));
    float obs_eye_y = is_ortho ? (world_p.y - ray_dir_y * cam_dist) : eye_y;
    return cloud_eval_fog_ray(obs_eye_y, ray_dir_y, cam_dist);
}
#endif

// Mirror-aware similarity transform matching `CloudInstance::transform_point`.
vec3 transform_cloud_point(CloudInstance inst, vec3 local_p) {
    float s = inst.pos_scale.w;
    float abs_s = abs(s);
    vec3 p = vec3(local_p.x, local_p.y, (s < 0.0) ? -local_p.z : local_p.z) * abs_s;
    return quat_rotate(inst.rotation, p) + inst.pos_scale.xyz;
}

// Exact clipped 2D perspective projection bounds of a sphere on one view axis (Mara & McGuire 2013).
vec2 axis_bounds(float ca, float cz, float r, float near_z) {
    float d2 = ca * ca + cz * cz;
    float r2 = r * r;
    if (d2 <= r2) {
        return vec2(-1e4, 1e4);
    }
    float t = sqrt(d2 - r2);
    float inv_d2 = 1.0 / d2;
    float near_dz = cz - near_z;
    float h = sqrt(max(0.0, r2 - near_dz * near_dz));

    float dx_l = (ca * t - cz * r) * inv_d2;
    float dz_l = (cz * t + ca * r) * inv_d2;
    float lo = (t * dz_l > near_z) ? (dx_l / dz_l) : ((ca - h) / near_z);

    float dx_r = (ca * t + cz * r) * inv_d2;
    float dz_r = (cz * t - ca * r) * inv_d2;
    float hi = (t * dz_r > near_z) ? (dx_r / dz_r) : ((ca + h) / near_z);
    return vec2(lo, hi);
}

// Bounds from low to high. A camera with a flipped axis has a negative projection scale,
// which swaps them.
vec2 ordered(vec2 range) {
    return vec2(min(range.x, range.y), max(range.x, range.y));
}

// Deterministic PCG32 per-particle hash in [0, 1) for stable sub-pixel stochastic coverage.
float subpixel_hash(uint inst_idx, uint sphere_idx) {
    uint h = inst_idx * 747796405u + sphere_idx * 2891336453u + 277803737u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// 5-bit/channel color companding: gamma in LDR, reversible sqrt HDR up to 16x.
vec3 encode_rgb555(vec3 linear_rgb) {
    if (cloud_linear_output()) {
        return sqrt(clamp(linear_rgb, vec3(0.0), vec3(16.0)) * (1.0 / 16.0));
    }
    return sqrt(clamp(linear_rgb, vec3(0.0), vec3(1.0)));
}

vec3 decode_rgb555(vec3 s) {
    return cloud_linear_output() ? (s * s * 16.0) : (s * s);
}

// 15-bit companded RGB555 color payload (non-zero sentinel so 0u marks empty pixels).
uint pack_rgb555(vec3 linear_rgb) {
    vec3 s = encode_rgb555(linear_rgb);
    uint r = uint(round(s.r * 31.0));
    uint g = uint(round(s.g * 31.0));
    uint b = uint(round(s.b * 31.0));
    return max((r << 10u) | (g << 5u) | b, 1u);
}

vec3 unpack_rgb555(uint p) {
    float r = float((p >> 10u) & 31u) * (1.0 / 31.0);
    float g = float((p >> 5u) & 31u) * (1.0 / 31.0);
    float b = float(p & 31u) * (1.0 / 31.0);
    return decode_rgb555(vec3(r, g, b));
}

// 17-bit half-ULP-rounded IEEE Reverse-Z depth key (exact binary16 precision, monotonic in uint).
uint pack_depth_z17(float rev_z) {
    uint u = floatBitsToUint(clamp(rev_z, 1e-10, 1.0));
    return min((u + 0x1000u) >> 13u, 0x1FC00u);
}

// pack_depth_z17 maps [1e-10, 1] to [95967, 130048]. The 34082 ranks
// times three instances fit in 17 bits, leaving all 15 color bits intact.
const uint MIN_CLOUD_Z17 = 95967u;
const uint OWNERS_PER_WORD = 3u;

uint pack_micro_vis(float rev_z, vec3 linear_rgb) {
    return (pack_depth_z17(rev_z) << 15u) | pack_rgb555(linear_rgb);
}

float unpack_micro_depth(uint mv) {
    return clamp(uintBitsToFloat((mv >> 15u) << 13u), 0.0, 1.0);
}

vec3 shade_pbr_linear(
    vec3 sun_view,
    vec3 radiance,
    vec3 sky,
    vec3 ground,
    mat4 inv_view,
    vec3 base,
    float rough,
    vec3 emission,
    float metal,
    vec3 n_view,
    vec3 v_view
) {
    vec3 l = sun_view;
    vec3 h = normalize(v_view + l);
    float nl = max(dot(n_view, l), 0.0);
    float nv = max(dot(n_view, v_view), 0.001);
    float nh = max(dot(n_view, h), 0.0);
    float a = rough * rough;
    vec3 cr = cross(n_view, h);
    float nh_a = nh * a;
    float k = min(a / max(dot(cr, cr) + nh_a * nh_a, 1e-6), 453.5);
    float d_ggx = (k * k) / 3.14159265;
    float smith = 0.5 / max(mix(2.0 * nl * nv, nl + nv, a), 1e-5);
    vec3 f0 = mix(vec3(0.04), base, metal);
    float vh = 1.0 - clamp(dot(v_view, h), 0.0, 1.0);
    float vh2 = vh * vh;
    vec3 f = f0 + (vec3(1.0) - f0) * (vh2 * vh2 * vh);
    vec3 albedo = base * (1.0 - metal);
    vec3 direct = (albedo * (vec3(1.0) - f) / 3.14159265 + f * d_ggx * smith) * radiance * nl;

    float n_world_y = (inv_view * vec4(n_view, 0.0)).y;
    vec3 refl_view = reflect(-v_view, n_view);
    float refl_world_y = (inv_view * vec4(refl_view, 0.0)).y;
    vec3 hemi = mix(ground, sky, n_world_y * 0.5 + 0.5);
    vec3 env_spec = mix(ground, sky, refl_world_y * 0.5 + 0.5);
    vec2 env_brdf = env_brdf_approx(nv, rough);
    float rim = pow(1.0 - nv, 3.0);
    float ao = 0.55 + 0.45 * nv;
    vec3 ambient = (hemi * albedo * (vec3(1.0) - f0) + env_spec * (f0 * env_brdf.x + vec3(env_brdf.y))) * ao;
    return emission + ambient + direct + (base * 0.20 + emission * 0.45) * rim;
}

vec3 shade_pbr(
    vec3 sun_view,
    vec3 radiance,
    vec3 sky,
    vec3 ground,
    mat4 inv_view,
    vec3 base,
    float rough,
    vec3 emission,
    float metal,
    vec3 n_view,
    vec3 v_view
) {
    return cloud_output(shade_pbr_linear(
        sun_view, radiance, sky, ground, inv_view, base, rough, emission, metal, n_view, v_view
    ));
}

// Trig-free Cartesian real spherical harmonic matching `Orbital::harmonic`.
float orbital_harmonic(uint kind, vec3 u) {
    float h = 1.0;
    switch (kind) {
        case 2u:
            h = 1.7320508 * u.x;
            break;
        case 3u:
            h = 1.7320508 * u.y;
            break;
        case 4u:
            h = 1.7320508 * u.z;
            break;
        case 5u:
            h = 0.968 * (3.0 * u.z * u.z - 1.0);
            break;
        case 6u:
            h = 2.236 * u.x * u.z;
            break;
        case 7u:
            h = 2.236 * u.y * u.z;
            break;
        case 8u:
            h = 1.118 * (u.x * u.x - u.y * u.y);
            break;
        case 9u:
            h = 2.236 * u.x * u.y;
            break;
        default:
            break;
    }
    return h;
}

// Closed-form GTO / volumetric orbital emission along unit view ray `d`.
vec3 eval_orbital_glow(
    uint orbital,
    float r_out,
    vec3 c_view,
    vec3 d,
    mat4 inv_view,
    float time_seconds
) {
    uint kind = (orbital >> 16u) & 0xFu;
    float opacity = float((orbital >> 8u) & 0xFFu) * (1.0 / 255.0);
    if (opacity <= 0.0 || kind == 0u || r_out <= 0.0) {
        return vec3(0.0);
    }
    float b = dot(c_view, d);
    if (b + r_out <= 0.0) {
        return vec3(0.0);
    }
    vec3 p_rel = b * d - c_view;
    float d2 = dot(p_rel, p_rel);
    if (d2 >= r_out * r_out) {
        return vec3(0.0);
    }
    vec3 u_view = p_rel / sqrt(max(d2, 1e-8));
    vec3 u_world = (inv_view * vec4(u_view, 0.0)).xyz;
    float phase = float(orbital >> 20u) * (6.2831853 / 4096.0);
    float ang = time_seconds * 0.65 + phase;
    float sa = sin(ang);
    float ca = cos(ang);
    vec3 u_rot = vec3(u_world.x * ca - u_world.z * sa, u_world.y, u_world.x * sa + u_world.z * ca);
    float ylm = orbital_harmonic(kind, u_rot);
    float sigma = r_out * 0.42;
    float radial = exp(-0.5 * d2 / max(sigma * sigma, 1e-6));
    float alpha = min(radial * ylm * ylm * opacity, 0.55);
    if (alpha < 0.004) {
        return vec3(0.0);
    }
    vec3 lobe_col = (ylm >= 0.0) ? vec3(0.16, 0.72, 1.0) : vec3(0.55, 1.0, 0.28);
    return lobe_col * (alpha * 1.45 * 0.45);
}
