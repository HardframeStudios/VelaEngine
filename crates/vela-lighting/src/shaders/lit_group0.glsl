#pragma once
// Shared Group 0 LightingPipeline uniform & resource bindings.
#include "common.glsl"
#include "fog_common.glsl"
const uint STAGE_CSM = 1u;
const uint STAGE_SHADOW_CACHE = 2u;
const uint STAGE_HDR = 4u;
const uint STAGE_GTAO = 8u;
const uint STAGE_BENT_NORMAL = 16u;
const uint STAGE_CONTACT_SHADOWS = 32u;
const uint STAGE_CLUSTERED_LIGHTS = 64u;

layout(std140, set = 0, binding = 0) uniform LitFrame {
    mat4 clip;
    mat4 inv_clip_rel;
    mat4 cascade_vp[4];
    mat4 movable_vp[4];
    vec4 movable_texel;
    vec4 movable_depth_bias;
    vec4 cascade_end;
    vec4 cascade_fade_plane;
    vec4 cascade_fade_inv;
    vec4 cascade_texel;
    vec4 cascade_depth_bias;
    vec4 view_z_row;
    vec4 eye;           // xyz = eye, w = exposure
    vec4 parallel;      // xyz = parallel view dir, w = signed texture gradient scale (+ortho, -perspective)
    vec4 sun;           // xyz = sun dir, w = source_radius
    vec4 radiance;      // xyz = sun radiance, w = inv_shadow_size
    vec4 sky;           // xyz = sky ambient, w = normal_bias
    vec4 ground;        // xyz = ground ambient, w = texel_normal_bias
    vec4 shadow_tuning; // tan(sun radius), PCSS limit (world), inv_focal_x, shadow_size_f
    vec4 viewport;      // width, height, inv_w, inv_h
    vec4 z_params;      // b, o, s, 0
    uvec4 grid_dims;    // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 flags;        // stage_mask, cascade_count, debug_view, cache_hit_mask
    vec4 environment;   // fog density, surface grain, sky fade start, solar radius
#ifdef VELA_MIP_BLUR
    vec4 mip_blur;      // start distance, inverse span, maximum level, opaque bypass
#endif
#ifdef VELA_SUNSET_CLOUDS
    vec4 sunset;        // wind offset.xy, coverage, enabled
#endif
#ifdef VELA_SSR
    vec4 ssr;       // distance, thickness, roughness cutoff, strength
    vec4 ssr_range; // near, far, steps, unused
#endif
#ifdef VELA_COLORED_SHADOWS
    uvec4 lens_count;
    mat4 casters[16];
#endif
} frame;

struct GpuLocalLight {
    vec4 world_pos_radius;
    vec4 color_falloff;
    vec4 spot_dir_cos;
    vec4 attenuation;
};

#ifdef STAGE_FRAGMENT
// One array of shadow maps: a layer per cascade for casters that move (or for
// all of them without a cache), then a layer per cascade of the static cache.
layout(set = 0, binding = 1) uniform texture2DArray shadow_array;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;
layout(set = 0, binding = 3) uniform texture2D gtao_tex;
layout(set = 0, binding = 4) uniform texture2D contact_tex;
layout(set = 0, binding = 5) uniform sampler linear_sampler;
#ifdef VELA_IBL
layout(set = 0, binding = 18) uniform textureCube environment_cube;
layout(std140, set = 0, binding = 19) uniform Environment {
    vec4 sh[9];
    vec4 params; // sin(yaw), cos(yaw), intensity, max mip
} probe;
vec3 probe_direction(vec3 d) {
    return vec3(d.x * probe.params.y - d.z * probe.params.x, d.y, dot(d.xz, probe.params.xy));
}
#endif
layout(std430, set = 0, binding = 6) readonly buffer LightsBuf {
    GpuLocalLight lights[];
};
layout(std430, set = 0, binding = 7) readonly buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
layout(std430, set = 0, binding = 8) readonly buffer CellIndicesBuf {
    uint cell_indices[];
};
// `shadow_array` again, for fetching depth itself instead of comparing it.
layout(set = 0, binding = 16) uniform texture2DArray shadow_blockers;
layout(std430, set = 0, binding = 11) readonly buffer LfvInstancesBuf {
    GpuFogVolume lfv_instances[];
};
layout(std430, set = 0, binding = 12) readonly buffer LfvTilesBuf {
    uint lfv_tiles[];
};
layout(set = 0, binding = 13) uniform texture3D froxel_lut;
layout(set = 0, binding = 14) uniform texture2D god_rays_tex;
layout(set = 0, binding = 15) uniform texture2D half_depth_tex;
#include "volume_shadow.glsl"
#include "local_lights.glsl"

float lit_csm_shadow(vec3 p, vec3 n, float view_depth) {
    if ((frame.flags.x & STAGE_CSM) == 0u || frame.flags.y == 0u) {
        return 1.0;
    }
    uint count = min(frame.flags.y, 4u);
    uint ci = count;
    for (uint k = 0u; k < 4u; k = k + 1u) {
        if (k < count && view_depth < frame.cascade_end[k]) {
            ci = k;
            break;
        }
    }
    if (ci >= count) {
        return 1.0;
    }
    vec3 biased = p + n * (frame.sky.w * 2.0);
    uint layers = ((frame.flags.x & STAGE_SHADOW_CACHE) != 0u)
        ? (15u | ((frame.flags.w >> 4u) & 240u)) : 240u;
    return volume_shadow(ci, volume_uvz(frame.cascade_vp[ci], biased),
                         volume_uvz(frame.movable_vp[ci], biased), layers);
}

// Apply active STAGE_HEIGHT_FOG (matching forward_lit.glsl) or fallback Gaussian distance fog.
vec3 lit_apply_fog(vec3 hdr, vec3 p, float cam_dist) {
    if ((fog_u.vol_flags.x & STAGE_HEIGHT_FOG) != 0u) {
        vec3 ray_dir = (p - frame.eye.xyz) / max(cam_dist, 1.0e-5);
        float start = fog_u.distance_params.x;
        float cutoff = fog_u.distance_params.y;
        uint curve = uint(fog_u.layer0_albedo.w + 0.5);
        float obs_y = min(frame.eye.y, fog_u.clear_and_observer.w);
        if (cam_dist > start && (cutoff <= 0.0 || curve == 2u || cam_dist <= cutoff)) {
            float tau = height_tau(obs_y, ray_dir.y, start, cam_dist);
            float trans = exp(-tau);
            if (curve == 1u) {
                trans = exp(-tau * tau);
            } else if (curve == 2u) {
                trans = 1.0 - clamp((cam_dist - start) / max(cutoff - start, 1.0), 0.0, 1.0);
            }
            trans = clamp(max(trans, fog_u.inscatter_params.w), 0.0, 1.0);
            float fog_f = 1.0 - trans;
            float dissolve = clamp(fog_f * fog_f * fog_u.layer1_albedo.w, 0.0, 1.0);
            vec3 horizon = mix(frame.ground.rgb, frame.sky.rgb, clamp(ray_dir.y * 0.5 + 0.5, 0.0, 1.0));
            vec3 base = mix(fog_u.inscatter_params.rgb, horizon, dissolve);
            return hdr * trans + base * fog_f;
        }
        return hdr;
    }
    if (frame.environment.x > 0.0) {
        float fog_t = 1.0 - exp(-frame.environment.x * frame.environment.x * cam_dist * cam_dist);
        vec3 fog_col = mix(frame.ground.rgb, frame.sky.rgb, 0.35);
        return mix(hdr, fog_col, clamp(fog_t, 0.0, 1.0));
    }
    return hdr;
}

// Optional extra spotlight evaluation for custom deferred flashlight projectors.
// pos_inv_range = (pos.xyz, 1.0 / max(range, 1e-4)) [w <= 0 disables]
// dir_cos_outer = (unit_dir.xyz, cos_outer)
// col_cos_inner = (radiance.rgb, cos_inner)
void lit_eval_extra_spot(
    vec4 pos_inv_range,
    vec4 dir_cos_outer,
    vec4 col_cos_inner,
    vec3 p,
    vec3 n,
    vec3 v,
    float nv,
    float rough,
    vec3 f0,
    BrdfEnergy energy,
    inout vec3 direct_diff,
    inout vec3 direct_spec
) {
    if (pos_inv_range.w <= 0.0) {
        return;
    }
    vec3 to_l = pos_inv_range.xyz - p;
    float d2 = dot(to_l, to_l);
    float d = sqrt(max(d2, 1.0e-8));
    vec3 l = to_l / d;
    float u = d * pos_inv_range.w;
    if (u >= 1.0) {
        return;
    }
    float win = max(1.0 - u * u * u * u, 0.0);
    float att = (win * win) / (d2 + 0.01);
    float cd = dot(-l, dir_cos_outer.xyz);
    float cone = smoothstep(dir_cos_outer.w, max(col_cos_inner.w, dir_cos_outer.w + 1.0e-4), cd);
    float nl = max(dot(n, l), 0.0);
    if (nl <= 0.0 || cone <= 0.0) {
        return;
    }
    vec3 rad = col_cos_inner.rgb * (att * cone);
    BrdfSplit sb = eval_pbr_split(energy, f0, rough, n, v, l);
    direct_diff += sb.diffuse * rad;
    direct_spec += sb.specular * rad;
}
#endif
