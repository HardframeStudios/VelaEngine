#pragma once
// Clustered Forward+ local light evaluation (point, spot, optional rect area,
// and optional budgeted local shadow maps).

#ifdef VELA_AREA_LIGHTS
#include "area_lights.glsl"
#endif

#ifdef VELA_LOCAL_SHADOWS
#include "local_shadows.glsl"
#endif

#ifdef VELA_SPOT_COOKIES
layout(set = 0, binding = 22) uniform texture2DArray spot_cookie_array;

// Right and down of the cookie, scaled to the cone. `GpuLocalLight::set_cookie_up` measures the
// turn against this basis. It must not depend on the shadow slot: lamps get and lose one as the
// camera moves.
mat2x3 spot_cookie_axes(GpuLocalLight light) {
    vec3 sd = light.spot_dir_cos.xyz;
    float sgn = sd.z > -1e-30 ? 1.0 : -1.0;
    float a = -1.0 / (sgn + sd.z);
    float b = sd.x * sd.y * a;
    vec3 x = vec3(1.0 + sgn * sd.x * sd.x * a, sgn * b, -sgn * sd.x);
    vec3 y = vec3(b, sgn + sd.y * sd.y * a, -sd.y);
    float turn = fract(light.attenuation.z) * 6.28318530718;
    vec3 right = cos(turn) * x + sin(turn) * y;
    float oc = clamp(light.spot_dir_cos.w, 1e-3, 0.9999);
    float inv_tan = oc * inversesqrt(max(1.0 - oc * oc, 1e-6));
    return mat2x3(right, cross(sd, right)) * (0.5 * inv_tan);
}

vec2 spot_cookie_uv(GpuLocalLight light, mat2x3 axes, vec3 pos) {
    vec3 d = pos - light.world_pos_radius.xyz;
    float z = dot(d, light.spot_dir_cos.xyz);
    if (z <= 1e-4) {
        return vec2(-1.0);
    }
    return vec2(dot(d, axes[0]), dot(d, axes[1])) / z + vec2(0.5);
}

// How far the plane of the surface moves under one pixel, right and down. From the ray of the
// pixel, not from its neighbours: they show another surface at an edge, and WGSL refuses
// their difference behind a branch that depends on the pixel.
mat2x3 surface_footprint(vec3 v, vec3 ng, float view_depth) {
    bool parallel = frame.parallel.w > 0.0;
    float fx = abs(frame.parallel.w);
    vec2 scale = vec2(fx, frame.z_params.w > 0.0 ? frame.z_params.w : fx);
    vec2 ndc = 2.0 * frame.viewport.zw * scale * (parallel ? 1.0 : view_depth);
    vec3 dx = frame.inv_clip_rel[0].xyz * ndc.x;
    vec3 dy = frame.inv_clip_rel[1].xyz * ndc.y;
    float facing = dot(ng, v);
    vec3 along = v / (facing < 0.0 ? min(facing, -1e-3) : max(facing, 1e-3));
    return mat2x3(dx - along * dot(ng, dx), dy - along * dot(ng, dy));
}
#endif

uint eval_clustered_local_lights(
    vec2 pixel,
    float view_depth,
    BrdfEnergy energy,
    vec3 f0,
    float rough,
    vec3 p,
    vec3 n,
    vec3 ng,
    vec3 v,
    inout vec3 direct_diff,
    inout vec3 direct_spec
) {
    if ((frame.flags.x & STAGE_CLUSTERED_LIGHTS) == 0u || frame.grid_dims.x == 0u) {
        return 0u;
    }
    uvec2 px = uvec2(pixel);
    uvec2 tile_xy = min(px >> uvec2(frame.grid_dims.w), frame.grid_dims.xy - uvec2(1u));
    float z_arg = max(view_depth * frame.z_params.x + frame.z_params.y, 1.0);
    uint z_slice = min(uint(max(log2(z_arg) * frame.z_params.z, 0.0)), frame.grid_dims.z - 1u);
    uint cell_idx = (z_slice * frame.grid_dims.y + tile_xy.y) * frame.grid_dims.x + tile_xy.x;
    uvec2 header = cell_headers[cell_idx];
    uint cell_light_count = header.x;
    uint start = header.y;
#ifdef VELA_SPOT_COOKIES
    mat2x3 footprint = mat2x3(0.0);
    if (cell_light_count > 0u) { footprint = surface_footprint(v, ng, view_depth); }
#endif

#ifdef VELA_LOCAL_SHADOWS
    vec3 face_n = (dot(ng, ng) > 1e-20) ? normalize(ng) : n;
#endif

    for (uint k = 0u; k < cell_light_count; k = k + 1u) {
        uint light_id = k;
        if (start != 0xffffffffu) { light_id = cell_indices[start + k]; }
        GpuLocalLight light = lights[light_id];
        if (light.spot_dir_cos.w < -2.5) {
#ifdef VELA_AREA_LIGHTS
            vec3 from_rect = p - light.world_pos_radius.xyz;
            float rect_rad = light.world_pos_radius.w;
            float rect_dist_sq = dot(from_rect, from_rect);
            if (dot(from_rect, light.spot_dir_cos.xyz) <= 1e-4
                || rect_dist_sq >= rect_rad * rect_rad) {
                continue;
            }
            // Exact receiver horizon support-function cull before shadows & LTC/Stokes.
            uint oct_packed = uint(light.attenuation.w + 0.5);
            vec2 oct = vec2(float(oct_packed >> 12u), float(oct_packed & 4095u)) * (2.0 / 4095.0) - vec2(1.0);
            float oct_z = 1.0 - abs(oct.x) - abs(oct.y);
            float oct_t = max(-oct_z, 0.0);
            vec3 lx = normalize(vec3(
                oct.x + ((oct.x >= 0.0) ? -oct_t : oct_t),
                oct.y + ((oct.y >= 0.0) ? -oct_t : oct_t),
                oct_z
            ));
            vec3 ly = cross(lx, light.spot_dir_cos.xyz);
            float rh = abs(dot(n, lx)) * light.attenuation.x + abs(dot(n, ly)) * light.attenuation.z;
            if (-dot(n, from_rect) + rh <= 0.0) {
                continue;
            }
            float vis = 1.0;
#ifdef VELA_LOCAL_SHADOWS
            uint slot_p1 = uint(light.attenuation.y + 0.5);
            if (slot_p1 != 0u) {
                vis = local_shadow_visibility(slot_p1 - 1u, p, face_n);
                if (vis <= 1e-5) {
                    continue;
                }
            }
#endif
            BrdfSplit ab = eval_rect_area_light_frame(light, energy, rough, p, n, v, rect_dist_sq, lx, ly);
            direct_diff = direct_diff + ab.diffuse * vis;
            direct_spec = direct_spec + ab.specular * vis;
#endif
            continue;
        }
        vec3 to_light = light.world_pos_radius.xyz - p;
        float dist_sq = dot(to_light, to_light);
        float rad = light.world_pos_radius.w;
        float inv_r2 = 1.0 / max(rad * rad, 1e-6);
        float ratio_sq = dist_sq * inv_r2;
        if (ratio_sq >= 1.0 || dist_sq <= 1e-8) {
            continue;
        }
        vec3 l_dir = to_light * inversesqrt(dist_sq);
        float atten = distance_attenuation(dist_sq, ratio_sq, light.attenuation.x, light.color_falloff.w);
        bool is_spot = light.spot_dir_cos.w > -1.5;
        if (is_spot) {
            float cone = clamp((dot(l_dir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.attenuation.w, 0.0, 1.0);
            atten = atten * cone * cone;
        }
        if (atten > 1e-5) {
            vec3 cookie = vec3(1.0);
#ifdef VELA_SPOT_COOKIES
            uint cookie_p1 = uint(light.attenuation.z);
            if (is_spot && cookie_p1 != 0u) {
                mat2x3 axes = spot_cookie_axes(light);
                vec2 cuv = spot_cookie_uv(light, axes, p);
                if (cuv.x < 0.0 || cuv.x > 1.0 || cuv.y < 0.0 || cuv.y > 1.0) {
                    continue;
                }
                vec2 cdx = clamp(spot_cookie_uv(light, axes, p + footprint[0]) - cuv, vec2(-0.25), vec2(0.25));
                vec2 cdy = clamp(spot_cookie_uv(light, axes, p + footprint[1]) - cuv, vec2(-0.25), vec2(0.25));
                cookie = textureGrad(
                    sampler2DArray(spot_cookie_array, linear_sampler),
                    vec3(cuv, float(cookie_p1 - 1u)),
                    cdx,
                    cdy
                ).rgb;
                if (max(cookie.r, max(cookie.g, cookie.b)) <= 1e-5) {
                    continue;
                }
            }
#endif
            float vis = 1.0;
#ifdef VELA_LOCAL_SHADOWS
            uint slot_p1 = uint(light.attenuation.y + 0.5);
            if (slot_p1 != 0u) {
                uint slot_idx = local_shadow_slot_at(slot_p1, p - light.world_pos_radius.xyz);
                vis = local_shadow_visibility(slot_idx, p, face_n);
            }
#endif
            if (vis > 1e-5) {
                BrdfSplit lb = eval_pbr_split(energy, f0, rough, n, v, l_dir);
                vec3 l_rad = light.color_falloff.rgb * (atten * vis) * cookie;
                direct_diff = direct_diff + lb.diffuse * l_rad;
                direct_spec = direct_spec + lb.specular * l_rad;
            }
        }
    }
    return cell_light_count;
}
