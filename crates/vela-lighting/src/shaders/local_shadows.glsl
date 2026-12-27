#pragma once
// Optional budgeted local shadow maps (Depth32Float 2D array + UBO slots).
// Reuses shadow_sampler (GreaterEqual linear hardware PCF) with Reverse-Z depth.

#include "local_shadow_slot.glsl"

layout(set = 0, binding = 20) uniform texture2DArray local_shadow_array;
layout(std140, set = 0, binding = 21) uniform LocalShadows {
    uvec4 counts; // x = active_slots, y = resolution, zw = 0
    LocalShadowSlot slots[32];
} local_shadows;

uint local_point_shadow_face(vec3 dir) {
    vec3 a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        return (dir.x >= 0.0) ? 0u : 1u;
    }
    if (a.y >= a.z) {
        return (dir.y >= 0.0) ? 2u : 3u;
    }
    return (dir.z >= 0.0) ? 4u : 5u;
}

// `normal` is that of the triangle, not of its shading: it tells how depth changes along the map.
float local_shadow_visibility(uint slot_idx, vec3 world_pos, vec3 normal) {
    if (slot_idx >= local_shadows.counts.x || slot_idx >= 32u) {
        return 1.0;
    }
    LocalShadowSlot slot = local_shadows.slots[slot_idx];
    vec3 to_apex = slot.apex_inv_res.xyz - world_pos;
    float dist = length(to_apex);
    vec3 biased_pos = world_pos + normal * (slot.params.y * dist);
    vec4 clip = slot.view_proj * vec4(biased_pos, 1.0);
    if (clip.w <= 1e-5) {
        return 1.0;
    }
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    // On a plane the normal offset and this step both clear their length / cos, and the filter
    // needs its radius * tan: enough at any slope once they add up to the radius.
    float cos_apex = max(dot(normal, to_apex) / max(dist, 1e-6), 0.05);
    float ref_z = local_shadow_reference(slot, ndc.z, clip.w, slot.params.x / cos_apex);
    float inv_res = slot.apex_inv_res.w;
    vec2 texel = uv / inv_res;
    vec2 base = floor(texel - vec2(0.5)) + vec2(0.5);
    vec2 f = texel - base;
    // 3x3 tent filter decomposed into 4 hardware bilinear comparison taps.
    vec2 uw = vec2(3.0 - 2.0 * f.x, 1.0 + 2.0 * f.x);
    vec2 vw = vec2(3.0 - 2.0 * f.y, 1.0 + 2.0 * f.y);
    vec2 u = vec2((2.0 - f.x) / uw.x - 1.0, f.x / uw.y + 1.0);
    vec2 v = vec2((2.0 - f.y) / vw.x - 1.0, f.y / vw.y + 1.0);
    vec2 lo = vec2(inv_res * 0.5);
    vec2 hi = vec2(1.0 - inv_res * 0.5);
    vec2 uv0 = clamp((base + vec2(u.x, v.x)) * inv_res, lo, hi);
    vec2 uv1 = clamp((base + vec2(u.y, v.x)) * inv_res, lo, hi);
    vec2 uv2 = clamp((base + vec2(u.x, v.y)) * inv_res, lo, hi);
    vec2 uv3 = clamp((base + vec2(u.y, v.y)) * inv_res, lo, hi);
    float layer = slot.params.z;
    float sum = uw.x * vw.x * texture(sampler2DArrayShadow(local_shadow_array, shadow_sampler), vec4(uv0, layer, ref_z))
              + uw.y * vw.x * texture(sampler2DArrayShadow(local_shadow_array, shadow_sampler), vec4(uv1, layer, ref_z))
              + uw.x * vw.y * texture(sampler2DArrayShadow(local_shadow_array, shadow_sampler), vec4(uv2, layer, ref_z))
              + uw.y * vw.y * texture(sampler2DArrayShadow(local_shadow_array, shadow_sampler), vec4(uv3, layer, ref_z));
    return sum * (1.0 / 16.0);
}
