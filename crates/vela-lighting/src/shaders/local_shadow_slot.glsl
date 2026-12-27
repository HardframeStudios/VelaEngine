#pragma once
// One local shadow map: std140 mirror of `GpuLocalShadowSlot`.

struct LocalShadowSlot {
    mat4 view_proj;
    vec4 apex_inv_res; // xyz = shadow apex world pos, w = inv_resolution
    // x = depth bias and y = normal bias, both per metre from the apex, z = sample_layer,
    // w = near * far / (far - near)
    vec4 params;
};

// Added to the slot + 1 of a light that has six faces: `SHADOW_CUBE`.
const uint LOCAL_SHADOW_CUBE = 64u;

uint local_shadow_face(vec3 dir) {
    vec3 a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        return (dir.x >= 0.0) ? 0u : 1u;
    }
    if (a.y >= a.z) {
        return (dir.y >= 0.0) ? 2u : 3u;
    }
    return (dir.z >= 0.0) ? 4u : 5u;
}

// The slot that shows what lies along `from_light`. `slot_p1` is `attenuation.y`, not zero.
uint local_shadow_slot_at(uint slot_p1, vec3 from_light) {
    if (slot_p1 > LOCAL_SHADOW_CUBE) {
        return slot_p1 - LOCAL_SHADOW_CUBE - 1u + local_shadow_face(from_light);
    }
    return slot_p1 - 1u;
}

// Reverse-Z depth to compare with, for a receiver at `ndc_z` and view depth `depth` moved towards
// the lamp by `share` of that depth. The map holds w / depth - const, so a fixed step of it would
// be millimetres next to the lamp and metres far from it.
float local_shadow_reference(LocalShadowSlot slot, float ndc_z, float depth, float share) {
    float s = min(share, 0.5);
    return clamp(ndc_z + slot.params.w * s / (depth * (1.0 - s)), 0.0, 1.0);
}
