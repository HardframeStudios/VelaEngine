#pragma once
// One local shadow map: std140 mirror of `GpuLocalShadowSlot`.

struct LocalShadowSlot {
    mat4 view_proj;
    vec4 apex_inv_res; // xyz = shadow apex world pos, w = inv_resolution
    // x = depth bias and y = normal bias, both per metre from the apex, z = sample_layer,
    // w = near * far / (far - near)
    vec4 params;
};

// Reverse-Z depth to compare with, for a receiver at `ndc_z` and view depth `depth` moved towards
// the lamp by `share` of that depth. The map holds w / depth - const, so a fixed step of it would
// be millimetres next to the lamp and metres far from it.
float local_shadow_reference(LocalShadowSlot slot, float ndc_z, float depth, float share) {
    float s = min(share, 0.5);
    return clamp(ndc_z + slot.params.w * s / (depth * (1.0 - s)), 0.0, 1.0);
}
