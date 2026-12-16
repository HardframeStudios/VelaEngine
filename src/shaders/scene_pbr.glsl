#version 450
#define VELA_TEXTURES 1
#define VELA_PBR 1

#if defined(ENTRY_fragment) || defined(ENTRY_coverage)
layout(location = 5) in vec2 v_uv;
layout(location = 6) flat in uint v_map;
layout(set = 1, binding = 0) uniform texture2DArray base_maps;
layout(set = 1, binding = 1) uniform sampler base_sampler;
struct SurfaceMaps {
    uvec4 layers;
    vec4 factors; // normal scale, AO strength, opacity, cutoff
};
layout(std430, set = 1, binding = 3) readonly buffer MaterialBuffer {
    SurfaceMaps materials[];
};

vec4 base_sample(uint word, vec2 dx, vec2 dy) {
    uint layer = word & 0x3fffffffu;
    if (layer == 0u) { return vec4(1.0); }
    return textureGrad(sampler2DArray(base_maps, base_sampler), vec3(v_uv, float(layer - 1u)), dx, dy);
}

float coverage_alpha(SurfaceMaps mat, float alpha) {
    uint mode = mat.layers.x >> 30u;
    float opacity = alpha * mat.factors.z;
    if (mode == 1u && opacity < mat.factors.w) { discard; }
    return mode == 2u ? opacity : 1.0;
}
#endif

#ifdef ENTRY_coverage
void main() {
    SurfaceMaps mat = materials[v_map];
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    uint mode = mat.layers.x >> 30u;
    if (mode == 2u) { discard; }
    if (mode == 1u) {
        float alpha = coverage_alpha(mat, base_sample(mat.layers.x, dx, dy).a);
    }
}
#endif

#ifdef ENTRY_fragment
layout(set = 1, binding = 4) uniform texture2DArray normal_maps;
layout(set = 1, binding = 5) uniform texture2DArray orm_maps;
layout(set = 1, binding = 6) uniform texture2DArray emissive_maps;

// Differentiate before any discard. Project dP/du onto the interpolated
// tangent plane; use dP/dv to retain handedness on mirrored UV islands.
vec3 mapped_normal(SurfaceMaps mat, vec3 n, vec3 px, vec3 py, vec2 dx, vec2 dy) {
    uint layer = mat.layers.y & 0x7fffffffu;
    float det = dx.x * dy.y - dy.x * dx.y;
    if (layer == 0u || det == 0.0 || mat.factors.x == 0.0) { return n; }
    vec3 t = (px * dy.y - py * dx.y) * sign(det);
    t -= n * dot(n, t);
    if (dot(t, t) < 1e-30) { return n; }
    t = normalize(t);
    vec3 b = cross(n, t);
    b *= sign(dot(b, (py * dx.x - px * dy.x) * sign(det)));
    vec3 local = textureGrad(sampler2DArray(normal_maps, base_sampler), vec3(v_uv, float(layer - 1u)), dx, dy).rgb * 2.0 - 1.0;
    if ((mat.layers.y >> 31u) != 0u) {
        local.z = sqrt(max(0.0, 1.0 - dot(local.xy, local.xy)));
    }
    vec3 world = (t * local.x + b * local.y) * mat.factors.x + n * local.z;
    return dot(world, world) > 1e-12 ? normalize(world) : n;
}
#endif

#include "scene.glsl"
