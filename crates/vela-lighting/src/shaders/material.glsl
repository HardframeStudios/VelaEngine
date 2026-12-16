#ifdef VELA_MATERIALS
#include "../../../../src/shaders/material_maps.glsl"

#if defined(ENTRY_vertex) || defined(ENTRY_prepass_vs) || defined(ENTRY_depth_masked) || defined(ENTRY_vertex_virtual) || defined(ENTRY_prepass_vs_virtual) || defined(ENTRY_depth_virtual)
layout(std430, set = 1, binding = 2) readonly buffer MapIds { uint map_ids[]; };
layout(std430, set = 1, binding = 7) readonly buffer Uvs { vec2 uvs[]; };
layout(location = 6) flat out uint v_map;
layout(location = 7) out vec2 v_uv;
#endif

#if defined(ENTRY_fragment) || defined(ENTRY_prepass_fs)
struct Factors {
    vec4 color;
    vec3 orm;
    vec3 emission;
    bool blend;
};

// Raster derivatives, never differences between adjacent visibility IDs.
Factors read_maps(inout vec3 normal, vec3 world) {
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    vec3 px = dFdx(world);
    vec3 py = dFdy(world);
    SurfaceMaps mat = materials[v_map];
#ifdef ENTRY_prepass_fs
    if ((mat.layers.x >> 30u) == 2u) { discard; }
#endif
    vec4 color = base_sample(mat.layers.x, dx, dy);
    color.a = coverage_alpha(mat, color.a);
    normal = mapped_normal(mat, normal, px, py, dx, dy);
    vec3 orm = vec3(1.0);
    vec3 emission = vec3(1.0);
    if (mat.layers.z != 0u) {
        orm = textureGrad(sampler2DArray(orm_maps, base_sampler), vec3(v_uv, float(mat.layers.z - 1u)), dx, dy).rgb;
        orm.r = mix(1.0, orm.r, mat.factors.y);
    }
    if (mat.layers.w != 0u) {
        emission = textureGrad(sampler2DArray(emissive_maps, base_sampler), vec3(v_uv, float(mat.layers.w - 1u)), dx, dy).rgb;
    }
    return Factors(color, orm, emission, (mat.layers.x >> 30u) == 2u);
}
#endif
#endif
