#ifdef VELA_MATERIALS
#include "material_maps.glsl"

// The entries that can draw transparent surfaces. The opacity of glass takes the place of
// diffuse light only: it shows its whole reflection however clear it is. For every other
// surface opacity is a part of the coverage.
#if defined(VELA_BLEND) && (defined(ENTRY_fragment) || defined(ENTRY_blend_fs))
#define BLENDED
#endif

#if defined(ENTRY_vertex) || defined(ENTRY_prepass_vs) || defined(ENTRY_depth_masked) || defined(ENTRY_vertex_virtual) || defined(ENTRY_prepass_vs_virtual) || defined(ENTRY_depth_virtual)
layout(std430, set = 1, binding = 2) readonly buffer MapIds { uint map_ids[]; };
layout(std430, set = 1, binding = 7) readonly buffer Uvs { vec2 uvs[]; };
layout(location = 6) flat out uint v_map;
layout(location = 7) out vec2 v_uv;
#endif

#if defined(ENTRY_fragment) || defined(ENTRY_blend_fs) || defined(ENTRY_prepass_fs)
struct Factors {
    vec4 color;
    vec3 orm;
    vec3 emission;
    bool blend;
#ifdef BLENDED
    float cover;   // how much of the pixel the surface covers
    float opacity; // of the body of glass, where it does; 1 for the rest
#endif
};

// Raster derivatives, never differences between adjacent visibility IDs.
Factors read_maps(inout vec3 normal, vec3 world, vec3 view_dir) {
#ifdef ENTRY_prepass_fs
    vec2 footprint = prepass.grad_scale.xy;
#else
    float fx = abs(frame.parallel.w);
    vec2 footprint = vec2(fx, frame.z_params.w > 0.0 ? frame.z_params.w : fx);
#endif
    vec2 dx = dFdx(v_uv) * footprint.x;
    vec2 dy = dFdy(v_uv) * footprint.y;
    vec3 px = dFdx(world);
    vec3 py = dFdy(world);
    // Slot zero is the plain mesh. Differentiate before branching so mapped
    // neighbours in a mixed quad still get their full footprint.
    if (v_map == 0u) {
        return Factors(vec4(1.0), vec3(1.0), vec3(1.0), false
#ifdef BLENDED
            , 1.0, 1.0
#endif
        );
    }
    SurfaceMaps mat = materials[v_map];
#if defined(ENTRY_prepass_fs) && !defined(NO_DISCARD)
    if ((mat.layers.x >> 30u) >= 2u) { discard; }
#endif
#ifdef VELA_PARALLAX
    vec2 uv = parallax_uv(mat, v_uv, normal, view_dir, px, py, dx, dy);
#else
    vec2 uv = v_uv;
#endif
    uint wrap = mat_wrap(mat);
    vec4 color = base_sample_uv(mat.layers.x, wrap, uv, dx, dy);
#ifdef BLENDED
    bool glass = (mat.layers.x >> 30u) == 3u;
    float cover = color.a;
#endif
#ifndef NO_DISCARD
    color.a = coverage_alpha(mat, color.a);
#endif
    normal = mapped_normal_uv(mat, uv, normal, px, py, dx, dy);
    vec3 orm = vec3(1.0);
    vec3 emission = vec3(1.0);
    uint orm_layer = mat_orm(mat);
    uint emissive_layer = mat_emissive(mat);
    if (orm_layer != 0u) {
        orm = orm_sample_uv(orm_layer, wrap, uv, dx, dy);
        orm.r = mix(1.0, orm.r, mat.factors.y);
    }
    if (emissive_layer != 0u) {
        emission = emissive_sample_uv(emissive_layer, wrap, uv, dx, dy);
    }
    return Factors(color, orm, emission, (mat.layers.x >> 30u) >= 2u
#ifdef BLENDED
        , glass ? cover : color.a, glass ? mat.factors.z : 1.0
#endif
    );
}
#endif
#endif
