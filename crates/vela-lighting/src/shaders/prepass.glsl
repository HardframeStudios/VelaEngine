#version 450
#ifdef ENTRY_prepass_solid_fs
// `prepass_fs` for surfaces that cover every pixel of theirs. Nothing here may discard: a
// tile-based GPU then shades only the nearest surface of a pixel, whatever the order of the draws.
#define ENTRY_prepass_fs
#define NO_DISCARD
#endif
// Stage 3 — Fast Reverse-Z Depth + Rg32Uint Visibility Buffer Prepass.
// Encodes `(instance_row + 1) | (contact_caster << 31)` in `.x` and 32-bit
// branchless snorm16x2 octahedral world normal in `.y`, eliminating the second
// full geometry rasterization pass while preserving exact indexed vertex cache hits.

#include "common.glsl"

layout(std140, set = 0, binding = 0) uniform PrepassUniform {
    mat4 clip;
    vec4 eye; // xyz position, w debug view
    vec4 parallel;
    vec4 grad_scale; // xy display-grid texture footprint scale
} prepass;

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

layout(std430, set = 1, binding = 0) readonly buffer InstancesBuf {
    Instance instances[];
};

#include "material.glsl"
#include "vertex_colors.glsl"
#include "baked_light.glsl"

#ifdef ENTRY_prepass_vs
layout(location = 0) in vec3 in_p;
layout(location = 1) in vec3 in_n;
layout(location = 2) in uint in_row;

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out uint v_vis_meta;
layout(location = 3) flat out uint v_lod;

void main() {
#ifdef VELA_VERTEX_COLORS
    v_tint = vertex_tint(uint(gl_VertexIndex));
#endif
#ifdef VELA_MATERIALS
    v_map = map_ids[instance_row(in_row)];
    v_uv = vec2(0.0);
    if (v_map != 0u) { v_uv = uvs[gl_VertexIndex]; }
#endif
    Instance inst = instances[instance_row(in_row)];
    vec4 p4 = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, in_n), dot(y, in_n), dot(z, in_n))) * sign(dot(x, inst.a.xyz));
    // Geometry debug replaces the row payload with 1 for whole meshes or
    // vertex pool offset + 2 for clusters. The contact flag stays intact.
    uint base_meta = (prepass.eye.w == 9.0) ? 1u : (instance_row(in_row) + 1u);
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    gl_Position = prepass.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_vis_meta = base_meta | contact_bit;
    v_lod = lod_code(in_row, 0u);
#ifdef VELA_BAKED
    v_baked = baked_vertex(instance_row(in_row), uint(gl_VertexIndex));
#endif
}
#endif

#ifdef ENTRY_prepass_vs_virtual
layout(std430, set = 2, binding = 0) readonly buffer PoolVertsBuf {
    float v_pool_verts[];
};
layout(std430, set = 2, binding = 1) readonly buffer ClusterVertsBuf {
    uint v_cluster_verts[];
};
layout(std430, set = 2, binding = 2) readonly buffer VisClustersBuf {
    uvec4 v_vis_clusters[];
};
#ifdef VELA_BAKED
#include "baked_page.glsl"
#endif

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out uint v_vis_meta;
layout(location = 3) flat out uint v_lod;

void main() {
    uint vid = uint(gl_VertexIndex);
    uvec4 vis = v_vis_clusters[vid >> 9u];
    uint local_v = vid & 511u;
    vec3 vp;
    vec3 vn;
    if ((vis.y & 0x80000000u) != 0u) {
        uint qoff = vis.y & 0x3FFFFFFFu;
        float ox = uintBitsToFloat(v_cluster_verts[qoff]);
        float oy = uintBitsToFloat(v_cluster_verts[qoff + 1u]);
        float oz = uintBitsToFloat(v_cluster_verts[qoff + 2u]);
        float q = uintBitsToFloat(v_cluster_verts[qoff + 3u]);
        uint pv = qoff + 4u + local_v * 3u;
        uint w0 = v_cluster_verts[pv];
        uint w1 = v_cluster_verts[pv + 1u];
        uint w2 = v_cluster_verts[pv + 2u];
        float dx = float(w0 & 0x1FFFFFu);
        float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        float dz = float((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3(dx, dy, dz), vec3(q), vec3(ox, oy, oz));
        vn = unpack_oct_normal(w2);
    } else if ((vis.y & 0x40000000u) != 0u) {
        uint pv = (vis.y & 0x3FFFFFFFu) + local_v * 6u;
        vp = uintBitsToFloat(uvec3(v_cluster_verts[pv], v_cluster_verts[pv + 1u], v_cluster_verts[pv + 2u]));
        vn = uintBitsToFloat(uvec3(v_cluster_verts[pv + 3u], v_cluster_verts[pv + 4u], v_cluster_verts[pv + 5u]));
    } else {
        uint gv = v_cluster_verts[vis.y + local_v] * 6u;
        vp = vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
        vn = vec3(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
    }
#include "virtual_uv.glsl"
#ifdef VELA_VERTEX_COLORS
    v_tint = vec3(1.0);
    if ((vis.y & 0xC0000000u) == 0u) {
        v_tint = vertex_tint(v_cluster_verts[vis.y + local_v]);
    }
#endif
    Instance inst = instances[instance_row(vis.x)];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, vn), dot(y, vn), dot(z, vn))) * sign(dot(x, inst.a.xyz));
    uint base_meta = (prepass.eye.w == 9.0) ? ((vis.y & 0x3FFFFFFFu) + 2u) : (instance_row(vis.x) + 1u);
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    gl_Position = prepass.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_vis_meta = base_meta | contact_bit;
    v_lod = lod_code(vis.x, vis.w);
#ifdef VELA_BAKED
    if ((vis.y & 0xC0000000u) == 0u) {
        v_baked = baked_vertex(instance_row(vis.x), v_cluster_verts[vis.y + local_v]);
    } else {
        v_baked = baked_page_vertex(instance_row(vis.x), vis.y & 0x3FFFFFFFu, local_v);
    }
#endif
}
#endif

#ifdef ENTRY_prepass_fs
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in uint v_vis_meta;
layout(location = 3) flat in uint v_lod;

layout(location = 0) out uvec2 o_vis;
#ifdef VELA_TINT_TARGET
layout(location = 1) out vec4 o_tint;
#endif
#ifdef VELA_MATERIALS
layout(location = 1) out uvec4 o_surface;
#if defined(VELA_BAKED) && !defined(VELA_BAKED_PACKED)
layout(location = 2) out uint o_baked;
#endif
#elif defined(VELA_BAKED)
layout(location = 1) out uint o_baked;
#endif
#ifdef VELA_BAKED
layout(location = 8) in vec3 v_baked;
#ifdef VELA_MATERIALS
layout(location = 2) out uint o_baked;
#else
layout(location = 1) out uint o_baked;
#endif
#endif

void main() {
    vec3 v = normalize((prepass.parallel.w > 0.0) ? prepass.parallel.xyz : (prepass.eye.xyz - v_p));
    vec3 front = normalize(v_n);
    vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p));
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    bool flip_n = (dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
#ifdef VELA_MATERIALS
    Factors m = read_maps(front, v_p, v);
#ifdef VELA_VERTEX_COLORS
    m.color.rgb *= v_tint;
#endif
    // Preserve dark sRGB tints and HDR emissive textures in linear FP16.
    o_surface = uvec4(packUnorm4x8(vec4(m.orm, 1.0)), packHalf2x16(m.color.rg),
                      packHalf2x16(vec2(m.color.b, m.emission.r)), packHalf2x16(m.emission.gb));
#endif
#ifdef VELA_BAKED_PACKED
    // 11, 11 and 10 bits of the square root keep dark tints finer than 8-bit sRGB does.
    uvec3 tint = uvec3(sqrt(clamp(m.color.rgb, vec3(0.0), vec3(1.0))) * vec3(2047.0, 2047.0, 1023.0) + vec3(0.5));
    o_surface.y = tint.r | (tint.g << 11u) | (tint.b << 22u);
    o_surface.z = pack_rgb9e5(m.emission);
    o_surface.w = baked_light();
#elif defined(VELA_BAKED)
    o_baked = baked_light();
#endif
    vec3 n = flip_n ? -front : front;
#ifndef NO_DISCARD
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
#endif
    uint shading = pack_oct_normal(n);
#ifdef VELA_MATERIALS
    // Store two signed oct8 face components in the unused ORM alpha and
    // the bottom four bits of each snorm16 shading component. All existing
    // visibility readers retain at least 12 bits per shading component.
    uint face = pack_oct_normal(dot(ng,ng) > 1e-20 ? ng : n);
    o_surface.x = (o_surface.x & 0x00ffffffu) | ((face & 0xff00u) << 16u);
    shading = (shading & 0xfff0fff0u) | ((face >> 24u) & 15u) | ((face >> 12u) & 0xf0000u);
#endif
    o_vis = uvec2(v_vis_meta, shading);
#ifdef VELA_TINT_TARGET
    o_tint = vec4(v_tint, 1.0);
#endif
#ifdef VELA_BAKED
    o_baked = baked_word(v_baked);
#endif
}
#endif
