#version 450
// Depth-only outside transition bands. Blended casters use the same
// complementary mesh and DAG ranks as the visibility prepass.

#include "common.glsl"

layout(std140, set = 0, binding = 0) uniform ShadowView {
    mat4 clip;
    uvec4 origin;
} shadow_view;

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

#ifdef ENTRY_depth
layout(location = 0) in vec3 in_p;
layout(location = 2) in uint in_row;

void main() {
    Instance inst = instances[in_row];
    vec4 p = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
    gl_Position = shadow_view.clip * vec4(world, 1.0);
}
#endif

#ifdef ENTRY_depth_masked
layout(location = 0) in vec3 in_p;
layout(location = 2) in uint in_row;
layout(location = 0) flat out uint v_coverage;

void main() {
#ifdef VELA_MATERIALS
    v_map = map_ids[instance_row(in_row)];
    v_uv = vec2(0.0);
    if (v_map != 0u) { v_uv = uvs[gl_VertexIndex]; }
#endif
    Instance inst = instances[instance_row(in_row)];
    vec4 p = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
    gl_Position = shadow_view.clip * vec4(world, 1.0);
    v_coverage = lod_code(in_row, 0u);
}
#endif

#ifdef ENTRY_coverage_fs
layout(location = 0) flat in uint v_coverage;

void main() {
#ifdef VELA_MATERIALS
    SurfaceMaps mat = materials[v_map];
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    if ((mat.layers.x >> 30u) >= 2u) { discard; }
    if ((mat.layers.x >> 30u) == 1u) {
        float opacity = coverage_alpha(mat, base_sample(mat.layers.x, mat_wrap(mat), dx, dy).a);
    }
#endif
    // Undo page and texel snapping so a cache recenter never reshuffles
    // the mask over stationary leaves. Keep the hash input small and exact.
    uvec2 grid = (uvec2(gl_FragCoord.xy) + shadow_view.origin.xy) & uvec2(255u);
    if (!lod_visible(vec2(grid) + vec2(0.5), v_coverage)) {
        discard;
    }
}
#endif

#ifdef ENTRY_depth_virtual
layout(std430, set = 2, binding = 0) readonly buffer PoolVertsBuf {
    float v_pool_verts[];
};
layout(std430, set = 2, binding = 1) readonly buffer ClusterVertsBuf {
    uint v_cluster_verts[];
};
layout(std430, set = 2, binding = 2) readonly buffer VisClustersBuf {
    uvec4 v_vis_clusters[];
};

layout(location = 0) flat out uint v_coverage;

void main() {
    uint vid = uint(gl_VertexIndex);
    uvec4 vis = v_vis_clusters[vid >> 9u];
    uint local_v = vid & 511u;
    vec3 vp;
    if ((vis.y & 0x80000000u) != 0u) {
        uint qoff = vis.y & 0x3FFFFFFFu;
        float ox = uintBitsToFloat(v_cluster_verts[qoff]);
        float oy = uintBitsToFloat(v_cluster_verts[qoff + 1u]);
        float oz = uintBitsToFloat(v_cluster_verts[qoff + 2u]);
        float q = uintBitsToFloat(v_cluster_verts[qoff + 3u]);
        uint pv = qoff + 4u + local_v * 3u;
        uint w0 = v_cluster_verts[pv];
        uint w1 = v_cluster_verts[pv + 1u];
        float dx = float(w0 & 0x1FFFFFu);
        float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        float dz = float((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3(dx, dy, dz), vec3(q), vec3(ox, oy, oz));
    } else if ((vis.y & 0x40000000u) != 0u) {
        uint pv = (vis.y & 0x3FFFFFFFu) + local_v * 6u;
        vp = uintBitsToFloat(uvec3(v_cluster_verts[pv], v_cluster_verts[pv + 1u], v_cluster_verts[pv + 2u]));
    } else {
        uint gv = v_cluster_verts[vis.y + local_v] * 6u;
        vp = vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
    }
#include "virtual_uv.glsl"
    Instance inst = instances[instance_row(vis.x)];
    vec4 p = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
    gl_Position = shadow_view.clip * vec4(world, 1.0);
    v_coverage = lod_code(vis.x, vis.w);
}
#endif
