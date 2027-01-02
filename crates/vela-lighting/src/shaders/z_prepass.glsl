#version 450
// Depth-only Reverse-Z prepass (zero-fragment solid & minimal alpha-cutout/LOD-dither)
// plus raw-HDR edge-AA tonemap and 4x MSAA sky-coverage composite for Forward+.

#ifdef ENTRY_z_prepass_vs
#define ENTRY_depth_masked
#endif
#ifdef ENTRY_z_prepass_vs_virtual
#define ENTRY_depth_virtual
#endif
#ifdef ENTRY_z_prepass_cutout_fs
#define ENTRY_coverage_fs
#endif

#include "common.glsl"

#if defined(ENTRY_z_prepass_solid_vs) || defined(ENTRY_z_prepass_vs) || defined(ENTRY_z_prepass_vs_virtual_solid) || defined(ENTRY_z_prepass_vs_virtual) || defined(ENTRY_z_prepass_cutout_fs)
layout(std140, set = 0, binding = 0) uniform PrepassUniform {
    mat4 clip;
    vec4 eye;
    vec4 parallel;
    vec4 grad_scale;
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
#endif

#ifdef ENTRY_z_prepass_solid_vs
layout(location = 0) in vec3 in_p;
layout(location = 2) in uint in_row;

void main() {
    Instance inst = instances[instance_row(in_row)];
    vec4 p4 = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    gl_Position = prepass.clip * vec4(world, 1.0);
}
#endif

#ifdef ENTRY_z_prepass_vs
layout(location = 0) in vec3 in_p;
layout(location = 2) in uint in_row;
layout(location = 0) flat out uint v_lod;

void main() {
#ifdef VELA_MATERIALS
    v_map = map_ids[instance_row(in_row)];
    v_uv = vec2(0.0);
    if (v_map != 0u) { v_uv = uvs[gl_VertexIndex]; }
#endif
    Instance inst = instances[instance_row(in_row)];
    vec4 p4 = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    gl_Position = prepass.clip * vec4(world, 1.0);
    v_lod = lod_code(in_row, 0u);
}
#endif

#if defined(ENTRY_z_prepass_vs_virtual_solid) || defined(ENTRY_z_prepass_vs_virtual)
layout(std430, set = 2, binding = 0) readonly buffer PoolVertsBuf {
    float v_pool_verts[];
};
layout(std430, set = 2, binding = 1) readonly buffer ClusterVertsBuf {
    uint v_cluster_verts[];
};
layout(std430, set = 2, binding = 2) readonly buffer VisClustersBuf {
    uvec4 v_vis_clusters[];
};

#ifdef ENTRY_z_prepass_vs_virtual
layout(location = 0) flat out uint v_lod;
#endif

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
#ifdef ENTRY_z_prepass_vs_virtual
#include "virtual_uv.glsl"
#endif
    Instance inst = instances[instance_row(vis.x)];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    gl_Position = prepass.clip * vec4(world, 1.0);
#ifdef ENTRY_z_prepass_vs_virtual
    v_lod = lod_code(vis.x, vis.w);
#endif
}
#endif

#ifdef ENTRY_z_prepass_cutout_fs
layout(location = 0) flat in uint v_lod;

void main() {
#ifdef VELA_MATERIALS
    vec2 footprint = prepass.grad_scale.xy;
    vec2 dx = dFdx(v_uv) * footprint.x;
    vec2 dy = dFdy(v_uv) * footprint.y;
    if (v_map != 0u) {
        SurfaceMaps mat = materials[v_map];
        uint mode = mat.layers.x >> 30u;
        if (mode >= 2u) {
            discard;
        }
        if (mode == 1u) {
            float opacity = coverage_alpha(mat, base_sample(mat.layers.x, mat_wrap(mat), dx, dy).a);
            if (opacity < 0.0) {
                discard;
            }
        }
    }
#endif
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
}
#endif

#ifdef ENTRY_fp_tonemap_vs
void main() {
    uint vid = uint(gl_VertexIndex);
    float x = float(int(vid & 1u) * 4 - 1);
    float y = float(int((vid >> 1u) & 1u) * 4 - 1);
    gl_Position = vec4(x, y, 0.0, 1.0);
}
#endif

#if defined(ENTRY_fp_tonemap_fs) || defined(ENTRY_fp_msaa_composite_fs)
layout(std140, set = 0, binding = 1) uniform ResolveUniform {
    float exposure;
    uint debug_view;
    uint stage_mask;
    uint edge_aa;
} r;

layout(set = 0, binding = 2) uniform texture2D fp_hdr_tex;
layout(location = 0) out vec4 o_color;
#endif

#ifdef ENTRY_fp_tonemap_fs
vec3 fp_display(ivec2 px, ivec2 max_px) {
    vec4 s = texelFetch(fp_hdr_tex, clamp(px, ivec2(0), max_px), 0);
    return (s.a > 0.5) ? tonemap(s.rgb * r.exposure) : s.rgb;
}

vec3 fp_sample_bilinear(vec2 pos, ivec2 max_px) {
    vec2 p = pos - vec2(0.5);
    ivec2 p0 = ivec2(floor(p));
    vec2 f = p - vec2(p0);
    vec3 c00 = fp_display(p0, max_px);
    vec3 c10 = fp_display(p0 + ivec2(1, 0), max_px);
    vec3 c01 = fp_display(p0 + ivec2(0, 1), max_px);
    vec3 c11 = fp_display(p0 + ivec2(1, 1), max_px);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

float fp_brightness(vec3 c) {
    return sqrt(max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 0.0));
}

vec3 fp_edge_filter(ivec2 px, ivec2 max_px) {
    vec3 c = fp_display(px, max_px);
    vec3 n = fp_display(px + ivec2(0, -1), max_px);
    vec3 s = fp_display(px + ivec2(0, 1), max_px);
    vec3 e = fp_display(px + ivec2(1, 0), max_px);
    vec3 w = fp_display(px + ivec2(-1, 0), max_px);
    float l = fp_brightness(c);
    vec4 ring = vec4(fp_brightness(n), fp_brightness(s), fp_brightness(e), fp_brightness(w));
    float lo = min(l, min(min(ring.x, ring.y), min(ring.z, ring.w)));
    float hi = max(l, max(max(ring.x, ring.y), max(ring.z, ring.w)));
    float span = hi - lo;
    if (span < max(0.023, hi * 0.085)) {
        return c;
    }
    vec2 dir = vec2(ring.x - ring.y, ring.z - ring.w);
    vec2 step_px = dir * inversesqrt(dot(dir, dir) + 0.0001) * 0.73;
    vec2 center = vec2(px) + vec2(0.5);
    vec3 edge = 0.5 * (
        fp_sample_bilinear(center + step_px, max_px) +
        fp_sample_bilinear(center - step_px, max_px)
    );
    float deviation = abs(dot(ring, vec4(0.25)) - l) / span;
    float blend = smoothstep(0.12, 0.82, deviation);
    vec3 filtered = mix(edge, 0.25 * (n + s + e + w), blend);
    return mix(c, filtered, 0.51 * smoothstep(0.023, 0.13, span));
}

void main() {
    ivec2 max_px = max(textureSize(fp_hdr_tex, 0) - ivec2(1), ivec2(0));
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec3 color = ((r.edge_aa & 1u) != 0u) ? fp_edge_filter(px, max_px) : fp_display(px, max_px);
    o_color = vec4(color, 1.0);
}
#endif

#ifdef ENTRY_fp_msaa_depth_fs
layout(set = 0, binding = 3) uniform texture2DMS fp_msaa_depth;

float fp_depth_at(int x, int y) { return texelFetch(fp_msaa_depth, ivec2(x, y), 0).r; }

// As `depth_pyramid.glsl`: the last texels of an odd size cover three.
void main() {
    ivec2 last = textureSize(fp_msaa_depth) - ivec2(1);
    ivec2 a = ivec2(gl_FragCoord.xy) * 2;
    ivec2 b = min(a + ivec2(1), last);
    float far = min(min(fp_depth_at(a.x, a.y), fp_depth_at(b.x, a.y)),
                    min(fp_depth_at(a.x, b.y), fp_depth_at(b.x, b.y)));
    ivec2 c = ivec2(a.x + 2 == last.x ? last.x : a.x, a.y + 2 == last.y ? last.y : a.y);
    if (c.x != a.x || c.y != a.y) {
        far = min(far, min(fp_depth_at(c.x, a.y), fp_depth_at(c.x, b.y)));
        far = min(far, min(fp_depth_at(a.x, c.y), fp_depth_at(b.x, c.y)));
        far = min(far, fp_depth_at(c.x, c.y));
    }
    gl_FragDepth = far;
}
#endif

#ifdef ENTRY_fp_msaa_composite_fs
void main() {
    vec4 s = texelFetch(fp_hdr_tex, ivec2(gl_FragCoord.xy), 0);
    if (s.a <= 1e-4) {
        discard;
    }
    vec3 geom = tonemap((s.rgb / s.a) * r.exposure);
    o_color = vec4(geom, clamp(s.a, 0.0, 1.0));
}
#endif
