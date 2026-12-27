#version 450
// GPU triangle-level clip, Olano-Greer 0-division homogeneous backface/zero-area,
// and 1/256-pixel sample-center small-triangle culling with cooperative shared-memory
// vertex transform caching and indexed virtual-cluster compaction.
// Dispatched via `dispatch_workgroups_indirect` (1 workgroup of 128 threads per visible cluster).
// Emits `(vis_slot << 9u) | local_v` indices so one `draw_indexed_indirect` call
// hits the GPU hardware post-transform vertex cache (~0.65 VS invocations/tri).

#include "common.glsl"

layout(std140, set = 0, binding = 0) uniform CompactParams {
    mat4 clip;
    // xy = target width/height in pixels (or shadow map texels), zw = unused
    vec4 viewport;
    // x = max_compacted_indices, y = is_late (0 = early, 1 = late),
    // z = 1: triangles that may discard fill the buffer from its end, for a draw of their own
    uvec4 limits;
} params;

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

layout(std430, set = 0, binding = 1) readonly buffer InstancesBuf {
    Instance instances[];
};
layout(std430, set = 0, binding = 2) readonly buffer PoolVertsBuf {
    float pool_verts[];
};
layout(std430, set = 0, binding = 3) readonly buffer ClusterVertsBuf {
    uint cluster_verts[];
};
layout(std430, set = 0, binding = 4) readonly buffer ClusterTrisBuf {
    uint cluster_tris[];
};
layout(std430, set = 0, binding = 5) readonly buffer VisClustersBuf {
    uvec4 vis_clusters[];
};
layout(std430, set = 0, binding = 6) buffer CompactedIndicesBuf {
    uint compacted_indices[];
};
layout(std430, set = 0, binding = 7) buffer CtrlBuf {
    uint ctrl[];
};

#ifdef ENTRY_compact_cluster_tris
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

shared vec4 wg_clip[384];
shared uint wg_bits[4];
shared uint wg_base;

vec4 load_clip_pos_q(Instance inst, uint qoff, vec3 origin, float q, uint local_v) {
    uint pv = qoff + 4u + local_v * 3u;
    uint w0 = cluster_verts[pv];
    uint w1 = cluster_verts[pv + 1u];
    float dx = float(w0 & 0x1FFFFFu);
    float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
    float dz = float((w1 >> 10u) & 0x1FFFFFu);
    vec3 vp = fma(vec3(dx, dy, dz), vec3(q), origin);
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    return params.clip * vec4(world, 1.0);
}

vec4 load_clip_pos_raw(Instance inst, uint vert_off, uint local_v) {
    vec3 vp;
    if ((vert_off & 0x40000000u) != 0u) {
        uint pv = (vert_off & 0x3FFFFFFFu) + local_v * 6u;
        vp = uintBitsToFloat(uvec3(cluster_verts[pv], cluster_verts[pv + 1u], cluster_verts[pv + 2u]));
    } else {
        uint gv = cluster_verts[vert_off + local_v] * 6u;
        vp = vec3(pool_verts[gv], pool_verts[gv + 1u], pool_verts[gv + 2u]);
    }
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    return params.clip * vec4(world, 1.0);
}

void main() {
    uvec3 wg_id = gl_WorkGroupID;
    uint tid = gl_LocalInvocationIndex;

    uint vis_count_slot = (params.limits.y != 0u) ? 26u : 14u;
    uint draw_idx_slot = (params.limits.y != 0u) ? 20u : 8u;
    bool cutout = false;
    uint vis_slot = wg_id.y * 65535u + wg_id.x;
    bool in_range = vis_slot < ctrl[vis_count_slot];
    if (tid < 4u) {
        wg_bits[tid] = 0u;
    }

    uvec4 vis = uvec4(0u);
    uint tri_count = 0u;
    uint v0 = 0u;
    uint v1 = 0u;
    uint v2 = 0u;
    bool active_tri = false;
    if (in_range) {
        vis = vis_clusters[vis_slot];
        // A material with cutouts, or an instance or cluster between two levels of detail.
        cutout = params.limits.z != 0u
            && ((vis.z & 0x20000000u) != 0u || (vis.x >> 26u) != 0u || (vis.w >> 16u) != 0u);
        if (cutout) {
            draw_idx_slot = (params.limits.y != 0u) ? 56u : 48u;
        }
        tri_count = (vis.w & 127u) + 1u;
        if (tid < tri_count) {
            active_tri = true;
            uint pt = cluster_tris[(vis.z & 0x0FFFFFFFu) + tid];
            v0 = pt & 511u;
            v1 = (pt >> 9u) & 511u;
            v2 = (pt >> 18u) & 511u;
        }
        Instance inst = instances[instance_row(vis.x)];
        bool is_quant = (vis.y & 0x80000000u) != 0u;
        uint qoff = vis.y & 0x3FFFFFFFu;
        vec3 origin = vec3(0.0);
        float q = 0.0;
        if (is_quant) {
            origin = vec3(
                uintBitsToFloat(cluster_verts[qoff]),
                uintBitsToFloat(cluster_verts[qoff + 1u]),
                uintBitsToFloat(cluster_verts[qoff + 2u])
            );
            q = uintBitsToFloat(cluster_verts[qoff + 3u]);
        }
        // Both DAG and flat meshlets are densely packed in first-use order.
        // Transform each vertex once, without rebuilding a bitset from triangles.
        uint vertex_count = (vis.w >> 7u) & 511u;
        for (uint k = tid; k < vertex_count; k = k + 128u) {
            if (is_quant) {
                wg_clip[k] = load_clip_pos_q(inst, qoff, origin, q, k);
            } else {
                wg_clip[k] = load_clip_pos_raw(inst, vis.y, k);
            }
        }
    }
    barrier();

    bool keep = false;
    if (active_tri && v0 < 384u && v1 < 384u && v2 < 384u) {
        vec4 c0 = wg_clip[v0];
        vec4 c1 = wg_clip[v1];
        vec4 c2 = wg_clip[v2];
        // Stage A: Exact 6-plane homogeneous trivial-reject (100% bit-exact with hardware clipping).
        bool out_w = (c0.w <= 0.0) && (c1.w <= 0.0) && (c2.w <= 0.0);
        bool out_l = (c0.x < -c0.w) && (c1.x < -c1.w) && (c2.x < -c2.w);
        bool out_r = (c0.x > c0.w) && (c1.x > c1.w) && (c2.x > c2.w);
        bool out_b = (c0.y < -c0.w) && (c1.y < -c1.w) && (c2.y < -c2.w);
        bool out_t = (c0.y > c0.w) && (c1.y > c1.w) && (c2.y > c2.w);
        bool out_f = (c0.z < 0.0) && (c1.z < 0.0) && (c2.z < 0.0);
        bool out_n = (c0.z > c0.w) && (c1.z > c1.w) && (c2.z > c2.w);
        keep = !(out_w || out_l || out_r || out_b || out_t || out_f || out_n);

        // Stage B: Olano & Greer (1997) 0-division homogeneous 3x3 determinant backface & zero-area cull.
        // In +X right, +Y up clip space with w > 0, CCW front-facing triangles have det > 0,
        // unless the instance is mirrored. The record names the sign to drop: bit 31 the
        // negative one, bit 28 the positive one, none for a double-sided mesh.
        if (keep && c0.w > 0.0 && c1.w > 0.0 && c2.w > 0.0) {
            float det = c0.x * (c1.y * c2.w - c2.y * c1.w)
                - c0.y * (c1.x * c2.w - c2.x * c1.w)
                + c0.w * (c1.x * c2.y - c2.x * c1.y);
            uint dropped = (det < 0.0) ? 0x80000000u : 0x10000000u;
            if (det == 0.0 || (vis.z & dropped) != 0u) {
                keep = false;
            }
        }

        // Stage C: Conservative +/- 1/256-pixel sample-center small-triangle cull (16.8 fixed-point guard).
        if (keep && c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6 && params.viewport.x > 0.0) {
            float iw0 = 1.0 / c0.w;
            float iw1 = 1.0 / c1.w;
            float iw2 = 1.0 / c2.w;
            vec2 n0 = c0.xy * iw0;
            vec2 n1 = c1.xy * iw1;
            vec2 n2 = c2.xy * iw2;
            vec2 vp = params.viewport.xy;
            vec2 p0 = (vec2(n0.x, -n0.y) * 0.5 + 0.5) * vp;
            vec2 p1 = (vec2(n1.x, -n1.y) * 0.5 + 0.5) * vp;
            vec2 p2 = (vec2(n2.x, -n2.y) * 0.5 + 0.5) * vp;
            vec2 bmin = min(p0, min(p1, p2));
            vec2 bmax = max(p0, max(p1, p2));
            if (
                ceil(bmin.x - 0.50390625) > floor(bmax.x - 0.49609375)
                || ceil(bmin.y - 0.50390625) > floor(bmax.y - 0.49609375)
            ) {
                keep = false;
            }
        }

        if (keep) {
            atomicOr(wg_bits[tid >> 5u], 1u << (tid & 31u));
        }
    }
    barrier();

    uint w0 = wg_bits[0];
    uint w1 = wg_bits[1];
    uint w2 = wg_bits[2];
    uint w3 = wg_bits[3];
    uint c0 = uint(bitCount(w0));
    uint c1 = uint(bitCount(w1));
    uint c2 = uint(bitCount(w2));
    uint total = c0 + c1 + c2 + uint(bitCount(w3));

    if (tid == 0u && in_range && total > 0u) {
        wg_base = atomicAdd(ctrl[draw_idx_slot], total * 3u);
    }
    barrier();

    if (keep) {
        uint word_idx = tid >> 5u;
        uint lane = tid & 31u;
        uint lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        uint w_cur = (word_idx >= 2u)
            ? ((word_idx == 3u) ? w3 : w2)
            : ((word_idx == 1u) ? w1 : w0);
        uint prior = (word_idx >= 2u)
            ? ((word_idx == 3u) ? (c0 + c1 + c2) : (c0 + c1))
            : ((word_idx == 1u) ? c0 : 0u);
        uint local_idx = prior + uint(bitCount(w_cur & lower_mask));
        uint dst = wg_base + local_idx * 3u;
        uint capacity = (params.limits.x / 3u) * 3u;
        if (dst + 2u < capacity) {
            if (cutout) {
                dst = capacity - 3u - dst;
            }
            uint base = vis_slot << 9u;
            compacted_indices[dst] = base | v0;
            compacted_indices[dst + 1u] = base | v1;
            compacted_indices[dst + 2u] = base | v2;
        }
    }
}
#endif

#ifdef ENTRY_clamp_compact_args
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint draw_idx_slot = (params.limits.y != 0u) ? 20u : 8u;
    uint max_idx = (params.limits.x / 3u) * 3u;
    if (params.limits.z == 0u) {
        uint wanted = atomicMin(ctrl[draw_idx_slot], max_idx);
        atomicAdd(ctrl[39], (max(wanted, max_idx) - max_idx) / 3u);
        return;
    }
    // Both kinds share the buffer from its two ends. Where they met, neither is whole.
    uint cut_idx_slot = (params.limits.y != 0u) ? 56u : 48u;
    uint solid_wanted = atomicAdd(ctrl[draw_idx_slot], 0u);
    uint cut_wanted = atomicAdd(ctrl[cut_idx_slot], 0u);
    uint solid = min(solid_wanted, max_idx);
    uint cut = min(cut_wanted, max_idx);
    uint solid_drawn = min(solid, max_idx - cut);
    atomicExchange(ctrl[draw_idx_slot], solid_drawn);
    cut = min(cut, max_idx - solid);
    atomicAdd(ctrl[39], (solid_wanted - solid_drawn + cut_wanted - cut) / 3u);
    atomicExchange(ctrl[cut_idx_slot], cut);
    atomicExchange(ctrl[cut_idx_slot + 2u], max_idx - cut);
}
#endif
