#version 450
// Stage 2 GPU-driven cluster frustum & two-phase Hi-Z occlusion culling with
// zero-inverse local-space frustum planes, 1-RCP algebraic Mara-McGuire sphere Hi-Z,
// O(1) findMSB mip selection, and compact Pass-1 reject queues.

#include "common.glsl"
#include "dispatch.glsl"

layout(std140, set = 0, binding = 0) uniform ClusterCullParams {
    mat4 clip;
    mat4 hiz_clip;
    mat4 hiz_view;
    vec4 planes[6];
    // (eye_or_dir.xyz, lod_scale) of the current camera.
    vec4 eye_lod;
    // (p00, p11, p22, p32) of the Hi-Z camera projection matrix.
    vec4 hiz_proj_info;
    // (hiz_near, hiz_is_ortho, cam_near, cam_is_ortho).
    vec4 hiz_near_ortho;
    // (width, height, mip_levels, 0) of the Hi-Z source depth.
    vec4 hiz_size;
    // (total_clusters, job_count, flags, max_vis_clusters)
    // flags: bit 0 = is_late, bit 1 = test_hiz, bit 2 = record_stats, bit 3 = prev_valid
    uvec4 state;
} params;

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

struct GpuClusterMeta {
    vec4 center_radius;
    uint half_xy_f16;
    uint half_z_tris_flags;
    uint vert_offset;
    uint tri_offset;
    uint cone;
    float self_error;
    float parent_error;
    uint group_id;
};

layout(std430, set = 0, binding = 1) readonly buffer InstancesBuf {
    Instance instances[];
};
layout(std430, set = 0, binding = 2) readonly buffer ClusterMetaBuf {
    GpuClusterMeta cluster_meta[];
};
// Each job: (packed_row, cluster_offset | drop_positive << 28 | cutout << 30 | drop_negative << 31,
// cluster_count, prefix_end). The drops name the winding `cluster_compact.glsl` leaves out.
layout(std430, set = 0, binding = 3) readonly buffer JobsBuf {
    uvec4 jobs[];
};
// Visible clusters: (packed row, vertex offset, triangle offset | drops | cutout << 29, packed counts).
// Bit 30 of a triangle offset tells that a DAG page has UVs.
layout(std430, set = 0, binding = 4) buffer VisClustersBuf {
    uvec4 vis_clusters[];
};
// Compact queue of Pass-0 HZB-occluded global cluster IDs for Pass 1.
layout(std430, set = 0, binding = 5) buffer RejectClustersBuf {
    uint reject_clusters[];
};
// Unified Early+Late control block of 64 u32:
//   [0..2]   early compact_dispatch (offset 0)
//   [4..6]   reject cull_late_dispatch (offset 16)
//   [8..12]  early DrawIndexedIndirectArgs (offset 32)
//   [14]     early_vis_count
//   [15]     reject_count
//   [16..18] late compact_dispatch (offset 64)
//   [20..24] late DrawIndexedIndirectArgs (offset 80)
//   [26]     late_vis_count
//   [48..52] early DrawIndexedIndirectArgs of the clusters with cutouts (offset 192)
//   [56..60] late DrawIndexedIndirectArgs of the clusters with cutouts (offset 224)
layout(std430, set = 0, binding = 6) buffer CtrlBuf {
    uint ctrl[];
};
// Shared occlusion stats: [early_drawn, late_drawn, candidates, 0].
layout(std430, set = 0, binding = 7) buffer StatsCountsBuf {
    uint stats_counts[];
};
layout(set = 0, binding = 8) uniform texture2D pyramid;
// Indirect arguments of the dispatches that follow, in the layout of `ctrl`.
// Only the single-thread `prepare_*` entries write them, through a bind group
// of their own: the next stage then reads this buffer as its indirect source
// in the same pass, where the block it updates itself cannot serve.
layout(std430, set = 0, binding = 9) buffer DispatchBuf {
    uint dispatch_args[];
};

uint find_job(uint global_idx, uint job_count) {
    if (job_count <= 1u) {
        return 0u;
    }
    uint lo = 0u;
    uint hi = job_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (global_idx < jobs[mid].w) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

// Exact zero-inverse local-space frustum test: n_L = M^T n_W, d_L = t . n_W + d_W.
bool cluster_in_frustum_local(Instance inst, vec3 center, vec3 half_ext) {
    vec3 col_x = vec3(inst.a.x, inst.b.x, inst.c.x);
    vec3 col_y = vec3(inst.a.y, inst.b.y, inst.c.y);
    vec3 col_z = vec3(inst.a.z, inst.b.z, inst.c.z);
    vec3 t = vec3(inst.a.w, inst.b.w, inst.c.w);
    for (uint k = 0u; k < 6u; k = k + 1u) {
        vec4 p = params.planes[k];
        vec3 n = p.xyz;
        vec3 nl = vec3(dot(col_x, n), dot(col_y, n), dot(col_z, n));
        float dl = dot(t, n) + p.w;
        float dist = dot(nl, center) + dl + dot(abs(nl), half_ext);
        if (dist < 0.0) {
            return false;
        }
    }
    return true;
}

// Conservative 1-RCP Mara-McGuire sphere Hi-Z test with O(1) findMSB mip selection.
bool hidden_sphere_hiz(vec3 world_center, float r_world) {
    vec3 c_view = (params.hiz_view * vec4(world_center, 1.0)).xyz;
    float cz = -c_view.z;
    float z_near = params.hiz_near_ortho.x;
    bool is_ortho = params.hiz_near_ortho.y > 0.5;
    float p00 = params.hiz_proj_info.x;
    float p11 = params.hiz_proj_info.y;
    float p22 = params.hiz_proj_info.z;
    float p32 = params.hiz_proj_info.w;

    vec2 lo;
    vec2 hi;
    float nearest;
    if (is_ortho) {
        lo = (c_view.xy - vec2(r_world)) * vec2(p00, p11);
        hi = (c_view.xy + vec2(r_world)) * vec2(p00, p11);
        nearest = min(1.0, (-(cz - r_world)) * p22 + p32 + 2e-5);
    } else {
        if (cz <= r_world + z_near + 1e-3) {
            return false;
        }
        float czr2 = fma(cz, cz, -r_world * r_world);
        if (czr2 <= 1e-6) {
            return false;
        }
        float inv_d = 1.0 / czr2;
        float vx = sqrt(max(fma(c_view.x, c_view.x, czr2), 0.0));
        float vy = sqrt(max(fma(c_view.y, c_view.y, czr2), 0.0));
        vec2 mid = c_view.xy * (cz * inv_d);
        vec2 half_m = vec2(vx, vy) * (r_world * inv_d);
        float eps = 2e-5;
        vec2 half_safe = fma(half_m, vec2(1.0 + eps), abs(mid) * eps);
        lo = (mid - half_safe) * vec2(p00, p11);
        hi = (mid + half_safe) * vec2(p00, p11);
        nearest = min(1.0, (p32 * (cz + r_world) * inv_d) * (1.0 + eps) - p22 + 2e-5);
    }

    vec2 size = params.hiz_size.xy;
    vec2 first = (vec2(lo.x, -hi.y) * 0.5 + 0.5) * size;
    vec2 last = (vec2(hi.x, -lo.y) * 0.5 + 0.5) * size;
    if (any(lessThan(last, vec2(0.0))) || any(greaterThanEqual(first, size))) {
        return false;
    }
    uvec2 p0 = uvec2(clamp(floor(first), vec2(0.0), size - 1.0));
    uvec2 p1 = uvec2(clamp(floor(last), vec2(0.0), size - 1.0));
    uint levels = max(uint(params.hiz_size.z), 1u);
    uint span = max(p1.x - p0.x, p1.y - p0.y);
    uint level = (span > 1u) ? min(uint(findMSB(span)), levels - 1u) : 0u;
    if (level > 0u && all(lessThanEqual((p1 >> uvec2(level)) - (p0 >> uvec2(level)), uvec2(1u)))) {
        level = level - 1u;
    }
    if (
        level + 1u < levels
        && any(greaterThan((p1 >> uvec2(level + 1u)) - (p0 >> uvec2(level + 1u)), uvec2(1u)))
    ) {
        level = level + 1u;
    }
    int ilevel = int(level);
    // Not `textureSize`: Mesa's llvmpipe before 25.3 gives every invocation the size of one level.
    uvec2 edge = max(uvec2(size) >> uvec2(level + 1u), uvec2(1u)) - uvec2(1u);
    ivec2 t0 = ivec2(min(p0 >> uvec2(level + 1u), edge));
    ivec2 t1 = ivec2(min(p1 >> uvec2(level + 1u), edge));
    float farthest = min(
        min(
            texelFetch(pyramid, t0, ilevel).r,
            texelFetch(pyramid, ivec2(t1.x, t0.y), ilevel).r
        ),
        min(
            texelFetch(pyramid, ivec2(t0.x, t1.y), ilevel).r,
            texelFetch(pyramid, t1, ilevel).r
        )
    );
    return nearest < farthest;
}

// Exact local-space conservative single-sided normal-cone backface test (0 divisions, 0 sqrt).
bool is_backface_cone(
    Instance inst,
    vec3 world_center,
    float local_radius,
    uint cone_packed
) {
    uint raw_cut = (cone_packed >> 24u) & 0xFFu;
    if (raw_cut == 127u) {
        return false;
    }
    vec4 u = unpackSnorm4x8(cone_packed);
    float cutoff = u.w;
    if (cutoff >= 0.99) {
        return false;
    }
    float al2 = dot(u.xyz, u.xyz);
    if (al2 <= 1e-8) {
        return false;
    }
    vec3 axis_l = u.xyz * inversesqrt(al2);
    vec3 cx = cross(inst.b.xyz, inst.c.xyz);
    vec3 cy = cross(inst.c.xyz, inst.a.xyz);
    vec3 cz = cross(inst.a.xyz, inst.b.xyz);
    float det = dot(cx, inst.a.xyz);
    float abs_det = abs(det);
    if (abs_det <= 1e-12) {
        return false;
    }
    if (params.hiz_near_ortho.w > 0.5) {
        vec3 adj_d = cx * params.eye_lod.x + cy * params.eye_lod.y + cz * params.eye_lod.z;
        float d2 = dot(adj_d, adj_d);
        if (d2 <= 1e-16) {
            return false;
        }
        float proj = dot(adj_d, axis_l);
        if (det < 0.0) {
            proj = -proj;
        }
        return proj > 0.0 && (proj * proj) >= (cutoff * cutoff) * d2;
    }
    vec3 v_w = world_center - params.eye_lod.xyz;
    vec3 adj_v = cx * v_w.x + cy * v_w.y + cz * v_w.z;
    float p = dot(adj_v, axis_l);
    if (det < 0.0) {
        p = -p;
    }
    float proj = p - local_radius * abs_det;
    if (proj <= 0.0) {
        return false;
    }
    float v2 = dot(adj_v, adj_v);
    return (proj * proj) >= (cutoff * cutoff) * v2;
}

vec4 world_sphere_of_cluster(Instance inst, GpuClusterMeta cmeta) {
    vec4 c4 = vec4(cmeta.center_radius.xyz, 1.0);
    vec3 wc = vec3(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
    vec3 col_x = vec3(inst.a.x, inst.b.x, inst.c.x);
    vec3 col_y = vec3(inst.a.y, inst.b.y, inst.c.y);
    vec3 col_z = vec3(inst.a.z, inst.b.z, inst.c.z);
    float xx = dot(col_x, col_x);
    float yy = dot(col_y, col_y);
    float zz = dot(col_z, col_z);
    float xy = abs(dot(col_x, col_y));
    float xz = abs(dot(col_x, col_z));
    float yz = abs(dot(col_y, col_z));
    float stretch = sqrt(min(max(max(xx + xy + xz, xy + yy + yz), xz + yz + zz), xx + yy + zz));
    return vec4(wc, cmeta.center_radius.w * stretch);
}

#ifdef ENTRY_reset_cull
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    for (uint i = 0u; i < 64u; i = i + 1u) {
        ctrl[i] = 0u;
    }
    ctrl[1] = 1u;
    ctrl[2] = 1u;
    ctrl[5] = 1u;
    ctrl[6] = 1u;
    ctrl[9] = 1u;
    ctrl[17] = 1u;
    ctrl[18] = 1u;
    ctrl[21] = 1u;
    ctrl[29] = 1u;
    ctrl[30] = 1u;
    ctrl[33] = 1u;
    ctrl[34] = 1u;
    ctrl[41] = 1u;
    ctrl[42] = 1u;
    ctrl[45] = 1u;
    ctrl[46] = 1u;
    ctrl[49] = 1u;
    ctrl[57] = 1u;
}
#endif

#ifdef ENTRY_cull_clusters_early
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint idx = row_thread(gl_GlobalInvocationID);
    if (idx >= params.state.x) {
        return;
    }
    uint j = find_job(idx, params.state.y);
    uvec4 job = jobs[j];
    uint inst_row = job.x;
    uint prev_prefix = job.w - job.z;
    uint local_c = idx - prev_prefix;
    GpuClusterMeta cmeta = cluster_meta[(job.y & 0x0FFFFFFFu) + local_c];
    Instance inst = instances[instance_row(inst_row)];

    vec2 hxy = unpackHalf2x16(cmeta.half_xy_f16);
    float hz = unpackHalf2x16(cmeta.half_z_tris_flags & 0xFFFFu).x;
    vec3 half_ext = vec3(hxy.x, hxy.y, hz);
    if (!cluster_in_frustum_local(inst, cmeta.center_radius.xyz, half_ext)) {
        return;
    }
    // Single-sided instances (bit 31 normal, bit 28 mirrored) cull back-facing cones.
    if ((job.y & 0x90000000u) != 0u) {
        vec4 c4 = vec4(cmeta.center_radius.xyz, 1.0);
        vec3 wc = vec3(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
        if (is_backface_cone(inst, wc, cmeta.center_radius.w, cmeta.cone)) {
            return;
        }
    }

    uint flags = params.state.z;
    bool test_hiz = (flags & 2u) != 0u;
    bool record_stats = (flags & 4u) != 0u;
    bool prev_valid = (flags & 8u) != 0u;

    if (record_stats) {
        atomicAdd(stats_counts[2], 1u);
    }

    if (test_hiz && prev_valid) {
        vec4 ws = world_sphere_of_cluster(inst, cmeta);
        if (hidden_sphere_hiz(ws.xyz, ws.w)) {
            uint rslot = atomicAdd(ctrl[15], 1u);
            if (rslot < params.state.w) {
                reject_clusters[rslot] = idx;
            } else {
                // The late phase will not see it, shown or not.
                atomicAdd(ctrl[39], ((cmeta.half_z_tris_flags >> 16u) & 127u) + 1u);
            }
            return;
        }
    }

    uint vslot = atomicAdd(ctrl[14], 1u);
    if (vslot < params.state.w) {
        uint counts = cmeta.half_z_tris_flags >> 16u;
        vis_clusters[vslot] = uvec4(
            inst_row,
            cmeta.vert_offset,
            cmeta.tri_offset | (job.y & 0x90000000u) | ((job.y & 0x40000000u) >> 1u),
            counts
        );
    } else {
        atomicAdd(ctrl[39], ((cmeta.half_z_tris_flags >> 16u) & 127u) + 1u);
    }
    if (record_stats) {
        atomicAdd(stats_counts[0], 1u);
    }
}
#endif

#ifdef ENTRY_cull_clusters_late
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint r = row_thread(gl_GlobalInvocationID);
    uint rcount = min(ctrl[15], params.state.w);
    if (r >= rcount) {
        return;
    }
    uint idx = reject_clusters[r];
    uint j = find_job(idx, params.state.y);
    uvec4 job = jobs[j];
    uint inst_row = job.x;
    uint prev_prefix = job.w - job.z;
    uint local_c = idx - prev_prefix;
    GpuClusterMeta cmeta = cluster_meta[(job.y & 0x0FFFFFFFu) + local_c];
    Instance inst = instances[instance_row(inst_row)];

    vec4 ws = world_sphere_of_cluster(inst, cmeta);
    if (hidden_sphere_hiz(ws.xyz, ws.w)) {
        return;
    }

    uint vslot = atomicAdd(ctrl[26], 1u);
    if (vslot < params.state.w) {
        uint counts = cmeta.half_z_tris_flags >> 16u;
        vis_clusters[vslot] = uvec4(
            inst_row,
            cmeta.vert_offset,
            cmeta.tri_offset | (job.y & 0x90000000u) | ((job.y & 0x40000000u) >> 1u),
            counts
        );
    } else {
        atomicAdd(ctrl[39], ((cmeta.half_z_tris_flags >> 16u) & 127u) + 1u);
    }
    if ((params.state.z & 4u) != 0u) {
        atomicAdd(stats_counts[1], 1u);
    }
}
#endif

#ifdef ENTRY_prepare_early_compact
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint vis_count = min(ctrl[14], params.state.w);
    ctrl[14] = vis_count;
    uint dx = min(vis_count, 65535u);
    uint dy = (vis_count > 0u) ? ((vis_count + 65534u) / 65535u) : 1u;
    ctrl[0] = dx;
    ctrl[1] = dy;
    ctrl[2] = 1u;

    uint rcount = min(ctrl[15], params.state.w);
    ctrl[15] = rcount;
    uvec3 late_rows = dispatch_rows((rcount + 63u) / 64u);
    ctrl[4] = late_rows.x;
    ctrl[5] = late_rows.y;
    ctrl[6] = late_rows.z;
    dispatch_args[0] = dx;
    dispatch_args[1] = dy;
    dispatch_args[2] = 1u;
    dispatch_args[4] = late_rows.x;
    dispatch_args[5] = late_rows.y;
    dispatch_args[6] = late_rows.z;
}
#endif

#ifdef ENTRY_prepare_late_compact
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint vis_count = min(ctrl[26], params.state.w);
    ctrl[26] = vis_count;
    uint dx = min(vis_count, 65535u);
    uint dy = (vis_count > 0u) ? ((vis_count + 65534u) / 65535u) : 1u;
    ctrl[16] = dx;
    ctrl[17] = dy;
    ctrl[18] = 1u;
    dispatch_args[16] = dx;
    dispatch_args[17] = dy;
    dispatch_args[18] = 1u;
}
#endif
