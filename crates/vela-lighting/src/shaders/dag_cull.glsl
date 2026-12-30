#version 450
// Stage 3 & Stage 4 GPU-driven watertight cluster DAG traversal, 1-cluster low-detail
// root shortcut, 64-group macro-BVH tile culling, division-free monotone screen-space
// error cuts, 32-bit `atomicMax` streaming residency with crack-free coarse fallback,
// single-sided normal-cone backface culling, and two-phase 1-RCP Mara-McGuire Hi-Z.

#include "common.glsl"
#include "dispatch.glsl"

layout(std140, set = 0, binding = 0) uniform DagCullParams {
    mat4 clip;
    mat4 hiz_clip;
    mat4 hiz_view;
    vec4 planes[6];
    // xyz = camera world eye (or ortho view dir), w = lod_scale (px / world_unit or 1 / texel_err).
    vec4 eye_lod;
    // (p00, p11, p22, p32) of the Hi-Z camera projection matrix.
    vec4 hiz_proj_info;
    // (z_near, is_ortho_hiz, z_near_lod, is_ortho_lod)
    vec4 hiz_near_ortho;
    // (width, height, mip_levels, 0) of the Hi-Z source depth.
    vec4 hiz_size;
    // (total_tiles, job_count, flags, max_vis_clusters)
    // flags: bit 0 = is_late, bit 1 = test_hiz, bit 2 = record_stats, bit 3 = prev_valid
    uvec4 state;
    // (feedback word offset, max_cand_groups, max_reject_clusters, reject_offset)
    uvec4 stream_info;
    // (reject_tile_offset, max_reject_tiles, fade_width_bits, frame_counter)
    uvec4 tile_reject_info;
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

// Strictly 8 storage buffers (bindings 1..=8) to satisfy the WebGPU default limit.
layout(std430, set = 0, binding = 1) readonly buffer InstancesBuf {
    Instance instances[];
};
// Unified DAG hierarchy stream: `GpuDagTile` (4 uvec4) + `GpuDagGroup` (2 uvec4).
layout(std430, set = 0, binding = 2) readonly buffer DagHierarchyBuf {
    uvec4 dag_hierarchy[];
};
layout(std430, set = 0, binding = 3) readonly buffer ClusterMetaBuf {
    GpuClusterMeta cluster_meta[];
};
// 2 uvec4 per DAG instance job:
//   jobs[2*j]     = (instance_row, tile_offset_vec4, tile_count, tile_prefix_end)
//   jobs[2*j + 1] = (group_offset_vec4, residency_offset, group_count, flags:
//                    bit 1 = cutout, bit 28 / 31 = drop triangles of positive / negative winding)
layout(std430, set = 0, binding = 4) readonly buffer JobsBuf {
    uvec4 jobs[];
};
// Persistent residency (bit 31 resident, bits 1..30 cluster offset) followed
// by independent transient feedback, cleared after each async copy.
layout(std430, set = 0, binding = 5) buffer GroupResidencyBuf {
    uint group_residency[];
};
layout(std430, set = 0, binding = 6) buffer VisClustersBuf {
    uvec4 vis_clusters[];
};
// Dual/Triple work queue (all in one storage buffer to stay <= 8 storage bindings):
//   [0 .. max_cand_groups)                       = Pass-0 / Pass-1 candidate `(job_idx, local_gid)`
//   [reject_offset .. +max_reject_clusters)      = Pass-0 Hi-Z rejected `(cluster_pool_idx | cutout<<30 | ds<<31, inst_row)`
//   [reject_tile_offset .. +max_reject_tiles)    = Pass-0 Hi-Z rejected `(job_idx, local_tile)`
layout(std430, set = 0, binding = 7) buffer WorkQueuesBuf {
    uvec2 work_queues[];
};
// Unified 48-u32 Early+Late+DAG control & stats block (192 bytes):
//   [0..2]   early compact_dispatch (offset 0)
//   [4..6]   flat reject cull_late_dispatch (offset 16)
//   [8..12]  early DrawIndexedIndirectArgs (offset 32)
//   [14]     early_vis_count
//   [15]     flat_reject_count
//   [16..18] late compact_dispatch (offset 64)
//   [20..24] late DrawIndexedIndirectArgs (offset 80)
//   [26]     late_vis_count
//   [27]     dag_cand_group_count
//   [28..30] cut_and_cull_dag_groups dispatch (offset 112)
//   [31]     dag_reject_count
//   [32..34] cull_dag_late dispatch (offset 128)
//   [35]     dag_tile_reject_count
//   [36..38] dag stats: [early_drawn, late_drawn, candidates] (offset 144)
//   [39]     triangles that found no room, of both phases
//   [40..42] cull_dag_tiles_late dispatch (offset 160)
//   [43]     dag_late_cand_group_count
//   [44..46] cut_and_cull_dag_groups_late dispatch (offset 176)
layout(std430, set = 0, binding = 8) buffer CtrlBuf {
    uint ctrl[];
};
layout(set = 0, binding = 9) uniform texture2D pyramid;
// Indirect arguments of the dispatches that follow, in the layout of `ctrl`.
// Only the single-thread `prepare_*` entries write them, through a bind group
// of their own: the next stage then reads this buffer as its indirect source
// in the same pass, where the block it updates itself cannot serve.
layout(std430, set = 0, binding = 10) buffer DispatchBuf {
    uint dispatch_args[];
};

uint find_dag_job(uint global_tile, uint job_count) {
    if (job_count <= 1u) {
        return 0u;
    }
    uint lo = 0u;
    uint hi = job_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (global_tile < jobs[mid * 2u].w) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

float instance_stretch(Instance inst) {
    vec3 col_x = vec3(inst.a.x, inst.b.x, inst.c.x);
    vec3 col_y = vec3(inst.a.y, inst.b.y, inst.c.y);
    vec3 col_z = vec3(inst.a.z, inst.b.z, inst.c.z);
    float xx = dot(col_x, col_x);
    float yy = dot(col_y, col_y);
    float zz = dot(col_z, col_z);
    float xy = abs(dot(col_x, col_y));
    float xz = abs(dot(col_x, col_z));
    float yz = abs(dot(col_y, col_z));
    return sqrt(min(max(max(xx + xy + xz, xy + yy + yz), xz + yz + zz), xx + yy + zz));
}

vec3 transform_point(Instance inst, vec3 p) {
    vec4 p4 = vec4(p, 1.0);
    return vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
}

bool box_in_frustum_local(Instance inst, vec3 center, vec3 half_ext) {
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

// Division-free & sqrt-free strictly monotone group refinement test (perspective & ortho).
bool group_refines(Instance inst, float stretch, vec4 local_sphere, float obj_error) {
    if (obj_error >= 1e29) {
        return true;
    }
    if (obj_error <= 0.0) {
        return false;
    }
    float scaled_err = obj_error * stretch * params.eye_lod.w;
    if (params.hiz_near_ortho.w > 0.5) {
        return scaled_err > 1.0;
    }
    float z_near = params.hiz_near_ortho.z;
    if (scaled_err <= z_near) {
        return false;
    }
    vec3 wc = transform_point(inst, local_sphere.xyz);
    float wr = local_sphere.w * stretch;
    vec3 diff = wc - params.eye_lod.xyz;
    float d2 = dot(diff, diff);
    float limit = scaled_err + wr;
    return d2 < limit * limit;
}

// A group takes the lowest N of 255 pixel ranks from its parent. A
// cluster owns [generating_group_rank, storage_group_rank), so adjacent
// cuts partition the image even when several levels overlap. The same
// function is evaluated on both sides of each group boundary.
uint group_rank(Instance inst, float stretch, vec4 sphere, float error, uint admitted) {
    float width = uintBitsToFloat(params.tile_reject_info.z);
    // CPU scales demand (including root and tile rejection) by 1 + 2w,
    // so the end of this interval is the requested projected-error limit.
    if (!group_refines(inst, stretch, sphere, error)) {
        return 0u;
    }
    if (width == 0.0) {
        return 255u;
    }
    uint rank = 255u;
    float full = 1.0 + 2.0 * width;
    if (!group_refines(inst, stretch, sphere, error / full)) {
        float d = 1.0;
        if (params.hiz_near_ortho.w < 0.5) {
            vec3 center = transform_point(inst, sphere.xyz);
            d = max(params.hiz_near_ortho.z, distance(center, params.eye_lod.xyz) - sphere.w * stretch);
        }
        float scaled = error * stretch * params.eye_lod.w;
        rank = uint(round(255.0 * smoothstep(1.0, full, scaled / d)));
    }
    // Only budgeted non-root pages have timestamps. Admission is top-down,
    // so no child can take coverage before its parents have gained it.
    uint age = params.tile_reject_info.w - admitted;
    // Same horizon as streaming::ADMISSION_FRAMES for shadow cache validity.
    if (admitted != 0u && age < 8u) {
        rank = min(rank, uint(round(255.0 * smoothstep(0.0, 8.0, float(age + 1u)))));
    }
    return rank;
}

// Exact local-space conservative single-sided normal-cone backface test (0 divisions, 0 sqrt).
// Handles perspective `+ radius` and arbitrary non-uniform scale / shear via adjugate columns.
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
    // Adjugate columns: `adj(A) * w = cx * w.x + cy * w.y + cz * w.z = det(A) * A^{-1} * w`.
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

// Compare visible and missing pages on the same projected error scale.
void request_group_stream(uint res_idx, Instance inst, float stretch, vec4 sphere, float error) {
    if (params.stream_info.x == 0u) {
        return;
    }
    float excess = error * stretch * params.eye_lod.w;
    if (params.hiz_near_ortho.w < 0.5) {
        vec3 center = transform_point(inst, sphere.xyz);
        float nearest = distance(center, params.eye_lod.xyz) - sphere.w * stretch;
        excess /= max(nearest, max(params.hiz_near_ortho.z, 1e-5));
    }
    // Camera views (state.z bit 4) occupy the upper priority band (bit 15 = 1)
    // so shadow views cannot displace visible camera detail under tight budgets.
    uint band = (params.state.z & 16u) << 11u;
    uint prio = band | uint(clamp(excess * 32.0, 1.0, 32767.0));
    uint word = params.stream_info.x + res_idx;
    if (group_residency[word] < prio) {
        atomicMax(group_residency[word], prio);
    }
}

// Triangles that the cut takes from a group, in view or not and without the overlap of a fade.
// Only for a group that no pass will see.
uint cut_triangles(uvec4 job1, Instance inst, float stretch, uint gid) {
    uint g_base = job1.x + gid * 2u;
    uvec4 gw1 = dag_hierarchy[g_base + 1u];
    uint res = group_residency[job1.y + gid];
    if ((res & 0x80000000u) == 0u) {
        return 0u;
    }
    vec4 sphere = uintBitsToFloat(dag_hierarchy[g_base]);
    if (gid != 0u && !group_refines(inst, stretch, sphere, uintBitsToFloat(gw1.x))) {
        return 0u;
    }
    uint first = (res >> 1u) & 0x3FFFFFFFu;
    uint sum = 0u;
    for (uint c = first; c < first + gw1.y; c = c + 1u) {
        uint child = cluster_meta[c].group_id;
        if (child != 0xFFFFFFFFu && (group_residency[job1.y + child] & 0x80000000u) != 0u) {
            uint c_base = job1.x + child * 2u;
            float error = uintBitsToFloat(dag_hierarchy[c_base + 1u].x);
            if (group_refines(inst, stretch, uintBitsToFloat(dag_hierarchy[c_base]), error)) {
                continue;
            }
        }
        sum = sum + ((cluster_meta[c].half_z_tris_flags >> 16u) & 127u) + 1u;
    }
    return sum;
}

// Count the groups (first, number) of a tile that found a queue full.
void lose_groups(uint j, Instance inst, float stretch, uvec2 groups) {
    uvec4 job1 = jobs[j * 2u + 1u];
    uint lost = 0u;
    for (uint k = 0u; k < groups.y; k = k + 1u) {
        lost = lost + cut_triangles(job1, inst, stretch, groups.x + k);
    }
    atomicAdd(ctrl[39], lost);
}

// Hand the groups (first, number) of a tile to the cut.
void queue_groups(uint counter, uint j, Instance inst, float stretch, uvec2 groups) {
    uint dst = atomicAdd(ctrl[counter], groups.y);
    uint cap = params.stream_info.y;
    uint fit = min(groups.y, cap - min(dst, cap));
    for (uint k = 0u; k < fit; k = k + 1u) {
        work_queues[dst + k] = uvec2(j, groups.x + k);
    }
    if (fit < groups.y) {
        lose_groups(j, inst, stretch, uvec2(groups.x + fit, groups.y - fit));
    }
}

void cut_group(uint invocation, bool late) {
    uint g_slot = invocation >> 3u;
    uint lane = invocation & 7u;
    uint group_ctrl_idx = late ? 43u : 27u;
    uint total_groups = min(ctrl[group_ctrl_idx], params.stream_info.y);
    if (g_slot >= total_groups) {
        return;
    }
    uvec2 item = work_queues[g_slot];
    uint j = item.x;
    uint local_gid = item.y;
    uvec4 job0 = jobs[j * 2u];
    uvec4 job1 = jobs[j * 2u + 1u];
    Instance inst = instances[instance_row(job0.x)];
    float stretch = instance_stretch(inst);

    uint g_base = job1.x + local_gid * 2u;
    uvec4 gw0 = dag_hierarchy[g_base];
    uvec4 gw1 = dag_hierarchy[g_base + 1u];
    vec4 g_sphere = uintBitsToFloat(gw0);
    float g_err = uintBitsToFloat(gw1.x);
    uint g_clusters = gw1.y;

    uint high = 255u;
    if (local_gid != 0u) {
        high = group_rank(inst, stretch, g_sphere, g_err, gw1.w);
        if (high == 0u) {
            return;
        }
    }

    uint res_idx = job1.y + local_gid;
    uint res = group_residency[res_idx];
    if (lane == 0u && local_gid != 0u) {
        request_group_stream(res_idx, inst, stretch, g_sphere, g_err);
    }
    if ((res & 0x80000000u) == 0u) {
        return;
    }

    uint c_pool_base = (res >> 1u) & 0x3FFFFFFFu;
    bool single_sided = (job1.w & 0x90000000u) != 0u;
    uint flags = params.state.z;
    bool test_hiz = (flags & 2u) != 0u;
    bool record_stats = (flags & 4u) != 0u;
    bool prev_valid = (flags & 8u) != 0u;

    for (uint c_lane = lane; c_lane < g_clusters; c_lane = c_lane + 8u) {
        uint c_idx = c_pool_base + c_lane;
        GpuClusterMeta cmeta = cluster_meta[c_idx];
        uint low = 0u;
        uint child_gid = cmeta.group_id;
        if (child_gid != 0xFFFFFFFFu) {
            uint cg_base = job1.x + child_gid * 2u;
            uvec4 cgw0 = dag_hierarchy[cg_base];
            uvec4 cgw1 = dag_hierarchy[cg_base + 1u];
            vec4 cg_sphere = uintBitsToFloat(cgw0);
            float cg_err = uintBitsToFloat(cgw1.x);
            uint child_rank = group_rank(inst, stretch, cg_sphere, cg_err, cgw1.w);
            if (child_rank > 0u) {
                uint child_res_idx = job1.y + child_gid;
                uint child_res = group_residency[child_res_idx];
                request_group_stream(child_res_idx, inst, stretch, cg_sphere, cg_err);
                if ((child_res & 0x80000000u) != 0u) {
                    low = child_rank;
                    if (low >= high) {
                        continue;
                    }
                }
            }
        }
        uint coverage = (low << 16u) | ((255u - high) << 24u);
        vec2 hxy = unpackHalf2x16(cmeta.half_xy_f16);
        float hz = unpackHalf2x16(cmeta.half_z_tris_flags & 0xFFFFu).x;
        if (!box_in_frustum_local(inst, cmeta.center_radius.xyz, vec3(hxy.x, hxy.y, hz))) {
            continue;
        }
        vec3 wc = transform_point(inst, cmeta.center_radius.xyz);
        if (single_sided && is_backface_cone(inst, wc, cmeta.center_radius.w, cmeta.cone)) {
            continue;
        }
        if (record_stats) {
            atomicAdd(ctrl[38], 1u);
        }
        // A partial interval cannot fit in a compact reject pair. Rasterize
        // it now instead of risking a full-coverage redraw in the late pass.
        if (late || (test_hiz && prev_valid && coverage == 0u)) {
            if (hidden_sphere_hiz(wc, cmeta.center_radius.w * stretch)) {
                if (!late) {
                    uint rslot = atomicAdd(ctrl[31], 1u);
                    if (rslot < params.stream_info.z) {
                        uint tagged = c_idx | (job1.w & 0x90000000u) | ((job1.w & 2u) << 29u);
                        work_queues[params.stream_info.w + rslot] = uvec2(tagged, job0.x);
                    }
                }
                continue;
            }
        }
        uint vis_ctrl_idx = late ? 26u : 14u;
        uint vslot = atomicAdd(ctrl[vis_ctrl_idx], 1u);
        if (vslot < params.state.w) {
            vis_clusters[vslot] = uvec4(
                job0.x,
                cmeta.vert_offset,
                cmeta.tri_offset | (job1.w & 0x90000000u) | ((job1.w & 2u) << 28u),
                (cmeta.half_z_tris_flags >> 16u) | coverage
            );
        } else {
            atomicAdd(ctrl[39], ((cmeta.half_z_tris_flags >> 16u) & 127u) + 1u);
        }
        if (record_stats) {
            uint stat_idx = late ? 37u : 36u;
            atomicAdd(ctrl[stat_idx], 1u);
        }
    }
}

#ifdef ENTRY_reset_dag_cull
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

#ifdef ENTRY_cull_dag_tiles
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint tid = row_thread(gl_GlobalInvocationID);
    if (tid >= params.state.x) {
        return;
    }
    uint j = find_dag_job(tid, params.state.y);
    uvec4 job0 = jobs[j * 2u];
    uvec4 job1 = jobs[j * 2u + 1u];
    uint prev_prefix = job0.w - job0.z;
    uint local_tile = tid - prev_prefix;
    Instance inst = instances[instance_row(job0.x)];
    float stretch = instance_stretch(inst);

    // O(1) 1-cluster low-detail root shortcut: if no group below root refines, enqueue ONLY group 0!
    uvec4 root_w0 = dag_hierarchy[job1.x];
    uvec4 root_w1 = dag_hierarchy[job1.x + 1u];
    vec4 root_sphere = uintBitsToFloat(root_w0);
    float max_child_err = uintBitsToFloat(root_w1.w);
    bool shortcut_root = (job1.z <= 1u) || !group_refines(inst, stretch, root_sphere, max_child_err);
    if (shortcut_root) {
        if (local_tile == 0u) {
            uint base0 = job0.y;
            vec3 t0_c = uintBitsToFloat(dag_hierarchy[base0 + 1u].xyz);
            vec3 t0_h = uintBitsToFloat(dag_hierarchy[base0 + 2u].xyz);
            if (box_in_frustum_local(inst, t0_c, t0_h)) {
                queue_groups(27u, j, inst, stretch, uvec2(0u, 1u));
            }
        }
        return;
    }

    uint base = job0.y + local_tile * 4u;
    uvec4 tw0 = dag_hierarchy[base];
    uvec4 tw1 = dag_hierarchy[base + 1u];
    uvec4 tw2 = dag_hierarchy[base + 2u];
    uvec4 tw3 = dag_hierarchy[base + 3u];
    vec4 tile_sphere = uintBitsToFloat(tw0);
    vec3 tile_aabb_c = uintBitsToFloat(tw1.xyz);
    float tile_max_err = uintBitsToFloat(tw1.w);
    vec3 tile_aabb_h = uintBitsToFloat(tw2.xyz);

    if (!box_in_frustum_local(inst, tile_aabb_c, tile_aabb_h)) {
        return;
    }
    if (tile_max_err < 1e29 && !group_refines(inst, stretch, tile_sphere, tile_max_err)) {
        return;
    }
    uint flags = params.state.z;
    if ((flags & 10u) == 10u && local_tile > 0u) {
        vec3 twc = transform_point(inst, tile_sphere.xyz);
        float twr = tile_sphere.w * stretch;
        if (hidden_sphere_hiz(twc, twr)) {
            uint rslot = atomicAdd(ctrl[35], 1u);
            if (rslot < params.tile_reject_info.y) {
                work_queues[params.tile_reject_info.x + rslot] = uvec2(j, local_tile);
            } else {
                // The late phase will not see it, shown or not.
                lose_groups(j, inst, stretch, tw3.xy);
            }
            return;
        }
    }
    queue_groups(27u, j, inst, stretch, tw3.xy);
}
#endif

#ifdef ENTRY_prepare_dag_groups
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint gcount = min(ctrl[27], params.stream_info.y);
    ctrl[27] = gcount;
    // 8 threads per group => 8 groups per 64-thread workgroup.
    uvec3 rows = dispatch_rows((gcount + 7u) / 8u);
    ctrl[28] = rows.x;
    ctrl[29] = rows.y;
    ctrl[30] = rows.z;
    dispatch_args[28] = rows.x;
    dispatch_args[29] = rows.y;
    dispatch_args[30] = rows.z;
}
#endif

#ifdef ENTRY_cut_and_cull_dag_groups
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    cut_group(row_thread(gl_GlobalInvocationID), false);
}
#endif

#ifdef ENTRY_prepare_dag_early_compact
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint vis_count = min(ctrl[14], params.state.w);
    ctrl[14] = vis_count;
    uint dx = min(vis_count, 65535u);
    uint dy = (vis_count > 0u) ? ((vis_count + 65534u) / 65535u) : 1u;
    ctrl[0] = dx;
    ctrl[1] = dy;
    ctrl[2] = 1u;

    uint flat_rc = min(ctrl[15], params.state.w);
    ctrl[15] = flat_rc;
    uvec3 flat_rows = dispatch_rows((flat_rc + 63u) / 64u);
    ctrl[4] = flat_rows.x;
    ctrl[5] = flat_rows.y;
    ctrl[6] = flat_rows.z;

    uint dag_rc = min(ctrl[31], params.stream_info.z);
    ctrl[31] = dag_rc;
    uvec3 dag_rows = dispatch_rows((dag_rc + 63u) / 64u);
    ctrl[32] = dag_rows.x;
    ctrl[33] = dag_rows.y;
    ctrl[34] = dag_rows.z;

    uint tile_rc = min(ctrl[35], params.tile_reject_info.y);
    ctrl[35] = tile_rc;
    uvec3 tile_rows = dispatch_rows((tile_rc + 63u) / 64u);
    ctrl[40] = tile_rows.x;
    ctrl[41] = tile_rows.y;
    ctrl[42] = tile_rows.z;
    dispatch_args[0] = dx;
    dispatch_args[1] = dy;
    dispatch_args[2] = 1u;
    dispatch_args[4] = flat_rows.x;
    dispatch_args[5] = flat_rows.y;
    dispatch_args[6] = flat_rows.z;
    dispatch_args[32] = dag_rows.x;
    dispatch_args[33] = dag_rows.y;
    dispatch_args[34] = dag_rows.z;
    dispatch_args[40] = tile_rows.x;
    dispatch_args[41] = tile_rows.y;
    dispatch_args[42] = tile_rows.z;
}
#endif

#ifdef ENTRY_cull_dag_tiles_late
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint r = row_thread(gl_GlobalInvocationID);
    uint tcount = min(ctrl[35], params.tile_reject_info.y);
    if (r >= tcount) {
        return;
    }
    uvec2 item = work_queues[params.tile_reject_info.x + r];
    uint j = item.x;
    uint local_tile = item.y;
    uvec4 job0 = jobs[j * 2u];
    Instance inst = instances[instance_row(job0.x)];
    float stretch = instance_stretch(inst);
    uint base = job0.y + local_tile * 4u;
    vec4 tile_sphere = uintBitsToFloat(dag_hierarchy[base]);
    uvec4 tw3 = dag_hierarchy[base + 3u];

    vec3 twc = transform_point(inst, tile_sphere.xyz);
    float twr = tile_sphere.w * stretch;
    if (hidden_sphere_hiz(twc, twr)) {
        if ((params.state.z & 4u) != 0u) {
            atomicAdd(ctrl[38], 1u);
        }
        return;
    }
    queue_groups(43u, j, inst, stretch, tw3.xy);
}
#endif

#ifdef ENTRY_prepare_dag_late_groups
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint gcount = min(ctrl[43], params.stream_info.y);
    ctrl[43] = gcount;
    uvec3 rows = dispatch_rows((gcount + 7u) / 8u);
    ctrl[44] = rows.x;
    ctrl[45] = rows.y;
    ctrl[46] = rows.z;
    dispatch_args[44] = rows.x;
    dispatch_args[45] = rows.y;
    dispatch_args[46] = rows.z;
}
#endif

#ifdef ENTRY_cut_and_cull_dag_groups_late
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    cut_group(row_thread(gl_GlobalInvocationID), true);
}
#endif

#ifdef ENTRY_cull_dag_late
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint r = row_thread(gl_GlobalInvocationID);
    uint rcount = min(ctrl[31], params.stream_info.z);
    if (r >= rcount) {
        return;
    }
    uvec2 item = work_queues[params.stream_info.w + r];
    GpuClusterMeta cmeta = cluster_meta[item.x & 0x0FFFFFFFu];
    uint inst_row = item.y;
    Instance inst = instances[instance_row(inst_row)];
    float stretch = instance_stretch(inst);
    vec3 wc = transform_point(inst, cmeta.center_radius.xyz);
    float wr = cmeta.center_radius.w * stretch;
    if (hidden_sphere_hiz(wc, wr)) {
        return;
    }
    uint vslot = atomicAdd(ctrl[26], 1u);
    if (vslot < params.state.w) {
        vis_clusters[vslot] = uvec4(
            inst_row,
            cmeta.vert_offset,
            cmeta.tri_offset | (item.x & 0x90000000u) | ((item.x & 0x40000000u) >> 1u),
            cmeta.half_z_tris_flags >> 16u
        );
    } else {
        atomicAdd(ctrl[39], ((cmeta.half_z_tris_flags >> 16u) & 127u) + 1u);
    }
    if ((params.state.z & 4u) != 0u) {
        atomicAdd(ctrl[37], 1u);
    }
}
#endif

#ifdef ENTRY_prepare_dag_late_compact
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
