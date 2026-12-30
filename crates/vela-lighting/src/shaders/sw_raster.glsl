#version 450
// Nanite-style Hybrid Compute Software + Hardware Micro-Polygon Rasterizer.
//
// 100% portable GLSL 450 -> WGSL (zero 64-bit atomics, zero 2x2 quad helper lanes,
// <= 8 compute storage buffers, <= 6.2 KB workgroup shared memory):
//   - `sw_clear_cs`: clears only the previous pass's dirty SW screen bounding box (0 WGs if empty).
//   - `sw_reset_hw_cs`: resets HW indirect draw args and current-pass SW header.
//   - `sw_raster_depth_cs`: 1 workgroup (128 threads) per visible cluster. Cooperatively
//     transforms cluster vertices (all 3 Vela formats), reduces screen AABB in 1 barrier via
//     4 biased `atomicMin/Max` words, splits micro-clusters to watertight 24.8 fixed-point
//     incremental SW raster + 32-bit Reverse-Z `atomicMax`, appends surviving SW clusters to
//     a compact list + tight screen AABB, and compacts HW clusters in-place.
//   - `sw_prepare_cs`: clamps HW compacted draw args AND writes indirect dispatch/draw args
//     for `sw_raster_vis_cs`, tight-bbox `sw_merge`, and next-pass `sw_clear_cs` in 1 dispatch.
//   - `sw_raster_vis_cs`: dispatches strictly over surviving SW clusters (zero HW workgroups,
//     6 KB shared memory) for exact race-free Pass 2 visibility/normal output.
//   - `sw_merge_vs` / `sw_merge_fs`: tight screen-bbox depth-tested merge (`CompareFunction::Greater`)
//     combining SW depth & visibility with HW prepass output in the same render pass (0 draws if empty).

#include "common.glsl"

#if defined(ENTRY_sw_clear_cs) || defined(ENTRY_sw_reset_hw_cs) || defined(ENTRY_sw_raster_depth_cs) || defined(ENTRY_sw_prepare_cs) || defined(ENTRY_sw_raster_vis_cs)
layout(std140, set = 1, binding = 0) uniform SwParams {
    // x = max_cluster_pixels, y = max_tri_area_px, z = width_f, w = height_f
    vec4 thresholds;
    // x = width, y = height, z = unused, w = max_tri_pixels
    uvec4 dims;
    vec4 eye;
    vec4 parallel;
    // x = list_off (16), y = list_cap, z = depth_off (16 + list_cap), w = unused
    uvec4 buf_layout;
} sw_params;

// Unified SW scratch storage buffer (keeps compute stage strictly at 8/8 storage buffers):
//   [0]              sw_cluster_count (current pass)
//   [1..4]           cur_min_x, cur_min_y, cur_max_x, cur_max_y (current pass dirty bbox)
//   [5..8]           prev_min_x, prev_min_y, prev_max_x, prev_max_y (saved for next sw_clear_cs)
//   [9]              prev_sw_count
//   [16..16+cap)     compact list of surviving SW `vis_slot` indices
//   [depth_off..end) 32-bit Reverse-Z `sw_depth` plane (`width * height`)
layout(std430, set = 1, binding = 1) buffer SwDepthBuf {
    uint sw_depth[];
};
#endif

#if defined(ENTRY_sw_reset_hw_cs) || defined(ENTRY_sw_raster_depth_cs) || defined(ENTRY_sw_prepare_cs) || defined(ENTRY_sw_raster_vis_cs)
layout(std140, set = 0, binding = 0) uniform CompactParams {
    mat4 clip;
    vec4 viewport;
    // x = max_compacted_indices, y = is_late (0 = early, 1 = late), z = split cutouts
    uvec4 limits;
} params;
#endif

#if defined(ENTRY_sw_reset_hw_cs) || defined(ENTRY_sw_raster_depth_cs) || defined(ENTRY_sw_prepare_cs)
layout(std430, set = 0, binding = 7) buffer CtrlBuf {
    uint ctrl[];
};
#endif

#if defined(ENTRY_sw_raster_depth_cs) || defined(ENTRY_sw_raster_vis_cs)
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
layout(set = 1, binding = 2, rgba32ui) uniform writeonly uimage2D sw_vis_tex;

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
        vp = uintBitsToFloat(uvec3(
            cluster_verts[pv],
            cluster_verts[pv + 1u],
            cluster_verts[pv + 2u]
        ));
    } else {
        uint gv = cluster_verts[vert_off + local_v] * 6u;
        vp = vec3(pool_verts[gv], pool_verts[gv + 1u], pool_verts[gv + 2u]);
    }
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    return params.clip * vec4(world, 1.0);
}

struct WorldVert {
    vec3 pos;
    vec3 norm;
};

WorldVert load_world_vert(
    Instance inst,
    uint vert_off,
    bool is_quant,
    uint qoff,
    vec3 origin,
    float q,
    uint local_v,
    vec3 cx,
    vec3 cy,
    vec3 cz,
    float det_sign
) {
    vec3 vp;
    vec3 vn;
    if (is_quant) {
        uint pv = qoff + 4u + local_v * 3u;
        uint w0 = cluster_verts[pv];
        uint w1 = cluster_verts[pv + 1u];
        uint w2 = cluster_verts[pv + 2u];
        float dx = float(w0 & 0x1FFFFFu);
        float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        float dz = float((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3(dx, dy, dz), vec3(q), origin);
        vn = unpack_oct_normal(w2);
    } else if ((vert_off & 0x40000000u) != 0u) {
        uint pv = (vert_off & 0x3FFFFFFFu) + local_v * 6u;
        vp = uintBitsToFloat(uvec3(
            cluster_verts[pv],
            cluster_verts[pv + 1u],
            cluster_verts[pv + 2u]
        ));
        vn = uintBitsToFloat(uvec3(
            cluster_verts[pv + 3u],
            cluster_verts[pv + 4u],
            cluster_verts[pv + 5u]
        ));
    } else {
        uint gv = cluster_verts[vert_off + local_v] * 6u;
        vp = vec3(pool_verts[gv], pool_verts[gv + 1u], pool_verts[gv + 2u]);
        vn = vec3(pool_verts[gv + 3u], pool_verts[gv + 4u], pool_verts[gv + 5u]);
    }
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 wn_raw = vec3(dot(cx, vn), dot(cy, vn), dot(cz, vn));
    float l2 = dot(wn_raw, wn_raw);
    vec3 wn = (l2 > 1e-20) ? (wn_raw * inversesqrt(l2) * det_sign) : vec3(0.0, 1.0, 0.0);
    return WorldVert(world, wn);
}

// Shared projection used identically by Pass 1 and Pass 2:
// returns vec4(screen_x, screen_y, z_ndc, inv_w) with +X right, +Y down.
vec4 project_clip_to_scr(vec4 c, vec2 vp) {
    float inv_w = 1.0 / c.w;
    vec2 sp = (vec2(c.x, -c.y) * inv_w * 0.5 + 0.5) * vp;
    return vec4(sp, c.z * inv_w, inv_w);
}

// 24.8 subpixel fixed-point vertex snap matching GPU 8-bit subpixel rasterizers.
// Guarantees bit-exact watertight edge evaluation: E(A, B, Q) == -E(B, A, Q) in Z.
ivec2 snap_subpixel(vec2 sp) {
    return ivec2(floor(sp * 256.0 + 0.5));
}

// Exact top-left fill bias for edge `a -> b` with `ax = b.y - a.y`, `bx = a.x - b.x`:
// left edge goes down (ax > 0); top edge goes left (ax == 0 && bx > 0).
// Returns 0 for top-left edges (E >= 0) and -1 otherwise (E >= 1 <=> E - 1 >= 0).
int edge_top_left_bias(int ax, int bx) {
    return ((ax > 0) || (ax == 0 && bx > 0)) ? 0 : -1;
}

// Bit-exact depth evaluation shared identically by Pass 1 and Pass 2.
uint eval_tri_depth_u32(int e1_raw, int e2_raw, vec3 z_plane) {
    float z = fma(float(e1_raw), z_plane.y, fma(float(e2_raw), z_plane.z, z_plane.x));
    return (z > 0.0 && z <= 1.0) ? floatBitsToUint(z) : 0u;
}

// Compact vectorized 24.8 fixed-point triangle edge setup shared identically by Pass 1 and Pass 2.
struct TriSetup {
    // bit 0 = valid, bit 1 = swapped (v1 <-> v2 for double-sided backface)
    uint flags;
    // (min_x, max_x, min_y, max_y) inclusive screen pixel bounds
    ivec4 bbox;
    ivec3 row_e;
    ivec3 sx;
    ivec3 sy;
    ivec3 bias;
    // (z0, (z1 - z0) / area, (z2 - z0) / area)
    vec3 z_plane;
};

TriSetup build_tri_setup(
    ivec2 fp0,
    ivec2 fp1,
    ivec2 fp2,
    vec3 zs,
    uint drops
) {
    TriSetup t;
    t.flags = 0u;
    int area_i = (fp2.x - fp0.x) * (fp1.y - fp0.y)
        - (fp2.y - fp0.y) * (fp1.x - fp0.x);
    // As `cluster_compact.glsl` does: bit 31 drops the negative winding, bit 28 the positive one,
    // none is a double-sided mesh.
    uint dropped = (area_i < 0) ? 0x80000000u : 0x10000000u;
    if (area_i == 0 || (drops & dropped) != 0u) {
        return t;
    }
    uint fl = 1u;
    if (area_i < 0) {
        ivec2 tfp = fp1;
        fp1 = fp2;
        fp2 = tfp;
        zs = zs.xzy;
        area_i = -area_i;
        fl = 3u;
    }
    int min_x = max(0, (min(fp0.x, min(fp1.x, fp2.x)) + 127) >> 8);
    int max_x = min(int(sw_params.dims.x) - 1, (max(fp0.x, max(fp1.x, fp2.x)) - 128) >> 8);
    int min_y = max(0, (min(fp0.y, min(fp1.y, fp2.y)) + 127) >> 8);
    int max_y = min(int(sw_params.dims.y) - 1, (max(fp0.y, max(fp1.y, fp2.y)) - 128) >> 8);
    if (min_x > max_x || min_y > max_y) {
        return t;
    }
    ivec3 a = ivec3(fp2.y - fp1.y, fp0.y - fp2.y, fp1.y - fp0.y);
    ivec3 b = ivec3(fp1.x - fp2.x, fp2.x - fp0.x, fp0.x - fp1.x);
    ivec3 bias = ivec3(
        edge_top_left_bias(a.x, b.x),
        edge_top_left_bias(a.y, b.y),
        edge_top_left_bias(a.z, b.z)
    );
    ivec2 q0 = ivec2((min_x << 8) + 128, (min_y << 8) + 128);
    ivec3 row_e = ivec3(
        (q0.x - fp1.x) * a.x + (q0.y - fp1.y) * b.x,
        (q0.x - fp2.x) * a.y + (q0.y - fp2.y) * b.y,
        (q0.x - fp0.x) * a.z + (q0.y - fp0.y) * b.z
    ) + bias;
    float inv_area = 1.0 / float(area_i);

    t.flags = fl;
    t.bbox = ivec4(min_x, max_x, min_y, max_y);
    t.row_e = row_e;
    t.sx = a * 256;
    t.sy = b * 256;
    t.bias = bias;
    t.z_plane = vec3(zs.x, (zs.y - zs.x) * inv_area, (zs.z - zs.x) * inv_area);
    return t;
}

bool cluster_allows_sw_flags(uvec4 vis) {
    if ((vis.z & 0x20000000u) != 0u) {
        return false;
    }
#ifdef VELA_MATERIALS
    if ((vis.z & 0x40000000u) != 0u) {
        return false;
    }
#endif
    return true;
}

bool cluster_qualifies_sw(
    uvec4 vis,
    uint tri_count,
    vec2 bmin,
    vec2 bmax,
    uint flags
) {
    if (flags != 0u || !cluster_allows_sw_flags(vis)) {
        return false;
    }
    vec2 vp = sw_params.thresholds.zw;
    if (
        bmax.x < 0.0
        || bmax.y < 0.0
        || bmin.x >= vp.x
        || bmin.y >= vp.y
        || bmin.x > bmax.x
        || bmin.y > bmax.y
    ) {
        return false;
    }
    vec2 ext = max(bmax - bmin, vec2(0.0));
    float max_side = max(ext.x, ext.y);
    float bbox_area = ext.x * ext.y;
    // Guarantee zero i32 overflow in 24.8 fixed-point edge products (12000 * 65536 < 2^30).
    if (bbox_area > 12000.0) {
        return false;
    }
    float est_tri_area = bbox_area / float(max(tri_count, 1u));
    return (max_side <= sw_params.thresholds.x)
        && (est_tri_area <= sw_params.thresholds.y);
}
#endif

#ifdef ENTRY_sw_clear_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

void main() {
    if (sw_depth[9] == 0u) {
        return;
    }
    uint min_x = sw_depth[5];
    uint min_y = sw_depth[6];
    uint max_x = sw_depth[7];
    uint max_y = sw_depth[8];
    uint py = min_y + gl_GlobalInvocationID.y;
    if (py > max_y || py >= sw_params.dims.y) {
        return;
    }
    uint px_base = min_x + gl_GlobalInvocationID.x * 8u;
    uint x_lim = min(max_x + 1u, sw_params.dims.x);
    uint row = sw_params.buf_layout.z + py * sw_params.dims.x;
    for (uint k = 0u; k < 8u; k = k + 1u) {
        uint px = px_base + k;
        if (px < x_lim) {
            atomicExchange(sw_depth[row + px], 0u);
        }
    }
}
#endif

#ifdef ENTRY_sw_reset_hw_cs
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint draw_idx_slot = (params.limits.y != 0u) ? 20u : 8u;
    atomicExchange(ctrl[draw_idx_slot], 0u);
    atomicExchange(ctrl[draw_idx_slot + 1u], 1u);
    atomicExchange(ctrl[draw_idx_slot + 2u], 0u);
    if (params.limits.z != 0u) {
        uint cut_idx_slot = (params.limits.y != 0u) ? 56u : 48u;
        atomicExchange(ctrl[cut_idx_slot], 0u);
        atomicExchange(ctrl[cut_idx_slot + 1u], 1u);
        atomicExchange(ctrl[cut_idx_slot + 2u], 0u);
    }
    atomicExchange(sw_depth[0], 0u);
    atomicExchange(sw_depth[1], sw_params.dims.x);
    atomicExchange(sw_depth[2], sw_params.dims.y);
    atomicExchange(sw_depth[3], 0u);
    atomicExchange(sw_depth[4], 0u);
}
#endif

#ifdef ENTRY_sw_raster_depth_cs
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

// Only 6,188 B shared memory -> high workgroup occupancy on TBDR/Apple GPU cores.
shared vec4 s_clip[384];
shared uint s_bbox[4];
shared uint s_bits[4];
shared uint s_flags;
shared uint s_base;
shared uint s_wrote;

void main() {
    uvec3 wg_id = gl_WorkGroupID;
    uint tid = gl_LocalInvocationIndex;

    uint vis_count_slot = (params.limits.y != 0u) ? 26u : 14u;
    uint draw_idx_slot = (params.limits.y != 0u) ? 20u : 8u;
    uint vis_slot = wg_id.y * 65535u + wg_id.x;
    bool in_range = vis_slot < ctrl[vis_count_slot];
    vec2 vp = sw_params.thresholds.zw;

    if (tid < 4u) {
        s_bits[tid] = 0u;
        s_bbox[tid] = (tid < 2u) ? 0xFFFFFFFFu : 0u;
    }
    if (tid == 0u) {
        s_flags = 0u;
        s_wrote = 0u;
    }

    uvec4 vis = uvec4(0u);
    uint tri_count = 0u;
    uint drops = 0u;
    bool cutout = false;
    uint v0 = 0u;
    uint v1 = 0u;
    uint v2 = 0u;
    bool active_tri = false;
    ivec2 local_fp_min = ivec2(0x7FFFFFFF);
    ivec2 local_fp_max = ivec2(-0x7FFFFFFF);
    uint local_clip = 0u;

    if (in_range) {
        vis = vis_clusters[vis_slot];
        cutout = params.limits.z != 0u
            && ((vis.z & 0x20000000u) != 0u || (vis.x >> 26u) != 0u || (vis.w >> 16u) != 0u);
        if (cutout) {
            draw_idx_slot = (params.limits.y != 0u) ? 56u : 48u;
        }
        tri_count = (vis.w & 127u) + 1u;
        drops = vis.z & 0x90000000u;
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
        uint vertex_count = (vis.w >> 7u) & 511u;
        bool sw_eligible = cluster_allows_sw_flags(vis);
        if (!sw_eligible || vertex_count < 3u || vertex_count > 384u) {
            local_clip = 1u;
        }
        uint vcap = min(vertex_count, 384u);
        for (uint k = tid; k < vcap; k = k + 128u) {
            vec4 c = is_quant
                ? load_clip_pos_q(inst, qoff, origin, q, k)
                : load_clip_pos_raw(inst, vis.y, k);
            s_clip[k] = c;
            if (sw_eligible) {
                if (c.w <= 1e-4 || c.z < 0.0 || c.z > c.w) {
                    local_clip = 1u;
                } else {
                    vec2 sp = project_clip_to_scr(c, vp).xy;
                    if (abs(sp.x) > 32768.0 || abs(sp.y) > 32768.0) {
                        local_clip = 1u;
                    } else {
                        ivec2 fp = snap_subpixel(sp);
                        local_fp_min = min(local_fp_min, fp);
                        local_fp_max = max(local_fp_max, fp);
                    }
                }
            }
        }
    }
    barrier();

    if (local_clip != 0u) {
        atomicOr(s_flags, 1u);
    }
    if (local_fp_min.x <= local_fp_max.x) {
        atomicMin(s_bbox[0], uint(local_fp_min.x) ^ 0x80000000u);
        atomicMin(s_bbox[1], uint(local_fp_min.y) ^ 0x80000000u);
        atomicMax(s_bbox[2], uint(local_fp_max.x) ^ 0x80000000u);
        atomicMax(s_bbox[3], uint(local_fp_max.y) ^ 0x80000000u);
    }
    barrier();

    vec2 bmin = vec2(
        float(int(s_bbox[0] ^ 0x80000000u)),
        float(int(s_bbox[1] ^ 0x80000000u))
    ) * (1.0 / 256.0);
    vec2 bmax = vec2(
        float(int(s_bbox[2] ^ 0x80000000u)),
        float(int(s_bbox[3] ^ 0x80000000u))
    ) * (1.0 / 256.0);

    // Filter out large HW clusters BEFORE per-triangle AABB guard to avoid wasted projections.
    bool cand_sw = in_range && cluster_qualifies_sw(vis, tri_count, bmin, bmax, s_flags);
    TriSetup tri;
    tri.flags = 0u;
    if (cand_sw && active_tri && v0 < 384u && v1 < 384u && v2 < 384u) {
        vec4 s0 = project_clip_to_scr(s_clip[v0], vp);
        vec4 s1 = project_clip_to_scr(s_clip[v1], vp);
        vec4 s2 = project_clip_to_scr(s_clip[v2], vp);
        tri = build_tri_setup(
            snap_subpixel(s0.xy),
            snap_subpixel(s1.xy),
            snap_subpixel(s2.xy),
            vec3(s0.z, s1.z, s2.z),
            drops
        );
        if ((tri.flags & 1u) != 0u) {
            uint area_px = uint(tri.bbox.y - tri.bbox.x + 1) * uint(tri.bbox.w - tri.bbox.z + 1);
            if (area_px > sw_params.dims.w) {
                atomicOr(s_flags, 2u);
            }
        }
    }
    barrier();

    bool use_sw = cand_sw && (s_flags == 0u);
    bool keep_hw = false;
    bool wrote_any = false;

    if (use_sw) {
        if ((tri.flags & 1u) != 0u) {
            uint lod = lod_code(vis.x, vis.w);
            uint w_stride = sw_params.dims.x;
            uint depth_off = sw_params.buf_layout.z;
            ivec3 row_e = tri.row_e;
            for (int py = tri.bbox.z; py <= tri.bbox.w; py = py + 1) {
                ivec3 e = row_e;
                uint row_idx = depth_off + uint(py) * w_stride;
                for (int px = tri.bbox.x; px <= tri.bbox.y; px = px + 1) {
                    if ((e.x | e.y | e.z) >= 0) {
                        if (lod == 0u || lod_visible(vec2(float(px) + 0.5, float(py) + 0.5), lod)) {
                            uint z_u = eval_tri_depth_u32(
                                e.y - tri.bias.y,
                                e.z - tri.bias.z,
                                tri.z_plane
                            );
                            if (z_u != 0u) {
                                uint idx = row_idx + uint(px);
                                if (z_u > sw_depth[idx]) {
                                    if (atomicMax(sw_depth[idx], z_u) < z_u) {
                                        wrote_any = true;
                                    }
                                }
                            }
                        }
                    }
                    e = e + tri.sx;
                }
                row_e = row_e + tri.sy;
            }
        }
        if (wrote_any) {
            atomicOr(s_wrote, 1u);
        }
    } else if (in_range && active_tri && v0 < 384u && v1 < 384u && v2 < 384u) {
        // Exact cluster_compact Stage A / B / C triangle culling for HW-routed clusters.
        vec4 c0 = s_clip[v0];
        vec4 c1 = s_clip[v1];
        vec4 c2 = s_clip[v2];
        bool out_w = (c0.w <= 0.0) && (c1.w <= 0.0) && (c2.w <= 0.0);
        bool out_l = (c0.x < -c0.w) && (c1.x < -c1.w) && (c2.x < -c2.w);
        bool out_r = (c0.x > c0.w) && (c1.x > c1.w) && (c2.x > c2.w);
        bool out_b = (c0.y < -c0.w) && (c1.y < -c1.w) && (c2.y < -c2.w);
        bool out_t = (c0.y > c0.w) && (c1.y > c1.w) && (c2.y > c2.w);
        bool out_f = (c0.z < 0.0) && (c1.z < 0.0) && (c2.z < 0.0);
        bool out_n = (c0.z > c0.w) && (c1.z > c1.w) && (c2.z > c2.w);
        keep_hw = !(out_w || out_l || out_r || out_b || out_t || out_f || out_n);

        if (keep_hw && c0.w > 0.0 && c1.w > 0.0 && c2.w > 0.0) {
            float det = c0.x * (c1.y * c2.w - c2.y * c1.w)
                - c0.y * (c1.x * c2.w - c2.x * c1.w)
                + c0.w * (c1.x * c2.y - c2.x * c1.y);
            uint dropped = (det < 0.0) ? 0x80000000u : 0x10000000u;
            if (det == 0.0 || (drops & dropped) != 0u) {
                keep_hw = false;
            }
        }
        if (keep_hw && c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6 && params.viewport.x > 0.0) {
            vec2 p0 = project_clip_to_scr(c0, params.viewport.xy).xy;
            vec2 p1 = project_clip_to_scr(c1, params.viewport.xy).xy;
            vec2 p2 = project_clip_to_scr(c2, params.viewport.xy).xy;
            vec2 tbmin = min(p0, min(p1, p2));
            vec2 tbmax = max(p0, max(p1, p2));
            if (
                ceil(tbmin.x - 0.50390625) > floor(tbmax.x - 0.49609375)
                || ceil(tbmin.y - 0.50390625) > floor(tbmax.y - 0.49609375)
            ) {
                keep_hw = false;
            }
        }
        if (keep_hw) {
            atomicOr(s_bits[tid >> 5u], 1u << (tid & 31u));
        }
    }
    barrier();

    uint w0 = s_bits[0];
    uint w1 = s_bits[1];
    uint w2 = s_bits[2];
    uint w3 = s_bits[3];
    uint bc0 = uint(bitCount(w0));
    uint bc1 = uint(bitCount(w1));
    uint bc2 = uint(bitCount(w2));
    uint total = bc0 + bc1 + bc2 + uint(bitCount(w3));

    if (tid == 0u && in_range) {
        if (use_sw) {
            if (s_wrote != 0u) {
                uint sw_slot = atomicAdd(sw_depth[0], 1u);
                if (sw_slot < sw_params.buf_layout.y) {
                    atomicExchange(sw_depth[sw_params.buf_layout.x + sw_slot], vis_slot);
                    uint cmin_x = uint(clamp(int(floor(bmin.x)), 0, int(sw_params.dims.x) - 1));
                    uint cmin_y = uint(clamp(int(floor(bmin.y)), 0, int(sw_params.dims.y) - 1));
                    uint cmax_x = uint(clamp(int(ceil(bmax.x)), 0, int(sw_params.dims.x) - 1));
                    uint cmax_y = uint(clamp(int(ceil(bmax.y)), 0, int(sw_params.dims.y) - 1));
                    atomicMin(sw_depth[1], cmin_x);
                    atomicMin(sw_depth[2], cmin_y);
                    atomicMax(sw_depth[3], cmax_x);
                    atomicMax(sw_depth[4], cmax_y);
                }
            }
        } else if (total > 0u) {
            s_base = atomicAdd(ctrl[draw_idx_slot], total * 3u);
        }
    }
    barrier();

    if (keep_hw) {
        uint word_idx = tid >> 5u;
        uint lane = tid & 31u;
        uint lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        uint w_cur = (word_idx >= 2u)
            ? ((word_idx == 3u) ? w3 : w2)
            : ((word_idx == 1u) ? w1 : w0);
        uint prior = (word_idx >= 2u)
            ? ((word_idx == 3u) ? (bc0 + bc1 + bc2) : (bc0 + bc1))
            : ((word_idx == 1u) ? bc0 : 0u);
        uint local_idx = prior + uint(bitCount(w_cur & lower_mask));
        uint dst = s_base + local_idx * 3u;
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

#ifdef ENTRY_sw_prepare_cs
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

// Reuses binding `(0, 6)` with `sw_indirect` bound at runtime so total compute storage stays <= 8.
layout(std430, set = 0, binding = 6) buffer CompactedIndicesBuf {
    uint sw_indirect[];
};

void main() {
    // 1) Fused `clamp_compact_args`: clamp HW solid + cutout draw counts in-place.
    uint draw_idx_slot = (params.limits.y != 0u) ? 20u : 8u;
    uint max_idx = (params.limits.x / 3u) * 3u;
    if (params.limits.z == 0u) {
        atomicMin(ctrl[draw_idx_slot], max_idx);
    } else {
        uint cut_idx_slot = (params.limits.y != 0u) ? 56u : 48u;
        uint solid = min(atomicAdd(ctrl[draw_idx_slot], 0u), max_idx);
        uint cut = min(atomicAdd(ctrl[cut_idx_slot], 0u), max_idx);
        atomicExchange(ctrl[draw_idx_slot], min(solid, max_idx - cut));
        cut = min(cut, max_idx - solid);
        atomicExchange(ctrl[cut_idx_slot], cut);
        atomicExchange(ctrl[cut_idx_slot + 2u], max_idx - cut);
    }

    // 2) Prepare indirect dispatch/draw args for `sw_raster_vis_cs`, `sw_merge`, and next `sw_clear_cs`.
    uint sw_count = min(sw_depth[0], sw_params.buf_layout.y);
    atomicExchange(sw_depth[0], sw_count);
    uint min_x = sw_depth[1];
    uint min_y = sw_depth[2];
    uint max_x = sw_depth[3];
    uint max_y = sw_depth[4];
    bool has_sw = (sw_count > 0u)
        && (min_x <= max_x)
        && (min_y <= max_y)
        && (min_x < sw_params.dims.x)
        && (min_y < sw_params.dims.y);
    if (has_sw) {
        sw_indirect[0] = min(sw_count, 65535u);
        sw_indirect[1] = (sw_count + 65534u) / 65535u;
        sw_indirect[2] = 1u;
        sw_indirect[3] = 0u;
        sw_indirect[4] = 6u;
        sw_indirect[5] = 1u;
        sw_indirect[6] = 0u;
        sw_indirect[7] = 0u;
        uint bw = max_x - min_x + 1u;
        uint bh = max_y - min_y + 1u;
        sw_indirect[8] = (bw + 63u) / 64u;
        sw_indirect[9] = (bh + 7u) / 8u;
        sw_indirect[10] = 1u;
        sw_indirect[11] = 0u;
        atomicExchange(sw_depth[5], min_x);
        atomicExchange(sw_depth[6], min_y);
        atomicExchange(sw_depth[7], max_x);
        atomicExchange(sw_depth[8], max_y);
        atomicExchange(sw_depth[9], sw_count);
    } else {
        sw_indirect[0] = 0u;
        sw_indirect[1] = 1u;
        sw_indirect[2] = 1u;
        sw_indirect[3] = 0u;
        sw_indirect[4] = 0u;
        sw_indirect[5] = 0u;
        sw_indirect[6] = 0u;
        sw_indirect[7] = 0u;
        sw_indirect[8] = 0u;
        sw_indirect[9] = 1u;
        sw_indirect[10] = 1u;
        sw_indirect[11] = 0u;
        atomicExchange(sw_depth[9], 0u);
    }
}
#endif

#ifdef ENTRY_sw_raster_vis_cs
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

shared vec4 s_scr[384];

void main() {
    uvec3 wg_id = gl_WorkGroupID;
    uint tid = gl_LocalInvocationIndex;

    uint sw_idx = wg_id.y * 65535u + wg_id.x;
    bool in_range = sw_idx < sw_depth[0];
    vec2 vp = sw_params.thresholds.zw;

    uvec4 vis = uvec4(0u);
    uint tri_count = 0u;
    uint drops = 0u;
    uint v0 = 0u;
    uint v1 = 0u;
    uint v2 = 0u;
    bool active_tri = false;
    Instance inst = Instance(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
    bool is_quant = false;
    uint qoff = 0u;
    vec3 origin = vec3(0.0);
    float q = 0.0;

    if (in_range) {
        uint vis_slot = sw_depth[sw_params.buf_layout.x + sw_idx];
        vis = vis_clusters[vis_slot];
        tri_count = (vis.w & 127u) + 1u;
        drops = vis.z & 0x90000000u;
        if (tid < tri_count) {
            active_tri = true;
            uint pt = cluster_tris[(vis.z & 0x0FFFFFFFu) + tid];
            v0 = pt & 511u;
            v1 = (pt >> 9u) & 511u;
            v2 = (pt >> 18u) & 511u;
        }
        inst = instances[instance_row(vis.x)];
        is_quant = (vis.y & 0x80000000u) != 0u;
        qoff = vis.y & 0x3FFFFFFFu;
        if (is_quant) {
            origin = vec3(
                uintBitsToFloat(cluster_verts[qoff]),
                uintBitsToFloat(cluster_verts[qoff + 1u]),
                uintBitsToFloat(cluster_verts[qoff + 2u])
            );
            q = uintBitsToFloat(cluster_verts[qoff + 3u]);
        }
        uint vcap = min((vis.w >> 7u) & 511u, 384u);
        for (uint k = tid; k < vcap; k = k + 128u) {
            vec4 c = is_quant
                ? load_clip_pos_q(inst, qoff, origin, q, k)
                : load_clip_pos_raw(inst, vis.y, k);
            s_scr[k] = project_clip_to_scr(c, vp);
        }
    }
    barrier();

    if (!in_range || !active_tri || v0 >= 384u || v1 >= 384u || v2 >= 384u) {
        return;
    }

    vec4 s0 = s_scr[v0];
    vec4 s1 = s_scr[v1];
    vec4 s2 = s_scr[v2];
    TriSetup tri = build_tri_setup(
        snap_subpixel(s0.xy),
        snap_subpixel(s1.xy),
        snap_subpixel(s2.xy),
        vec3(s0.z, s1.z, s2.z),
        drops
    );
    if ((tri.flags & 1u) == 0u) {
        return;
    }
    if ((tri.flags & 2u) != 0u) {
        uint tv = v1;
        v1 = v2;
        v2 = tv;
    }

    uint lod = lod_code(vis.x, vis.w);
    uint w_stride = sw_params.dims.x;
    uint depth_off = sw_params.buf_layout.z;
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    uint vis_meta = (instance_row(vis.x) + 1u) | contact_bit;
    uint cluster_meta = ((vis.y & 0x3FFFFFFFu) + 2u) | contact_bit;

    bool attrs_loaded = false;
    vec3 wp0 = vec3(0.0);
    vec3 wp1 = vec3(0.0);
    vec3 wp2 = vec3(0.0);
    vec3 wn0 = vec3(0.0);
    vec3 wn1 = vec3(0.0);
    vec3 wn2 = vec3(0.0);
    vec3 raw_ng = vec3(0.0);
    vec3 iws = vec3(0.0);

    ivec3 row_e = tri.row_e;
    for (int py = tri.bbox.z; py <= tri.bbox.w; py = py + 1) {
        ivec3 e = row_e;
        uint row_idx = depth_off + uint(py) * w_stride;
        for (int px = tri.bbox.x; px <= tri.bbox.y; px = px + 1) {
            if ((e.x | e.y | e.z) >= 0) {
                if (lod == 0u || lod_visible(vec2(float(px) + 0.5, float(py) + 0.5), lod)) {
                    uint z_u = eval_tri_depth_u32(
                        e.y - tri.bias.y,
                        e.z - tri.bias.z,
                        tri.z_plane
                    );
                    if (z_u != 0u && z_u == sw_depth[row_idx + uint(px)]) {
                        if (!attrs_loaded) {
                            vec3 cx = cross(inst.b.xyz, inst.c.xyz);
                            vec3 cy = cross(inst.c.xyz, inst.a.xyz);
                            vec3 cz = cross(inst.a.xyz, inst.b.xyz);
                            float det_sign = sign(dot(cx, inst.a.xyz));
                            if (det_sign == 0.0) {
                                det_sign = 1.0;
                            }
                            WorldVert wv0 = load_world_vert(inst, vis.y, is_quant, qoff, origin, q, v0, cx, cy, cz, det_sign);
                            WorldVert wv1 = load_world_vert(inst, vis.y, is_quant, qoff, origin, q, v1, cx, cy, cz, det_sign);
                            WorldVert wv2 = load_world_vert(inst, vis.y, is_quant, qoff, origin, q, v2, cx, cy, cz, det_sign);
                            wp0 = wv0.pos;
                            wp1 = wv1.pos;
                            wp2 = wv2.pos;
                            wn0 = wv0.norm;
                            wn1 = wv1.norm;
                            wn2 = wv2.norm;
                            raw_ng = cross(wp1 - wp0, wp2 - wp0);
                            iws = vec3(s_scr[v0].w, s_scr[v1].w, s_scr[v2].w);
                            attrs_loaded = true;
                        }
                        vec3 bw = vec3(e - tri.bias) * iws;
                        float inv_bw = 1.0 / max(bw.x + bw.y + bw.z, 1e-20);
                        vec3 world_p = (wp0 * bw.x + wp1 * bw.y + wp2 * bw.z) * inv_bw;
                        vec3 front_raw = wn0 * bw.x + wn1 * bw.y + wn2 * bw.z;
                        float fl2 = dot(front_raw, front_raw);
                        vec3 front = (fl2 > 1e-20) ? (front_raw * inversesqrt(fl2)) : vec3(0.0, 1.0, 0.0);
                        vec3 view_vec = (sw_params.parallel.w > 0.0)
                            ? sw_params.parallel.xyz
                            : (sw_params.eye.xyz - world_p);
                        float vl2 = dot(view_vec, view_vec);
                        vec3 v = (vl2 > 1e-20) ? (view_vec * inversesqrt(vl2)) : vec3(0.0, 0.0, 1.0);
                        vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
                        float ngl2 = dot(ng, ng);
                        bool flip_n = (ngl2 > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
                        vec3 n = flip_n ? -front : front;
                        uint shading = pack_oct_normal(n);
                        uint face = 0u;
#ifdef VELA_MATERIALS
                        vec3 ng_unit = (ngl2 > 1e-20) ? (ng * inversesqrt(ngl2)) : n;
                        face = pack_oct_normal(ng_unit);
                        shading = (shading & 0xfff0fff0u) | ((face >> 24u) & 15u) | ((face >> 12u) & 0xf0000u);
#endif
                        imageStore(sw_vis_tex, ivec2(px, py), uvec4(vis_meta, shading, face, cluster_meta));
                    }
                }
            }
            e = e + tri.sx;
        }
        row_e = row_e + tri.sy;
    }
}
#endif

#if defined(ENTRY_sw_merge_vs) || defined(ENTRY_sw_merge_fs)
layout(std140, set = 0, binding = 8) uniform SwMergeParams {
    vec4 thresholds;
    uvec4 dims;
    vec4 eye;
    vec4 parallel;
    uvec4 buf_layout;
} sw_merge_params;

layout(std430, set = 0, binding = 9) readonly buffer SwDepthReadBuf {
    uint sw_depth_ro[];
};
#endif

#ifdef ENTRY_sw_merge_vs
void main() {
    uint min_x = sw_depth_ro[1u];
    uint min_y = sw_depth_ro[2u];
    uint max_x = sw_depth_ro[3u];
    uint max_y = sw_depth_ro[4u];
    vec2 inv_vp = vec2(1.0) / max(sw_merge_params.thresholds.zw, vec2(1.0));
    float x0 = float(min_x) * inv_vp.x * 2.0 - 1.0;
    float x1 = float(max_x + 1u) * inv_vp.x * 2.0 - 1.0;
    float y_top = 1.0 - float(min_y) * inv_vp.y * 2.0;
    float y_bot = 1.0 - float(max_y + 1u) * inv_vp.y * 2.0;

    uint vid = uint(gl_VertexIndex);
    float px = ((vid == 1u) || (vid == 2u) || (vid == 4u)) ? x1 : x0;
    float py = ((vid == 2u) || (vid == 4u) || (vid == 5u)) ? y_top : y_bot;
    gl_Position = vec4(px, py, 0.0, 1.0);
}
#endif

#ifdef ENTRY_sw_merge_fs
layout(set = 0, binding = 10) uniform utexture2D sw_vis_sampled;
layout(std140, set = 0, binding = 11) uniform SwMergePrepassUniform {
    mat4 clip;
    vec4 eye; // xyz position, w debug view
    vec4 parallel;
    vec4 grad_scale;
} sw_merge_prepass;

layout(location = 0) out uvec2 o_vis;
#ifdef VELA_MATERIALS
layout(location = 1) out uvec4 o_surface;
#endif

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    if (px.x < 0 || px.y < 0 || uint(px.x) >= sw_merge_params.dims.x || uint(px.y) >= sw_merge_params.dims.y) {
        discard;
    }
    uint idx = sw_merge_params.buf_layout.z + uint(px.y) * sw_merge_params.dims.x + uint(px.x);
    uint z_u = sw_depth_ro[idx];
    if (z_u == 0u) {
        discard;
    }
    gl_FragDepth = uintBitsToFloat(z_u);
    uvec4 vis_pack = texelFetch(sw_vis_sampled, px, 0);
    uint meta = (sw_merge_prepass.eye.w == 9.0) ? vis_pack.w : vis_pack.x;
    o_vis = uvec2(meta, vis_pack.y);
#ifdef VELA_MATERIALS
    uint face = vis_pack.z;
    o_surface = uvec4(
        0x00ffffffu | ((face & 0xff00u) << 16u),
        0x3c003c00u,
        0x3c003c00u,
        0x3c003c00u
    );
#endif
}
#endif
