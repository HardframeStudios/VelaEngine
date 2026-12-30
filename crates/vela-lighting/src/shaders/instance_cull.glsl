#version 450
// Stage 2 whole-instance batched GPU Hi-Z occlusion culling for non-clustered meshes.
// Compacts visible instance rows per geometry batch so Metal/Vulkan render passes
// issue only `num_batches` indirect draws (e.g. ~12 in Garden) with compact Pass-1 reject queues.

#include "common.glsl"
#include "dispatch.glsl"

layout(std140, set = 0, binding = 0) uniform InstCullParams {
    mat4 hiz_clip;
    vec4 hiz_size;
    // (total_instances, num_batches, flags, max_rejects)
    // flags: bit 0 = is_late, bit 1 = prev_valid, bit 2 = compact commands
    uvec4 state;
    vec4 planes[6];
} params;

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

struct GpuWholeBatch {
    // (first_index, index_count, base_vertex, first_instance)
    uvec4 draw_base;
    // (instance_count, prefix_end, material, 0 or, for a batch with cutouts, 1 + the number of
    // solid batches, which come first)
    uvec4 count_prefix;
    vec4 local_center;
    vec4 local_half;
};

struct DrawArgsAtomic {
    uint index_count;
    uint instance_count;
    uint first_index;
    uint base_vertex;
    uint first_instance;
};

layout(std430, set = 0, binding = 1) readonly buffer InstancesBuf {
    Instance instances[];
};
layout(std430, set = 0, binding = 2) readonly buffer BatchesBuf {
    GpuWholeBatch batches[];
};
layout(std430, set = 0, binding = 3) readonly buffer SrcRowsBuf {
    uint src_rows[];
};
layout(std430, set = 0, binding = 4) buffer OutDrawsBuf {
    DrawArgsAtomic out_draws[];
};
layout(std430, set = 0, binding = 5) buffer OutRowsBuf {
    uint out_rows[];
};
layout(std430, set = 0, binding = 6) buffer RejectInstsBuf {
    uvec2 reject_insts[];
};
// Control + stats block (8 u32, 11 with compaction):
//   [0..2] late_dispatch (x, y, z)
//   [3]    reject_count
//   [4]    early_drawn
//   [5]    late_drawn
//   [6]    candidates
//   [7..8] compact early and late draw counts of solid batches
//   [9..10] the same of batches with cutouts
layout(std430, set = 0, binding = 7) buffer CtrlBuf {
    uint ctrl[];
};
layout(set = 0, binding = 8) uniform texture2D pyramid;
// Indirect arguments of the dispatches that follow, in the layout of `ctrl`.
// Only the single-thread `prepare_*` entries write them, through a bind group
// of their own: the next stage then reads this buffer as its indirect source
// in the same pass, where the block it updates itself cannot serve.
layout(std430, set = 0, binding = 9) buffer DispatchBuf {
    uint dispatch_args[];
};

uint find_batch(uint idx, uint count) {
    if (count <= 1u) {
        return 0u;
    }
    uint lo = 0u;
    uint hi = count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (idx < batches[mid].count_prefix.y) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

bool hidden_aabb_hiz(vec3 center, vec3 half_ext) {
    vec2 lo = vec2(1e30);
    vec2 hi = vec2(-1e30);
    float nearest = 0.0;
    for (uint corner = 0u; corner < 8u; corner = corner + 1u) {
        vec3 corner_sign = vec3(uvec3(corner, corner >> 1u, corner >> 2u) & uvec3(1u)) * 2.0 - 1.0;
        vec4 p = params.hiz_clip * vec4(center + half_ext * corner_sign, 1.0);
        if (p.w <= 1e-4) {
            return false;
        }
        float inv_w = 1.0 / p.w;
        vec3 ndc = p.xyz * inv_w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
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

#ifdef ENTRY_reset_inst_draws
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint b = row_thread(gl_GlobalInvocationID);
    if (b == 0u && (params.state.z & 1u) == 0u) {
        ctrl[0] = 0u;
        ctrl[1] = 1u;
        ctrl[2] = 1u;
        ctrl[3] = 0u;
        ctrl[4] = 0u;
        ctrl[5] = 0u;
        ctrl[6] = params.state.x;
        ctrl[7] = 0u;
        if ((params.state.z & 4u) != 0u) {
            ctrl[8] = 0u;
            ctrl[9] = 0u;
            ctrl[10] = 0u;
        }
    }
    if (b < params.state.y) {
        if ((params.state.z & 4u) != 0u) {
            uint dst = params.state.y + b;
            out_draws[dst].index_count = 0u;
            out_draws[dst].instance_count = 0u;
            out_draws[dst].first_index = 0u;
            out_draws[dst].base_vertex = 0u;
            out_draws[dst].first_instance = 0u;
        }
        uvec4 base = batches[b].draw_base;
        out_draws[b].index_count = base.y;
        out_draws[b].instance_count = 0u;
        out_draws[b].first_index = base.x;
        out_draws[b].base_vertex = base.z;
        out_draws[b].first_instance = base.w;
    }
}
#endif

#ifdef ENTRY_cull_instances_early
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint i = row_thread(gl_GlobalInvocationID);
    if (i >= params.state.x) {
        return;
    }
    uint b = find_batch(i, params.state.y);
    GpuWholeBatch batch = batches[b];
    uint local_idx = i - (batch.count_prefix.y - batch.count_prefix.x);
    uint row = src_rows[batch.draw_base.w + local_idx];

    Instance inst = instances[instance_row(row)];
    vec4 c4 = vec4(batch.local_center.xyz, 1.0);
    vec3 wc = vec3(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
    vec3 h = batch.local_half.xyz;
    // CPU culling encloses all levels. For expensive draws test just this
    // cut's oriented box. Only the current frustum can reject permanently;
    // old depth rejects must still go through the late pass after a camera cut.
    if (batch.draw_base.y >= 1536u) {
        for (int p = 0; p < 6; ++p) {
            vec4 plane = params.planes[p];
            vec3 axis = inst.a.xyz * plane.x + inst.b.xyz * plane.y + inst.c.xyz * plane.z;
            float radius = dot(abs(axis), h);
            float margin = 1e-5 * (1.0 + dot(abs(plane.xyz), abs(wc)) + abs(plane.w));
            if (dot(plane, vec4(wc, 1.0)) < -radius - margin) { return; }
        }
    }
    if ((params.state.z & 2u) != 0u) {
        vec3 wh = vec3(
            abs(inst.a.x) * h.x + abs(inst.a.y) * h.y + abs(inst.a.z) * h.z,
            abs(inst.b.x) * h.x + abs(inst.b.y) * h.y + abs(inst.b.z) * h.z,
            abs(inst.c.x) * h.x + abs(inst.c.y) * h.y + abs(inst.c.z) * h.z
        );
        if (hidden_aabb_hiz(wc, wh)) {
            uint rslot = atomicAdd(ctrl[3], 1u);
            if (rslot < params.state.w) {
                reject_insts[rslot] = uvec2(b, row);
            }
            return;
        }
    }

    uint slot_off = atomicAdd(out_draws[b].instance_count, 1u);
    uint dst = batch.draw_base.w + slot_off;
    out_rows[dst] = row;
    atomicAdd(ctrl[4], 1u);
}
#endif

#ifdef ENTRY_prepare_inst_late
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint rcount = min(ctrl[3], params.state.w);
    ctrl[3] = rcount;
    uvec3 late_rows = dispatch_rows((rcount + 63u) / 64u);
    ctrl[0] = late_rows.x;
    ctrl[1] = late_rows.y;
    ctrl[2] = late_rows.z;
    dispatch_args[0] = late_rows.x;
    dispatch_args[1] = late_rows.y;
    dispatch_args[2] = late_rows.z;
}
#endif

#ifdef ENTRY_cull_instances_late
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint r = row_thread(gl_GlobalInvocationID);
    uint rcount = min(ctrl[3], params.state.w);
    if (r >= rcount) {
        return;
    }
    uvec2 item = reject_insts[r];
    uint b = item.x;
    uint row = item.y;
    GpuWholeBatch batch = batches[b];
    Instance inst = instances[instance_row(row)];
    vec4 c4 = vec4(batch.local_center.xyz, 1.0);
    vec3 wc = vec3(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
    vec3 h = batch.local_half.xyz;
    vec3 wh = vec3(
        abs(inst.a.x) * h.x + abs(inst.a.y) * h.y + abs(inst.a.z) * h.z,
        abs(inst.b.x) * h.x + abs(inst.b.y) * h.y + abs(inst.b.z) * h.z,
        abs(inst.c.x) * h.x + abs(inst.c.y) * h.y + abs(inst.c.z) * h.z
    );
    if (hidden_aabb_hiz(wc, wh)) {
        return;
    }
    uint slot_off = atomicAdd(out_draws[b].instance_count, 1u);
    uint dst = batch.draw_base.w + slot_off;
    out_rows[dst] = row;
    atomicAdd(ctrl[5], 1u);
}
#endif

#ifdef ENTRY_compact_inst_draws
// Stable rank sort within 64-command tiles. One global allocation per tile;
// source and destination ranges are disjoint, including the partial last tile.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
// (material, live instances, solid or cutout)
shared uvec3 material_live[64];
shared uint tile_base[2];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint b = row_thread(gl_GlobalInvocationID);
    uint count = 0u;
    uint key = 0u;
    uint region = 0u;
    if (b < params.state.y) {
        count = atomicAdd(out_draws[b].instance_count, 0u);
        key = batches[b].count_prefix.z;
        region = batches[b].count_prefix.w;
    }
    uint kind = min(region, 1u);
    material_live[lane] = uvec3(key, count, kind);
    barrier();
    uint rank = 0u;
    uvec2 live = uvec2(0u);
    for (uint i = 0u; i < 64u; ++i) {
        uvec3 other = material_live[i];
        if (other.y != 0u) {
            live += uvec2(1u - other.z, other.z);
            if (other.z == kind && (other.x < key || (other.x == key && i < lane))) { rank++; }
        }
    }
    if (lane == 0u) {
        uint late = params.state.z & 1u;
        tile_base[0] = atomicAdd(ctrl[7u + late], live.x);
        tile_base[1] = atomicAdd(ctrl[9u + late], live.y);
    }
    barrier();
    if (count != 0u) {
        uint dst = params.state.y + tile_base[kind] + rank + (region - kind);
        uvec4 base = batches[b].draw_base;
        out_draws[dst].index_count = base.y;
        out_draws[dst].instance_count = count;
        out_draws[dst].first_index = base.x;
        out_draws[dst].base_vertex = base.z;
        out_draws[dst].first_instance = base.w;
    }
}
#endif
