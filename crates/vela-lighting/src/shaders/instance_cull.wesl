// Stage 2 whole-instance batched GPU Hi-Z occlusion culling for non-clustered meshes.
// Compacts visible instance rows per geometry batch so Metal/Vulkan render passes
// issue only `num_batches` indirect draws (e.g. ~12 in Garden) with compact Pass-1 reject queues.

import package::common::instance_row;

struct InstCullParams {
    hiz_clip: mat4x4f,
    hiz_size: vec4f,
    // (total_instances, num_batches, flags, max_rejects)
    // flags: bit 0 = is_late, bit 1 = prev_valid
    state: vec4u,
}

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}

struct GpuWholeBatch {
    // (first_index, index_count, base_vertex, first_instance)
    draw_base: vec4u,
    // (instance_count, prefix_end, 0, 0)
    count_prefix: vec4u,
    local_center: vec4f,
    local_half: vec4f,
}

struct DrawArgsAtomic {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> params: InstCullParams;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> batches: array<GpuWholeBatch>;
@group(0) @binding(3) var<storage, read> src_rows: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_draws: array<DrawArgsAtomic>;
@group(0) @binding(5) var<storage, read_write> out_rows: array<u32>;
@group(0) @binding(6) var<storage, read_write> reject_insts: array<vec2u>;
// 8 u32 control + stats block:
//   [0..2] late_dispatch (x, y, z)
//   [3]    reject_count
//   [4]    early_drawn
//   [5]    late_drawn
//   [6]    candidates
//   [7]    reserved
@group(0) @binding(7) var<storage, read_write> ctrl: array<atomic<u32>>;
@group(0) @binding(8) var pyramid: texture_2d<f32>;

fn find_batch(idx: u32, count: u32) -> u32 {
    if count <= 1u {
        return 0u;
    }
    var lo = 0u;
    var hi = count - 1u;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if idx < batches[mid].count_prefix.y {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

fn hidden_aabb_hiz(center: vec3f, half: vec3f) -> bool {
    var lo = vec2f(1e30);
    var hi = vec2f(-1e30);
    var nearest = 0.0;
    for (var corner = 0u; corner < 8u; corner = corner + 1u) {
        let sign = vec3f(vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u)) * 2.0 - 1.0;
        let p = params.hiz_clip * vec4f(center + half * sign, 1.0);
        if p.w <= 1e-4 {
            return false;
        }
        let inv_w = 1.0 / p.w;
        let ndc = p.xyz * inv_w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    let size = params.hiz_size.xy;
    let first = (vec2f(lo.x, -hi.y) * 0.5 + 0.5) * size;
    let last = (vec2f(hi.x, -lo.y) * 0.5 + 0.5) * size;
    if any(last < vec2f(0.0)) || any(first >= size) {
        return false;
    }
    let p0 = vec2u(clamp(floor(first), vec2f(0.0), size - 1.0));
    let p1 = vec2u(clamp(floor(last), vec2f(0.0), size - 1.0));
    let levels = max(u32(params.hiz_size.z), 1u);
    let span = max(p1.x - p0.x, p1.y - p0.y);
    var level = select(0u, min(firstLeadingBit(span), levels - 1u), span > 1u);
    if level > 0u && all(((p1 >> vec2u(level)) - (p0 >> vec2u(level))) <= vec2u(1u)) {
        level = level - 1u;
    }
    if level + 1u < levels && any(((p1 >> vec2u(level + 1u)) - (p0 >> vec2u(level + 1u))) > vec2u(1u)) {
        level = level + 1u;
    }
    let edge = textureDimensions(pyramid, level) - vec2u(1u);
    let t0 = min(p0 >> vec2u(level + 1u), edge);
    let t1 = min(p1 >> vec2u(level + 1u), edge);
    let farthest = min(
        min(textureLoad(pyramid, t0, level).r, textureLoad(pyramid, vec2u(t1.x, t0.y), level).r),
        min(textureLoad(pyramid, vec2u(t0.x, t1.y), level).r, textureLoad(pyramid, t1, level).r),
    );
    return nearest < farthest;
}

@compute @workgroup_size(64)
fn reset_inst_draws(@builtin(global_invocation_id) id: vec3u) {
    let b = id.x;
    if b == 0u && (params.state.z & 1u) == 0u {
        atomicStore(&ctrl[0], 0u);
        atomicStore(&ctrl[1], 1u);
        atomicStore(&ctrl[2], 1u);
        atomicStore(&ctrl[3], 0u);
        atomicStore(&ctrl[4], 0u);
        atomicStore(&ctrl[5], 0u);
        atomicStore(&ctrl[6], params.state.x);
        atomicStore(&ctrl[7], 0u);
    }
    if b < params.state.y {
        let base = batches[b].draw_base;
        out_draws[b].index_count = base.y;
        atomicStore(&out_draws[b].instance_count, 0u);
        out_draws[b].first_index = base.x;
        out_draws[b].base_vertex = base.z;
        out_draws[b].first_instance = base.w;
    }
}

@compute @workgroup_size(64)
fn cull_instances_early(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= params.state.x {
        return;
    }
    let b = find_batch(i, params.state.y);
    let batch = batches[b];
    let local_idx = i - (batch.count_prefix.y - batch.count_prefix.x);
    let row = src_rows[batch.draw_base.w + local_idx];

    if (params.state.z & 2u) != 0u {
        let inst = instances[instance_row(row)];
        let c4 = vec4f(batch.local_center.xyz, 1.0);
        let wc = vec3f(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
        let h = batch.local_half.xyz;
        let wh = vec3f(
            abs(inst.a.x) * h.x + abs(inst.a.y) * h.y + abs(inst.a.z) * h.z,
            abs(inst.b.x) * h.x + abs(inst.b.y) * h.y + abs(inst.b.z) * h.z,
            abs(inst.c.x) * h.x + abs(inst.c.y) * h.y + abs(inst.c.z) * h.z,
        );
        if hidden_aabb_hiz(wc, wh) {
            let rslot = atomicAdd(&ctrl[3], 1u);
            if rslot < params.state.w {
                reject_insts[rslot] = vec2u(b, row);
            }
            return;
        }
    }

    let dst = batch.draw_base.w + atomicAdd(&out_draws[b].instance_count, 1u);
    out_rows[dst] = row;
    atomicAdd(&ctrl[4], 1u);
}

@compute @workgroup_size(1)
fn prepare_inst_late() {
    let rcount = min(atomicLoad(&ctrl[3]), params.state.w);
    atomicStore(&ctrl[3], rcount);
    atomicStore(&ctrl[0], (rcount + 63u) / 64u);
    atomicStore(&ctrl[1], 1u);
    atomicStore(&ctrl[2], 1u);
}

@compute @workgroup_size(64)
fn cull_instances_late(@builtin(global_invocation_id) id: vec3u) {
    let r = id.x;
    let rcount = min(atomicLoad(&ctrl[3]), params.state.w);
    if r >= rcount {
        return;
    }
    let item = reject_insts[r];
    let b = item.x;
    let row = item.y;
    let batch = batches[b];
    let inst = instances[instance_row(row)];
    let c4 = vec4f(batch.local_center.xyz, 1.0);
    let wc = vec3f(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
    let h = batch.local_half.xyz;
    let wh = vec3f(
        abs(inst.a.x) * h.x + abs(inst.a.y) * h.y + abs(inst.a.z) * h.z,
        abs(inst.b.x) * h.x + abs(inst.b.y) * h.y + abs(inst.b.z) * h.z,
        abs(inst.c.x) * h.x + abs(inst.c.y) * h.y + abs(inst.c.z) * h.z,
    );
    if hidden_aabb_hiz(wc, wh) {
        return;
    }
    let dst = batch.draw_base.w + atomicAdd(&out_draws[b].instance_count, 1u);
    out_rows[dst] = row;
    atomicAdd(&ctrl[5], 1u);
}
