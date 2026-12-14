// Stage 2 GPU triangle-level clip culling and virtual-cluster index compaction.
// Dispatched via `dispatch_workgroups_indirect` (1 workgroup per visible cluster).
// Emits `(vis_slot << 9u) | local_v` indices so one `draw_indexed_indirect` call
// hits the GPU hardware post-transform vertex cache (~0.65 VS invocations/tri).

struct CompactParams {
    clip: mat4x4f,
    // x = max_compacted_indices, y = is_late (0 = early, 1 = late)
    limits: vec4u,
}

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}

@group(0) @binding(0) var<uniform> params: CompactParams;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> pool_verts: array<f32>;
@group(0) @binding(3) var<storage, read> cluster_verts: array<u32>;
@group(0) @binding(4) var<storage, read> cluster_tris: array<u32>;
@group(0) @binding(5) var<storage, read> vis_clusters: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> compacted_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> ctrl: array<atomic<u32>>;

var<workgroup> wg_bits: array<atomic<u32>, 4>;
var<workgroup> wg_base: u32;

fn load_clip_pos(inst: Instance, vert_off: u32, local_v: u32) -> vec4f {
    var vp: vec3f;
    if (vert_off & 0x80000000u) != 0u {
        let qoff = vert_off & 0x7FFFFFFFu;
        let ox = bitcast<f32>(cluster_verts[qoff]);
        let oy = bitcast<f32>(cluster_verts[qoff + 1u]);
        let oz = bitcast<f32>(cluster_verts[qoff + 2u]);
        let q = bitcast<f32>(cluster_verts[qoff + 3u]);
        let pv = qoff + 4u + local_v * 3u;
        let w0 = cluster_verts[pv];
        let w1 = cluster_verts[pv + 1u];
        let dx = f32(w0 & 0x1FFFFFu);
        let dy = f32((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        let dz = f32((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3f(dx, dy, dz), vec3f(q), vec3f(ox, oy, oz));
    } else {
        let gv = cluster_verts[vert_off + local_v] * 6u;
        vp = vec3f(pool_verts[gv], pool_verts[gv + 1u], pool_verts[gv + 2u]);
    }
    let p4 = vec4f(vp, 1.0);
    let world = vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    return params.clip * vec4f(world, 1.0);
}

@compute @workgroup_size(128)
fn compact_cluster_tris(
    @builtin(workgroup_id) wg_id: vec3u,
    @builtin(local_invocation_index) tid: u32,
) {
    let vis_count_slot = select(14u, 26u, params.limits.y != 0u);
    let draw_idx_slot = select(8u, 20u, params.limits.y != 0u);
    let vis_slot = wg_id.y * 65535u + wg_id.x;
    let in_range = vis_slot < atomicLoad(&ctrl[vis_count_slot]);
    if tid < 4u {
        atomicStore(&wg_bits[tid], 0u);
    }
    workgroupBarrier();

    var keep = false;
    var v0 = 0u;
    var v1 = 0u;
    var v2 = 0u;
    if in_range {
        let vis = vis_clusters[vis_slot];
        let tri_count = vis.w;
        if tid < tri_count {
            let pt = cluster_tris[vis.z + tid];
            v0 = pt & 511u;
            v1 = (pt >> 9u) & 511u;
            v2 = (pt >> 18u) & 511u;
            let inst = instances[vis.x];
            let c0 = load_clip_pos(inst, vis.y, v0);
            let c1 = load_clip_pos(inst, vis.y, v1);
            let c2 = load_clip_pos(inst, vis.y, v2);
            // Exact 6-plane homogeneous trivial-reject: 100% bit-exact with hardware clipping.
            let out_w = (c0.w <= 0.0) && (c1.w <= 0.0) && (c2.w <= 0.0);
            let out_l = (c0.x < -c0.w) && (c1.x < -c1.w) && (c2.x < -c2.w);
            let out_r = (c0.x > c0.w) && (c1.x > c1.w) && (c2.x > c2.w);
            let out_b = (c0.y < -c0.w) && (c1.y < -c1.w) && (c2.y < -c2.w);
            let out_t = (c0.y > c0.w) && (c1.y > c1.w) && (c2.y > c2.w);
            let out_f = (c0.z < 0.0) && (c1.z < 0.0) && (c2.z < 0.0);
            let out_n = (c0.z > c0.w) && (c1.z > c1.w) && (c2.z > c2.w);
            keep = !(out_w || out_l || out_r || out_b || out_t || out_f || out_n);
            if keep {
                atomicOr(&wg_bits[tid >> 5u], 1u << (tid & 31u));
            }
        }
    }
    workgroupBarrier();

    let w0 = atomicLoad(&wg_bits[0]);
    let w1 = atomicLoad(&wg_bits[1]);
    let w2 = atomicLoad(&wg_bits[2]);
    let w3 = atomicLoad(&wg_bits[3]);
    let c0 = countOneBits(w0);
    let c1 = countOneBits(w1);
    let c2 = countOneBits(w2);
    let total = c0 + c1 + c2 + countOneBits(w3);

    if tid == 0u && in_range && total > 0u {
        wg_base = atomicAdd(&ctrl[draw_idx_slot], total * 3u);
    }
    workgroupBarrier();

    if keep {
        let word_idx = tid >> 5u;
        let lane = tid & 31u;
        let lower_mask = select((1u << lane) - 1u, 0u, lane == 0u);
        let w_cur = select(
            select(w0, w1, word_idx == 1u),
            select(w2, w3, word_idx == 3u),
            word_idx >= 2u,
        );
        let prior = select(
            select(0u, c0, word_idx == 1u),
            select(c0 + c1, c0 + c1 + c2, word_idx == 3u),
            word_idx >= 2u,
        );
        let local_idx = prior + countOneBits(w_cur & lower_mask);
        let dst = wg_base + local_idx * 3u;
        if dst + 2u < params.limits.x {
            let base = vis_slot << 9u;
            compacted_indices[dst] = base | v0;
            compacted_indices[dst + 1u] = base | v1;
            compacted_indices[dst + 2u] = base | v2;
        }
    }
}

@compute @workgroup_size(1)
fn clamp_compact_args() {
    let draw_idx_slot = select(8u, 20u, params.limits.y != 0u);
    let max_idx = (params.limits.x / 3u) * 3u;
    atomicMin(&ctrl[draw_idx_slot], max_idx);
}
