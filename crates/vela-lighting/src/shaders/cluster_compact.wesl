// GPU triangle-level clip, Olano-Greer 0-division homogeneous backface/zero-area,
// and 1/256-pixel sample-center small-triangle culling with cooperative shared-memory
// vertex transform caching and indexed virtual-cluster compaction.
// Dispatched via `dispatch_workgroups_indirect` (1 workgroup of 128 threads per visible cluster).
// Emits `(vis_slot << 9u) | local_v` indices so one `draw_indexed_indirect` call
// hits the GPU hardware post-transform vertex cache (~0.65 VS invocations/tri).

import package::common::instance_row;

struct CompactParams {
    clip: mat4x4f,
    // xy = target width/height in pixels (or shadow map texels), zw = unused
    viewport: vec4f,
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

var<workgroup> wg_clip: array<vec4f, 384>;
var<workgroup> wg_used: array<atomic<u32>, 12>;
var<workgroup> wg_bits: array<atomic<u32>, 4>;
var<workgroup> wg_base: u32;

fn load_clip_pos_q(inst: Instance, qoff: u32, origin: vec3f, q: f32, local_v: u32) -> vec4f {
    let pv = qoff + 4u + local_v * 3u;
    let w0 = cluster_verts[pv];
    let w1 = cluster_verts[pv + 1u];
    let dx = f32(w0 & 0x1FFFFFu);
    let dy = f32((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
    let dz = f32((w1 >> 10u) & 0x1FFFFFu);
    let vp = fma(vec3f(dx, dy, dz), vec3f(q), origin);
    let p4 = vec4f(vp, 1.0);
    let world = vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    return params.clip * vec4f(world, 1.0);
}

fn load_clip_pos_raw(inst: Instance, vert_off: u32, local_v: u32) -> vec4f {
    let gv = cluster_verts[vert_off + local_v] * 6u;
    let vp = vec3f(pool_verts[gv], pool_verts[gv + 1u], pool_verts[gv + 2u]);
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
    if tid < 12u {
        atomicStore(&wg_used[tid], 0u);
    }
    if tid < 4u {
        atomicStore(&wg_bits[tid], 0u);
    }
    workgroupBarrier();

    var vis = vec4u(0u);
    var tri_count = 0u;
    var double_sided = true;
    var v0 = 0u;
    var v1 = 0u;
    var v2 = 0u;
    var active_tri = false;
    if in_range {
        vis = vis_clusters[vis_slot];
        tri_count = vis.w & 255u;
        double_sided = (vis.w & 256u) != 0u;
        if tid < tri_count {
            active_tri = true;
            let pt = cluster_tris[vis.z + tid];
            v0 = pt & 511u;
            v1 = (pt >> 9u) & 511u;
            v2 = (pt >> 18u) & 511u;
            if v0 < 384u {
                atomicOr(&wg_used[v0 >> 5u], 1u << (v0 & 31u));
            }
            if v1 < 384u {
                atomicOr(&wg_used[v1 >> 5u], 1u << (v1 & 31u));
            }
            if v2 < 384u {
                atomicOr(&wg_used[v2 >> 5u], 1u << (v2 & 31u));
            }
        }
    }
    workgroupBarrier();

    if in_range {
        let inst = instances[instance_row(vis.x)];
        let is_quant = (vis.y & 0x80000000u) != 0u;
        let qoff = vis.y & 0x7FFFFFFFu;
        var origin = vec3f(0.0);
        var q = 0.0;
        if is_quant {
            origin = vec3f(
                bitcast<f32>(cluster_verts[qoff]),
                bitcast<f32>(cluster_verts[qoff + 1u]),
                bitcast<f32>(cluster_verts[qoff + 2u]),
            );
            q = bitcast<f32>(cluster_verts[qoff + 3u]);
        }
        let max_v = select(384u, 256u, is_quant);
        for (var k = tid; k < max_v; k = k + 128u) {
            if (atomicLoad(&wg_used[k >> 5u]) & (1u << (k & 31u))) != 0u {
                if is_quant {
                    wg_clip[k] = load_clip_pos_q(inst, qoff, origin, q, k);
                } else {
                    wg_clip[k] = load_clip_pos_raw(inst, vis.y, k);
                }
            }
        }
    }
    workgroupBarrier();

    var keep = false;
    if active_tri && v0 < 384u && v1 < 384u && v2 < 384u {
        let c0 = wg_clip[v0];
        let c1 = wg_clip[v1];
        let c2 = wg_clip[v2];
        // Stage A: Exact 6-plane homogeneous trivial-reject (100% bit-exact with hardware clipping).
        let out_w = (c0.w <= 0.0) && (c1.w <= 0.0) && (c2.w <= 0.0);
        let out_l = (c0.x < -c0.w) && (c1.x < -c1.w) && (c2.x < -c2.w);
        let out_r = (c0.x > c0.w) && (c1.x > c1.w) && (c2.x > c2.w);
        let out_b = (c0.y < -c0.w) && (c1.y < -c1.w) && (c2.y < -c2.w);
        let out_t = (c0.y > c0.w) && (c1.y > c1.w) && (c2.y > c2.w);
        let out_f = (c0.z < 0.0) && (c1.z < 0.0) && (c2.z < 0.0);
        let out_n = (c0.z > c0.w) && (c1.z > c1.w) && (c2.z > c2.w);
        keep = !(out_w || out_l || out_r || out_b || out_t || out_f || out_n);

        // Stage B: Olano & Greer (1997) 0-division homogeneous 3x3 determinant backface & zero-area cull.
        // In +X right, +Y up clip space with w > 0, CCW front-facing triangles have det > 0.
        if keep && c0.w > 0.0 && c1.w > 0.0 && c2.w > 0.0 {
            let det = c0.x * (c1.y * c2.w - c2.y * c1.w)
                - c0.y * (c1.x * c2.w - c2.x * c1.w)
                + c0.w * (c1.x * c2.y - c2.x * c1.y);
            if det == 0.0 || (!double_sided && det < 0.0) {
                keep = false;
            }
        }

        // Stage C: Conservative +/- 1/256-pixel sample-center small-triangle cull (16.8 fixed-point guard).
        if keep && c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6 && params.viewport.x > 0.0 {
            let iw0 = 1.0 / c0.w;
            let iw1 = 1.0 / c1.w;
            let iw2 = 1.0 / c2.w;
            let n0 = c0.xy * iw0;
            let n1 = c1.xy * iw1;
            let n2 = c2.xy * iw2;
            let vp = params.viewport.xy;
            let p0 = (vec2f(n0.x, -n0.y) * 0.5 + 0.5) * vp;
            let p1 = (vec2f(n1.x, -n1.y) * 0.5 + 0.5) * vp;
            let p2 = (vec2f(n2.x, -n2.y) * 0.5 + 0.5) * vp;
            let bmin = min(p0, min(p1, p2));
            let bmax = max(p0, max(p1, p2));
            if ceil(bmin.x - 0.50390625) > floor(bmax.x - 0.49609375)
                || ceil(bmin.y - 0.50390625) > floor(bmax.y - 0.49609375)
            {
                keep = false;
            }
        }

        if keep {
            atomicOr(&wg_bits[tid >> 5u], 1u << (tid & 31u));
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
