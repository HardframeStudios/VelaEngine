// Stage 2 GPU-driven cluster frustum & two-phase Hi-Z occlusion culling with
// zero-inverse local-space frustum planes, 1-RCP algebraic Mara-McGuire sphere Hi-Z,
// O(1) firstLeadingBit mip selection, and compact Pass-1 reject queues.

import package::common::instance_row;

struct ClusterCullParams {
    clip: mat4x4f,
    hiz_clip: mat4x4f,
    hiz_view: mat4x4f,
    planes: array<vec4f, 6>,
    // (p00, p11, p22, p32) of the Hi-Z camera projection matrix.
    hiz_proj_info: vec4f,
    // (z_near, is_ortho, 0, 0) of the Hi-Z camera.
    hiz_near_ortho: vec4f,
    // (width, height, mip_levels, 0) of the Hi-Z source depth.
    hiz_size: vec4f,
    // (total_clusters, job_count, flags, max_vis_clusters)
    // flags: bit 0 = is_late, bit 1 = test_hiz, bit 2 = record_stats, bit 3 = prev_valid
    state: vec4u,
}

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}

struct GpuClusterMeta {
    center_radius: vec4f,
    half_xy_f16: u32,
    half_z_tris_flags: u32,
    vert_offset: u32,
    tri_offset: u32,
    cone: u32,
    self_error: f32,
    parent_error: f32,
    group_id: u32,
}

@group(0) @binding(0) var<uniform> params: ClusterCullParams;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> cluster_meta: array<GpuClusterMeta>;
// Each job: (packed_row, cluster_offset | (two_sided << 31), cluster_count, prefix_end).
@group(0) @binding(3) var<storage, read> jobs: array<vec4u>;
// Visible clusters: (packed row, vertex offset, triangle offset | sidedness, packed counts).
@group(0) @binding(4) var<storage, read_write> vis_clusters: array<vec4u>;
// Compact queue of Pass-0 HZB-occluded global cluster IDs for Pass 1.
@group(0) @binding(5) var<storage, read_write> reject_clusters: array<u32>;
// 28 u32 unified Early+Late control block (112 bytes):
//   [0..2]   early compact_dispatch (offset 0)
//   [4..6]   reject cull_late_dispatch (offset 16)
//   [8..12]  early DrawIndexedIndirectArgs (offset 32)
//   [14]     early_vis_count
//   [15]     reject_count
//   [16..18] late compact_dispatch (offset 64)
//   [20..24] late DrawIndexedIndirectArgs (offset 80)
//   [26]     late_vis_count
@group(0) @binding(6) var<storage, read_write> ctrl: array<atomic<u32>>;
// Shared occlusion stats: [early_drawn, late_drawn, candidates, 0].
@group(0) @binding(7) var<storage, read_write> stats_counts: array<atomic<u32>>;
@group(0) @binding(8) var pyramid: texture_2d<f32>;

fn find_job(global_idx: u32, job_count: u32) -> u32 {
    if job_count <= 1u {
        return 0u;
    }
    var lo = 0u;
    var hi = job_count - 1u;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if global_idx < jobs[mid].w {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

// Exact zero-inverse local-space frustum test: n_L = M^T n_W, d_L = t . n_W + d_W.
fn cluster_in_frustum_local(inst: Instance, center: vec3f, half: vec3f) -> bool {
    let col_x = vec3f(inst.a.x, inst.b.x, inst.c.x);
    let col_y = vec3f(inst.a.y, inst.b.y, inst.c.y);
    let col_z = vec3f(inst.a.z, inst.b.z, inst.c.z);
    let t = vec3f(inst.a.w, inst.b.w, inst.c.w);
    for (var k = 0u; k < 6u; k = k + 1u) {
        let p = params.planes[k];
        let n = p.xyz;
        let nl = vec3f(dot(col_x, n), dot(col_y, n), dot(col_z, n));
        let dl = dot(t, n) + p.w;
        let dist = dot(nl, center) + dl + dot(abs(nl), half);
        if dist < 0.0 {
            return false;
        }
    }
    return true;
}

// Conservative 1-RCP Mara-McGuire sphere Hi-Z test with O(1) firstLeadingBit mip selection.
fn hidden_sphere_hiz(world_center: vec3f, r_world: f32) -> bool {
    let c_view = (params.hiz_view * vec4f(world_center, 1.0)).xyz;
    let cz = -c_view.z;
    let z_near = params.hiz_near_ortho.x;
    let is_ortho = params.hiz_near_ortho.y > 0.5;
    let p00 = params.hiz_proj_info.x;
    let p11 = params.hiz_proj_info.y;
    let p22 = params.hiz_proj_info.z;
    let p32 = params.hiz_proj_info.w;

    var lo: vec2f;
    var hi: vec2f;
    var nearest: f32;
    if is_ortho {
        lo = (c_view.xy - vec2f(r_world)) * vec2f(p00, p11);
        hi = (c_view.xy + vec2f(r_world)) * vec2f(p00, p11);
        nearest = min(1.0, (-(cz - r_world)) * p22 + p32 + 2e-5);
    } else {
        if cz <= r_world + z_near + 1e-3 {
            return false;
        }
        let czr2 = fma(cz, cz, -r_world * r_world);
        if czr2 <= 1e-6 {
            return false;
        }
        let inv_d = 1.0 / czr2;
        let vx = sqrt(max(fma(c_view.x, c_view.x, czr2), 0.0));
        let vy = sqrt(max(fma(c_view.y, c_view.y, czr2), 0.0));
        let mid = c_view.xy * (cz * inv_d);
        let half_m = vec2f(vx, vy) * (r_world * inv_d);
        let eps = 2e-5;
        let half_safe = fma(half_m, vec2f(1.0 + eps), abs(mid) * eps);
        lo = (mid - half_safe) * vec2f(p00, p11);
        hi = (mid + half_safe) * vec2f(p00, p11);
        nearest = min(1.0, (p32 * (cz + r_world) * inv_d) * (1.0 + eps) - p22 + 2e-5);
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

fn world_sphere_of_cluster(inst: Instance, cmeta: GpuClusterMeta) -> vec4f {
    let c4 = vec4f(cmeta.center_radius.xyz, 1.0);
    let wc = vec3f(dot(inst.a, c4), dot(inst.b, c4), dot(inst.c, c4));
    let col_x = vec3f(inst.a.x, inst.b.x, inst.c.x);
    let col_y = vec3f(inst.a.y, inst.b.y, inst.c.y);
    let col_z = vec3f(inst.a.z, inst.b.z, inst.c.z);
    let xx = dot(col_x, col_x);
    let yy = dot(col_y, col_y);
    let zz = dot(col_z, col_z);
    let xy = abs(dot(col_x, col_y));
    let xz = abs(dot(col_x, col_z));
    let yz = abs(dot(col_y, col_z));
    let stretch = sqrt(min(max(max(xx + xy + xz, xy + yy + yz), xz + yz + zz), xx + yy + zz));
    return vec4f(wc, cmeta.center_radius.w * stretch);
}

@compute @workgroup_size(1)
fn reset_cull() {
    for (var i = 0u; i < 48u; i = i + 1u) {
        atomicStore(&ctrl[i], 0u);
    }
    atomicStore(&ctrl[1], 1u);
    atomicStore(&ctrl[2], 1u);
    atomicStore(&ctrl[5], 1u);
    atomicStore(&ctrl[6], 1u);
    atomicStore(&ctrl[9], 1u);
    atomicStore(&ctrl[17], 1u);
    atomicStore(&ctrl[18], 1u);
    atomicStore(&ctrl[21], 1u);
    atomicStore(&ctrl[29], 1u);
    atomicStore(&ctrl[30], 1u);
    atomicStore(&ctrl[33], 1u);
    atomicStore(&ctrl[34], 1u);
    atomicStore(&ctrl[41], 1u);
    atomicStore(&ctrl[42], 1u);
    atomicStore(&ctrl[45], 1u);
    atomicStore(&ctrl[46], 1u);
}

@compute @workgroup_size(64)
fn cull_clusters_early(@builtin(global_invocation_id) id: vec3u) {
    let idx = id.x;
    if idx >= params.state.x {
        return;
    }
    let j = find_job(idx, params.state.y);
    let job = jobs[j];
    let inst_row = job.x;
    let double_sided = (job.y & 0x80000000u) != 0u;
    let prev_prefix = job.w - job.z;
    let local_c = idx - prev_prefix;
    let cmeta = cluster_meta[(job.y & 0x7fffffffu) + local_c];
    let inst = instances[instance_row(inst_row)];

    let hxy = unpack2x16float(cmeta.half_xy_f16);
    let hz = unpack2x16float(cmeta.half_z_tris_flags & 0xFFFFu).x;
    let half = vec3f(hxy.x, hxy.y, hz);
    if !cluster_in_frustum_local(inst, cmeta.center_radius.xyz, half) {
        return;
    }

    let flags = params.state.z;
    let test_hiz = (flags & 2u) != 0u;
    let record_stats = (flags & 4u) != 0u;
    let prev_valid = (flags & 8u) != 0u;

    if record_stats {
        atomicAdd(&stats_counts[2], 1u);
    }

    if test_hiz && prev_valid {
        let ws = world_sphere_of_cluster(inst, cmeta);
        if hidden_sphere_hiz(ws.xyz, ws.w) {
            let rslot = atomicAdd(&ctrl[15], 1u);
            if rslot < params.state.w {
                reject_clusters[rslot] = idx;
            }
            return;
        }
    }

    let vslot = atomicAdd(&ctrl[14], 1u);
    if vslot < params.state.w {
        let counts = cmeta.half_z_tris_flags >> 16u;
        vis_clusters[vslot] = vec4u(
            inst_row,
            cmeta.vert_offset,
            cmeta.tri_offset | select(0u, 0x80000000u, double_sided),
            counts,
        );
    }
    if record_stats {
        atomicAdd(&stats_counts[0], 1u);
    }
}

@compute @workgroup_size(64)
fn cull_clusters_late(@builtin(global_invocation_id) id: vec3u) {
    let r = id.x;
    let rcount = min(atomicLoad(&ctrl[15]), params.state.w);
    if r >= rcount {
        return;
    }
    let idx = reject_clusters[r];
    let j = find_job(idx, params.state.y);
    let job = jobs[j];
    let inst_row = job.x;
    let double_sided = (job.y & 0x80000000u) != 0u;
    let prev_prefix = job.w - job.z;
    let local_c = idx - prev_prefix;
    let cmeta = cluster_meta[(job.y & 0x7fffffffu) + local_c];
    let inst = instances[instance_row(inst_row)];

    let ws = world_sphere_of_cluster(inst, cmeta);
    if hidden_sphere_hiz(ws.xyz, ws.w) {
        return;
    }

    let vslot = atomicAdd(&ctrl[26], 1u);
    if vslot < params.state.w {
        let counts = cmeta.half_z_tris_flags >> 16u;
        vis_clusters[vslot] = vec4u(
            inst_row,
            cmeta.vert_offset,
            cmeta.tri_offset | select(0u, 0x80000000u, double_sided),
            counts,
        );
    }
    if (params.state.z & 4u) != 0u {
        atomicAdd(&stats_counts[1], 1u);
    }
}

@compute @workgroup_size(1)
fn prepare_early_compact() {
    let vis_count = min(atomicLoad(&ctrl[14]), params.state.w);
    atomicStore(&ctrl[14], vis_count);
    let dx = min(vis_count, 65535u);
    let dy = select(1u, (vis_count + 65534u) / 65535u, vis_count > 0u);
    atomicStore(&ctrl[0], dx);
    atomicStore(&ctrl[1], dy);
    atomicStore(&ctrl[2], 1u);

    let rcount = min(atomicLoad(&ctrl[15]), params.state.w);
    atomicStore(&ctrl[15], rcount);
    atomicStore(&ctrl[4], (rcount + 63u) / 64u);
    atomicStore(&ctrl[5], 1u);
    atomicStore(&ctrl[6], 1u);
}

@compute @workgroup_size(1)
fn prepare_late_compact() {
    let vis_count = min(atomicLoad(&ctrl[26]), params.state.w);
    atomicStore(&ctrl[26], vis_count);
    let dx = min(vis_count, 65535u);
    let dy = select(1u, (vis_count + 65534u) / 65535u, vis_count > 0u);
    atomicStore(&ctrl[16], dx);
    atomicStore(&ctrl[17], dy);
    atomicStore(&ctrl[18], 1u);
}
