// Stage 3 & Stage 4 GPU-driven watertight cluster DAG traversal, 1-cluster low-detail
// root shortcut, 64-group macro-BVH tile culling, division-free monotone screen-space
// error cuts, 32-bit `atomicMax` streaming residency with crack-free coarse fallback,
// single-sided normal-cone backface culling, and two-phase 1-RCP Mara-McGuire Hi-Z.

struct DagCullParams {
    clip: mat4x4f,
    hiz_clip: mat4x4f,
    hiz_view: mat4x4f,
    planes: array<vec4f, 6>,
    // xyz = camera world eye (or ortho view dir), w = lod_scale (px / world_unit or 1 / texel_err).
    eye_lod: vec4f,
    // (p00, p11, p22, p32) of the Hi-Z camera projection matrix.
    hiz_proj_info: vec4f,
    // (z_near, is_ortho_hiz, z_near_lod, is_ortho_lod)
    hiz_near_ortho: vec4f,
    // (width, height, mip_levels, 0) of the Hi-Z source depth.
    hiz_size: vec4f,
    // (total_tiles, job_count, flags, max_vis_clusters)
    // flags: bit 0 = is_late, bit 1 = test_hiz, bit 2 = record_stats, bit 3 = prev_valid
    state: vec4u,
    // (frame_stamp, max_cand_groups, max_reject_clusters, reject_offset)
    stream_info: vec4u,
    // (reject_tile_offset, max_reject_tiles, 0, 0)
    tile_reject_info: vec4u,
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

@group(0) @binding(0) var<uniform> params: DagCullParams;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
// Unified DAG hierarchy stream: `GpuDagTile` (4 vec4u) + `GpuDagGroup` (2 vec4u).
@group(0) @binding(2) var<storage, read> dag_hierarchy: array<vec4u>;
@group(0) @binding(3) var<storage, read> cluster_meta: array<GpuClusterMeta>;
// 2 vec4u per DAG instance job:
//   jobs[2*j]     = (instance_row, tile_offset_vec4, tile_count, tile_prefix_end)
//   jobs[2*j + 1] = (group_offset_vec4, residency_offset, group_count, flags: bit0=double_sided)
@group(0) @binding(4) var<storage, read> jobs: array<vec4u>;
// 32-bit group residency: bit 31 = resident (`bits 1..30 = cluster_offset`, `bit 0 = GPU ref bit`),
// bit 31 = 0 -> non-resident (`bits 0..30 = (frame_stamp << 16) | prio` via atomicMax).
@group(0) @binding(5) var<storage, read_write> group_residency: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> vis_clusters: array<vec4u>;
// Dual/Triple work queue (all in one storage buffer to stay <= 8 storage bindings):
//   [0 .. max_cand_groups)                       = Pass-0 / Pass-1 candidate `(job_idx, local_gid)`
//   [reject_offset .. +max_reject_clusters)      = Pass-0 Hi-Z rejected `(cluster_pool_idx, inst_row | ds<<31)`
//   [reject_tile_offset .. +max_reject_tiles)    = Pass-0 Hi-Z rejected `(job_idx, local_tile)`
@group(0) @binding(7) var<storage, read_write> work_queues: array<vec2u>;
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
//   [36..39] dag stats: [early_drawn, late_drawn, candidates, 0] (offset 144)
//   [40..42] cull_dag_tiles_late dispatch (offset 160)
//   [43]     dag_late_cand_group_count
//   [44..46] cut_and_cull_dag_groups_late dispatch (offset 176)
@group(0) @binding(8) var<storage, read_write> ctrl: array<atomic<u32>>;
@group(0) @binding(9) var pyramid: texture_2d<f32>;

fn find_dag_job(global_tile: u32, job_count: u32) -> u32 {
    if job_count <= 1u {
        return 0u;
    }
    var lo = 0u;
    var hi = job_count - 1u;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if global_tile < jobs[mid * 2u].w {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

fn instance_stretch(inst: Instance) -> f32 {
    let col_x = vec3f(inst.a.x, inst.b.x, inst.c.x);
    let col_y = vec3f(inst.a.y, inst.b.y, inst.c.y);
    let col_z = vec3f(inst.a.z, inst.b.z, inst.c.z);
    let xx = dot(col_x, col_x);
    let yy = dot(col_y, col_y);
    let zz = dot(col_z, col_z);
    let xy = abs(dot(col_x, col_y));
    let xz = abs(dot(col_x, col_z));
    let yz = abs(dot(col_y, col_z));
    return sqrt(min(max(max(xx + xy + xz, xy + yy + yz), xz + yz + zz), xx + yy + zz));
}

fn transform_point(inst: Instance, p: vec3f) -> vec3f {
    let p4 = vec4f(p, 1.0);
    return vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
}

fn box_in_frustum_local(inst: Instance, center: vec3f, half: vec3f) -> bool {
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

// Division-free & sqrt-free strictly monotone group refinement test (perspective & ortho).
fn group_refines(inst: Instance, stretch: f32, local_sphere: vec4f, obj_error: f32) -> bool {
    if obj_error >= 1e29 {
        return true;
    }
    if obj_error <= 0.0 {
        return false;
    }
    let scaled_err = obj_error * stretch * params.eye_lod.w;
    if params.hiz_near_ortho.w > 0.5 {
        return scaled_err > 1.0;
    }
    let z_near = params.hiz_near_ortho.z;
    if scaled_err <= z_near {
        return false;
    }
    let wc = transform_point(inst, local_sphere.xyz);
    let wr = local_sphere.w * stretch;
    let diff = wc - params.eye_lod.xyz;
    let d2 = dot(diff, diff);
    let limit = scaled_err + wr;
    return d2 < limit * limit;
}

// Exact local-space conservative single-sided normal-cone backface test (0 divisions, 0 sqrt).
// Handles perspective `+ radius` and arbitrary non-uniform scale / shear via adjugate columns.
fn is_backface_cone(
    inst: Instance,
    world_center: vec3f,
    local_radius: f32,
    cone_packed: u32,
) -> bool {
    let raw_cut = (cone_packed >> 24u) & 0xFFu;
    if raw_cut == 127u {
        return false;
    }
    let u = unpack4x8snorm(cone_packed);
    let cutoff = u.w;
    if cutoff >= 0.99 {
        return false;
    }
    let al2 = dot(u.xyz, u.xyz);
    if al2 <= 1e-8 {
        return false;
    }
    let axis_l = u.xyz * inverseSqrt(al2);
    // Adjugate columns: `adj(A) * w = cx * w.x + cy * w.y + cz * w.z = det(A) * A^{-1} * w`.
    let cx = cross(inst.b.xyz, inst.c.xyz);
    let cy = cross(inst.c.xyz, inst.a.xyz);
    let cz = cross(inst.a.xyz, inst.b.xyz);
    let det = dot(cx, inst.a.xyz);
    if det <= 1e-12 {
        return false;
    }
    if params.hiz_near_ortho.w > 0.5 {
        let adj_d = cx * params.eye_lod.x + cy * params.eye_lod.y + cz * params.eye_lod.z;
        let d2 = dot(adj_d, adj_d);
        if d2 <= 1e-16 {
            return false;
        }
        let proj = dot(adj_d, axis_l);
        return proj > 0.0 && (proj * proj) >= (cutoff * cutoff) * d2;
    }
    let v_w = world_center - params.eye_lod.xyz;
    let adj_v = cx * v_w.x + cy * v_w.y + cz * v_w.z;
    let r_scaled = local_radius * det;
    let proj = dot(adj_v, axis_l) - r_scaled;
    if proj <= 0.0 {
        return false;
    }
    let v2 = dot(adj_v, adj_v);
    return (proj * proj) >= (cutoff * cutoff) * v2;
}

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

// Only missing pages pay for the distance calculation. Rank by projected error
// relative to the pass budget, not by object size (which favors distant ridges).
fn request_group_stream(res_idx: u32, inst: Instance, stretch: f32, sphere: vec4f, error: f32) {
    let stamp = params.stream_info.x & 0x7FFFu;
    if stamp == 0u {
        return;
    }
    var excess = error * stretch * params.eye_lod.w;
    if params.hiz_near_ortho.w < 0.5 {
        let center = transform_point(inst, sphere.xyz);
        let nearest = distance(center, params.eye_lod.xyz) - sphere.w * stretch;
        excess /= max(nearest, max(params.hiz_near_ortho.z, 1e-5));
    }
    let prio = u32(clamp(excess * 64.0, 1.0, 65535.0));
    let req = (stamp << 16u) | prio;
    // Resident entries have bit 31 = 1 (`>= 0x80000000u`), so atomicMax with bit 31 = 0 never corrupts them!
    atomicMax(&group_residency[res_idx], req);
}

@compute @workgroup_size(1)
fn reset_dag_cull() {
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
fn cull_dag_tiles(@builtin(global_invocation_id) id: vec3u) {
    let tid = id.x;
    if tid >= params.state.x {
        return;
    }
    let j = find_dag_job(tid, params.state.y);
    let job0 = jobs[j * 2u];
    let job1 = jobs[j * 2u + 1u];
    let prev_prefix = job0.w - job0.z;
    let local_tile = tid - prev_prefix;
    let inst = instances[job0.x];
    let stretch = instance_stretch(inst);

    // O(1) 1-cluster low-detail root shortcut: if no group below root refines, enqueue ONLY group 0!
    let root_w0 = dag_hierarchy[job1.x];
    let root_w1 = dag_hierarchy[job1.x + 1u];
    let root_sphere = bitcast<vec4f>(root_w0);
    let max_child_err = bitcast<f32>(root_w1.w);
    let shortcut_root = (job1.z <= 1u) || !group_refines(inst, stretch, root_sphere, max_child_err);
    if shortcut_root {
        if local_tile == 0u {
            let base0 = job0.y;
            let t0_c = bitcast<vec3f>(dag_hierarchy[base0 + 1u].xyz);
            let t0_h = bitcast<vec3f>(dag_hierarchy[base0 + 2u].xyz);
            if box_in_frustum_local(inst, t0_c, t0_h) {
                let slot = atomicAdd(&ctrl[27], 1u);
                if slot < params.stream_info.y {
                    work_queues[slot] = vec2u(j, 0u);
                }
            }
        }
        return;
    }

    let base = job0.y + local_tile * 4u;
    let tw0 = dag_hierarchy[base];
    let tw1 = dag_hierarchy[base + 1u];
    let tw2 = dag_hierarchy[base + 2u];
    let tw3 = dag_hierarchy[base + 3u];
    let tile_sphere = bitcast<vec4f>(tw0);
    let tile_aabb_c = bitcast<vec3f>(tw1.xyz);
    let tile_max_err = bitcast<f32>(tw1.w);
    let tile_aabb_h = bitcast<vec3f>(tw2.xyz);

    if !box_in_frustum_local(inst, tile_aabb_c, tile_aabb_h) {
        return;
    }
    if tile_max_err < 1e29 && !group_refines(inst, stretch, tile_sphere, tile_max_err) {
        return;
    }
    let flags = params.state.z;
    if (flags & 10u) == 10u && local_tile > 0u {
        let twc = transform_point(inst, tile_sphere.xyz);
        let twr = tile_sphere.w * stretch;
        if hidden_sphere_hiz(twc, twr) {
            let rslot = atomicAdd(&ctrl[35], 1u);
            if rslot < params.tile_reject_info.y {
                work_queues[params.tile_reject_info.x + rslot] = vec2u(j, local_tile);
            }
            return;
        }
    }
    let g_start = tw3.x;
    let g_count = tw3.y;
    let dst = atomicAdd(&ctrl[27], g_count);
    let max_cands = params.stream_info.y;
    for (var k = 0u; k < g_count; k = k + 1u) {
        if dst + k < max_cands {
            work_queues[dst + k] = vec2u(j, g_start + k);
        }
    }
}

@compute @workgroup_size(1)
fn prepare_dag_groups() {
    let gcount = min(atomicLoad(&ctrl[27]), params.stream_info.y);
    atomicStore(&ctrl[27], gcount);
    // 8 threads per group => 8 groups per 64-thread workgroup.
    atomicStore(&ctrl[28], (gcount + 7u) / 8u);
    atomicStore(&ctrl[29], 1u);
    atomicStore(&ctrl[30], 1u);
}

@compute @workgroup_size(64)
fn cut_and_cull_dag_groups(@builtin(global_invocation_id) id: vec3u) {
    let g_slot = id.x >> 3u;
    let lane = id.x & 7u;
    let total_groups = min(atomicLoad(&ctrl[27]), params.stream_info.y);
    if g_slot >= total_groups {
        return;
    }
    let item = work_queues[g_slot];
    let j = item.x;
    let local_gid = item.y;
    let job0 = jobs[j * 2u];
    let job1 = jobs[j * 2u + 1u];
    let inst = instances[job0.x];
    let stretch = instance_stretch(inst);

    let g_base = job1.x + local_gid * 2u;
    let gw0 = dag_hierarchy[g_base];
    let gw1 = dag_hierarchy[g_base + 1u];
    let g_sphere = bitcast<vec4f>(gw0);
    let g_err = bitcast<f32>(gw1.x);
    let g_clusters = gw1.y;

    let refines = (local_gid == 0u) || group_refines(inst, stretch, g_sphere, g_err);
    if !refines {
        return;
    }

    let res_idx = job1.y + local_gid;
    let res = atomicLoad(&group_residency[res_idx]);
    if (res & 0x80000000u) == 0u {
        if lane == 0u {
            request_group_stream(res_idx, inst, stretch, g_sphere, g_err);
        }
        return;
    }
    if lane == 0u && (res & 1u) == 0u {
        atomicOr(&group_residency[res_idx], 1u);
    }

    let c_pool_base = (res >> 1u) & 0x3FFFFFFFu;
    let double_sided = (job1.w & 1u) != 0u;
    let flags = params.state.z;
    let test_hiz = (flags & 2u) != 0u;
    let record_stats = (flags & 4u) != 0u;
    let prev_valid = (flags & 8u) != 0u;

    for (var c_lane = lane; c_lane < g_clusters; c_lane = c_lane + 8u) {
        let c_idx = c_pool_base + c_lane;
        let cmeta = cluster_meta[c_idx];
        let child_gid = cmeta.group_id;
        if child_gid != 0xFFFFFFFFu {
            let cg_base = job1.x + child_gid * 2u;
            let cgw0 = dag_hierarchy[cg_base];
            let cgw1 = dag_hierarchy[cg_base + 1u];
            let cg_sphere = bitcast<vec4f>(cgw0);
            let cg_err = bitcast<f32>(cgw1.x);
            if group_refines(inst, stretch, cg_sphere, cg_err) {
                let child_res_idx = job1.y + child_gid;
                let child_res = atomicLoad(&group_residency[child_res_idx]);
                if (child_res & 0x80000000u) != 0u {
                    if (child_res & 1u) == 0u {
                        atomicOr(&group_residency[child_res_idx], 1u);
                    }
                    // Finer generating group is resident and refines -> skip coarser cluster.
                    continue;
                }
                // Finer group needed but not yet resident: request it and draw `cmeta` crack-free!
                request_group_stream(child_res_idx, inst, stretch, cg_sphere, cg_err);
            }
        }

        // Exact watertight cut cluster! Run local frustum, backface cone, and Early Hi-Z tests.
        let hxy = unpack2x16float(cmeta.half_xy_f16);
        let hz = unpack2x16float(cmeta.half_z_tris_flags & 0xFFFFu).x;
        if !box_in_frustum_local(inst, cmeta.center_radius.xyz, vec3f(hxy.x, hxy.y, hz)) {
            continue;
        }
        let wc = transform_point(inst, cmeta.center_radius.xyz);
        if !double_sided && is_backface_cone(inst, wc, cmeta.center_radius.w, cmeta.cone) {
            continue;
        }
        if record_stats {
            atomicAdd(&ctrl[38], 1u);
        }
        if test_hiz && prev_valid {
            let wr = cmeta.center_radius.w * stretch;
            if hidden_sphere_hiz(wc, wr) {
                let rslot = atomicAdd(&ctrl[31], 1u);
                if rslot < params.stream_info.z {
                    let row_ds = job0.x | select(0u, 0x80000000u, double_sided);
                    work_queues[params.stream_info.w + rslot] = vec2u(c_idx, row_ds);
                }
                continue;
            }
        }
        let vslot = atomicAdd(&ctrl[14], 1u);
        if vslot < params.state.w {
            let tris = (cmeta.half_z_tris_flags >> 16u) & 255u;
            vis_clusters[vslot] = vec4u(
                job0.x,
                cmeta.vert_offset,
                cmeta.tri_offset,
                tris | select(0u, 256u, double_sided),
            );
        }
        if record_stats {
            atomicAdd(&ctrl[36], 1u);
        }
    }
}

@compute @workgroup_size(1)
fn prepare_dag_early_compact() {
    let vis_count = min(atomicLoad(&ctrl[14]), params.state.w);
    atomicStore(&ctrl[14], vis_count);
    let dx = min(vis_count, 65535u);
    let dy = select(1u, (vis_count + 65534u) / 65535u, vis_count > 0u);
    atomicStore(&ctrl[0], dx);
    atomicStore(&ctrl[1], dy);
    atomicStore(&ctrl[2], 1u);

    let flat_rc = min(atomicLoad(&ctrl[15]), params.state.w);
    atomicStore(&ctrl[15], flat_rc);
    atomicStore(&ctrl[4], (flat_rc + 63u) / 64u);
    atomicStore(&ctrl[5], 1u);
    atomicStore(&ctrl[6], 1u);

    let dag_rc = min(atomicLoad(&ctrl[31]), params.stream_info.z);
    atomicStore(&ctrl[31], dag_rc);
    atomicStore(&ctrl[32], (dag_rc + 63u) / 64u);
    atomicStore(&ctrl[33], 1u);
    atomicStore(&ctrl[34], 1u);

    let tile_rc = min(atomicLoad(&ctrl[35]), params.tile_reject_info.y);
    atomicStore(&ctrl[35], tile_rc);
    atomicStore(&ctrl[40], (tile_rc + 63u) / 64u);
    atomicStore(&ctrl[41], 1u);
    atomicStore(&ctrl[42], 1u);
}

@compute @workgroup_size(64)
fn cull_dag_tiles_late(@builtin(global_invocation_id) id: vec3u) {
    let r = id.x;
    let tcount = min(atomicLoad(&ctrl[35]), params.tile_reject_info.y);
    if r >= tcount {
        return;
    }
    let item = work_queues[params.tile_reject_info.x + r];
    let j = item.x;
    let local_tile = item.y;
    let job0 = jobs[j * 2u];
    let inst = instances[job0.x];
    let stretch = instance_stretch(inst);
    let base = job0.y + local_tile * 4u;
    let tile_sphere = bitcast<vec4f>(dag_hierarchy[base]);
    let tw3 = dag_hierarchy[base + 3u];

    let twc = transform_point(inst, tile_sphere.xyz);
    let twr = tile_sphere.w * stretch;
    if hidden_sphere_hiz(twc, twr) {
        if (params.state.z & 4u) != 0u {
            atomicAdd(&ctrl[38], 1u);
        }
        return;
    }
    let g_start = tw3.x;
    let g_count = tw3.y;
    let dst = atomicAdd(&ctrl[43], g_count);
    let max_cands = params.stream_info.y;
    for (var k = 0u; k < g_count; k = k + 1u) {
        if dst + k < max_cands {
            work_queues[dst + k] = vec2u(j, g_start + k);
        }
    }
}

@compute @workgroup_size(1)
fn prepare_dag_late_groups() {
    let gcount = min(atomicLoad(&ctrl[43]), params.stream_info.y);
    atomicStore(&ctrl[43], gcount);
    atomicStore(&ctrl[44], (gcount + 7u) / 8u);
    atomicStore(&ctrl[45], 1u);
    atomicStore(&ctrl[46], 1u);
}

@compute @workgroup_size(64)
fn cut_and_cull_dag_groups_late(@builtin(global_invocation_id) id: vec3u) {
    let g_slot = id.x >> 3u;
    let lane = id.x & 7u;
    let total_groups = min(atomicLoad(&ctrl[43]), params.stream_info.y);
    if g_slot >= total_groups {
        return;
    }
    let item = work_queues[g_slot];
    let j = item.x;
    let local_gid = item.y;
    let job0 = jobs[j * 2u];
    let job1 = jobs[j * 2u + 1u];
    let inst = instances[job0.x];
    let stretch = instance_stretch(inst);

    let g_base = job1.x + local_gid * 2u;
    let gw0 = dag_hierarchy[g_base];
    let gw1 = dag_hierarchy[g_base + 1u];
    let g_sphere = bitcast<vec4f>(gw0);
    let g_err = bitcast<f32>(gw1.x);
    let g_clusters = gw1.y;

    let refines = (local_gid == 0u) || group_refines(inst, stretch, g_sphere, g_err);
    if !refines {
        return;
    }

    let res_idx = job1.y + local_gid;
    let res = atomicLoad(&group_residency[res_idx]);
    if (res & 0x80000000u) == 0u {
        if lane == 0u {
            request_group_stream(res_idx, inst, stretch, g_sphere, g_err);
        }
        return;
    }
    if lane == 0u && (res & 1u) == 0u {
        atomicOr(&group_residency[res_idx], 1u);
    }

    let c_pool_base = (res >> 1u) & 0x3FFFFFFFu;
    let double_sided = (job1.w & 1u) != 0u;
    let record_stats = (params.state.z & 4u) != 0u;

    for (var c_lane = lane; c_lane < g_clusters; c_lane = c_lane + 8u) {
        let c_idx = c_pool_base + c_lane;
        let cmeta = cluster_meta[c_idx];
        let child_gid = cmeta.group_id;
        if child_gid != 0xFFFFFFFFu {
            let cg_base = job1.x + child_gid * 2u;
            let cgw0 = dag_hierarchy[cg_base];
            let cgw1 = dag_hierarchy[cg_base + 1u];
            let cg_sphere = bitcast<vec4f>(cgw0);
            let cg_err = bitcast<f32>(cgw1.x);
            if group_refines(inst, stretch, cg_sphere, cg_err) {
                let child_res_idx = job1.y + child_gid;
                let child_res = atomicLoad(&group_residency[child_res_idx]);
                if (child_res & 0x80000000u) != 0u {
                    if (child_res & 1u) == 0u {
                        atomicOr(&group_residency[child_res_idx], 1u);
                    }
                    continue;
                }
                request_group_stream(child_res_idx, inst, stretch, cg_sphere, cg_err);
            }
        }

        let hxy = unpack2x16float(cmeta.half_xy_f16);
        let hz = unpack2x16float(cmeta.half_z_tris_flags & 0xFFFFu).x;
        if !box_in_frustum_local(inst, cmeta.center_radius.xyz, vec3f(hxy.x, hxy.y, hz)) {
            continue;
        }
        let wc = transform_point(inst, cmeta.center_radius.xyz);
        if !double_sided && is_backface_cone(inst, wc, cmeta.center_radius.w, cmeta.cone) {
            continue;
        }
        if record_stats {
            atomicAdd(&ctrl[38], 1u);
        }
        let wr = cmeta.center_radius.w * stretch;
        if hidden_sphere_hiz(wc, wr) {
            continue;
        }
        let vslot = atomicAdd(&ctrl[26], 1u);
        if vslot < params.state.w {
            let tris = (cmeta.half_z_tris_flags >> 16u) & 255u;
            vis_clusters[vslot] = vec4u(
                job0.x,
                cmeta.vert_offset,
                cmeta.tri_offset,
                tris | select(0u, 256u, double_sided),
            );
        }
        if record_stats {
            atomicAdd(&ctrl[37], 1u);
        }
    }
}

@compute @workgroup_size(64)
fn cull_dag_late(@builtin(global_invocation_id) id: vec3u) {
    let r = id.x;
    let rcount = min(atomicLoad(&ctrl[31]), params.stream_info.z);
    if r >= rcount {
        return;
    }
    let item = work_queues[params.stream_info.w + r];
    let cmeta = cluster_meta[item.x];
    let inst_row = item.y & 0x7FFFFFFFu;
    let double_sided = (item.y & 0x80000000u) != 0u;
    let inst = instances[inst_row];
    let stretch = instance_stretch(inst);
    let wc = transform_point(inst, cmeta.center_radius.xyz);
    let wr = cmeta.center_radius.w * stretch;
    if hidden_sphere_hiz(wc, wr) {
        return;
    }
    let vslot = atomicAdd(&ctrl[26], 1u);
    if vslot < params.state.w {
        let tris = (cmeta.half_z_tris_flags >> 16u) & 255u;
        vis_clusters[vslot] = vec4u(
            inst_row,
            cmeta.vert_offset,
            cmeta.tri_offset,
            tris | select(0u, 256u, double_sided),
        );
    }
    if (params.state.z & 4u) != 0u {
        atomicAdd(&ctrl[37], 1u);
    }
}

@compute @workgroup_size(1)
fn prepare_dag_late_compact() {
    let vis_count = min(atomicLoad(&ctrl[26]), params.state.w);
    atomicStore(&ctrl[26], vis_count);
    let dx = min(vis_count, 65535u);
    let dy = select(1u, (vis_count + 65534u) / 65535u, vis_count > 0u);
    atomicStore(&ctrl[16], dx);
    atomicStore(&ctrl[17], dy);
    atomicStore(&ctrl[18], 1u);
}
