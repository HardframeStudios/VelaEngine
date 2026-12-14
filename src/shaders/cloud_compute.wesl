// QAVR v3 Compute Stage:
// 1. Instance-level frustum culling & area-conserving stochastic prefix LOD -> 128-particle WorkTiles
// 2. Indirect workgroup expansion (`dispatch_workgroups_indirect`) over shared templates
// 3. Unlimited-particle RGB555 + 17-bit rounded IEEE Reverse-Z compute micro-splatting (`<= split_px`)
//    with deterministic PCG32 sub-pixel coverage, macro ray-sphere compaction, and GTO orbital culling.

import package::cloud_common::{
    CloudFrame,
    CloudInstance,
    Sphere,
    axis_bounds,
    pack_depth_z17,
    pack_micro_vis,
    pack_rgb555,
    shade_pbr,
    subpixel_hash,
    transform_cloud_point,
};

struct WorkTile {
    inst_idx: u32,
    start: u32,
    count: u32, // high 16 bits: pinned lanes, low 16 bits: active lanes
    boost_bits: u32,
}

@group(0) @binding(0) var<uniform> frame: CloudFrame;
@group(0) @binding(1) var<storage, read> template_spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> instances: array<CloudInstance>;
// 24 u32s (96 bytes):
// [0..4]   macro_draw_indirect    : (4 verts = TriangleStrip quad, instance_count, 0, 0)
// [4..8]   micro_draw_indirect    : (3 verts = fullscreen tri, 0 or 1, 0, 0)
// [8..12]  work_dispatch_indirect : (workgroup_x = clamped tiles, 1, 1, 0)
// [12]     batch_tile_count
// [13]     stat_micro_splats
// [14]     stat_instances_visible
// [15]     stat_instances_culled
// [16]     stat_particles_scheduled
// [17]     stat_work_tiles
// [18]     stat_orbital_overflow
// [19]     stat_macro_overflow
// [20..24] orbital_draw_indirect  : (4 verts = TriangleStrip quad, orbital_count, 0, 0)
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> work_tiles: array<WorkTile>;
@group(0) @binding(5) var<storage, read_write> macro_spheres: array<Sphere>;
@group(0) @binding(6) var<storage, read_write> micro_vis: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> orbital_spheres: array<Sphere>;

const MACRO_INST: u32 = 1u;
const MICRO_INST: u32 = 5u;
const WORK_DISPATCH_X: u32 = 8u;
const BATCH_TILES: u32 = 12u;
const STAT_MICRO: u32 = 13u;
const STAT_INST_VIS: u32 = 14u;
const STAT_INST_CULLED: u32 = 15u;
const STAT_PARTICLES: u32 = 16u;
const STAT_WORK_TILES: u32 = 17u;
const STAT_ORBITAL_OVERFLOW: u32 = 18u;
const STAT_MACRO_OVERFLOW: u32 = 19u;
const ORBITAL_INST: u32 = 21u;
const STAT_TILE_OVERFLOW: u32 = 24u;

var<workgroup> wg_micro_count: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn reset_frame(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&state[0u], 4u); // macro quad TriangleStrip
        atomicStore(&state[MACRO_INST], 0u);
        atomicStore(&state[2u], 0u);
        atomicStore(&state[3u], 0u);
        atomicStore(&state[4u], 3u); // micro fullscreen triangle
        atomicStore(&state[MICRO_INST], 0u);
        atomicStore(&state[6u], 0u);
        atomicStore(&state[7u], 0u);
        atomicStore(&state[WORK_DISPATCH_X], 0u);
        atomicStore(&state[9u], 1u);
        atomicStore(&state[10u], 1u);
        atomicStore(&state[11u], 0u);
        atomicStore(&state[BATCH_TILES], 0u);
        atomicStore(&state[STAT_MICRO], 0u);
        atomicStore(&state[STAT_INST_VIS], 0u);
        atomicStore(&state[STAT_INST_CULLED], 0u);
        atomicStore(&state[STAT_PARTICLES], 0u);
        atomicStore(&state[STAT_WORK_TILES], 0u);
        atomicStore(&state[STAT_ORBITAL_OVERFLOW], 0u);
        atomicStore(&state[STAT_MACRO_OVERFLOW], 0u);
        atomicStore(&state[20u], 4u); // orbital quad TriangleStrip
        atomicStore(&state[ORBITAL_INST], 0u);
        atomicStore(&state[22u], 0u);
        atomicStore(&state[23u], 0u);
        atomicStore(&state[STAT_TILE_OVERFLOW], 0u);
        atomicStore(&state[25u], 0u);
        atomicStore(&state[26u], 0u);
        atomicStore(&state[27u], 0u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn reset_batch_tiles(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&state[BATCH_TILES], 0u);
        atomicStore(&state[WORK_DISPATCH_X], 0u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn classify_instances(@builtin(global_invocation_id) gid: vec3u) {
    let local_id = gid.x;
    let inst_count = frame.batch_u.y;
    if local_id >= inst_count {
        return;
    }
    let inst_idx = frame.batch_u.x + local_id;
    let inst = instances[inst_idx];
    let abs_scale = abs(inst.pos_scale.w);
    let r_world = frame.batch_bounds.w * abs_scale;
    let w_center = transform_cloud_point(inst, frame.batch_bounds.xyz);
    let c_view = (frame.view * vec4f(w_center, 1.0)).xyz;
    let cz = -c_view.z;
    let near_z = frame.viewport.z;
    let far_z = frame.viewport.w;

    if r_world <= 0.0 || cz + r_world <= near_z || cz - r_world >= far_z {
        atomicAdd(&state[STAT_INST_CULLED], 1u);
        return;
    }

    let is_ortho = frame.tuning.w > 0.5;
    let bx = select(
        axis_bounds(c_view.x, cz, r_world, near_z) * frame.proj_params.x,
        vec2f(c_view.x - r_world, c_view.x + r_world) * frame.proj_params.x,
        is_ortho,
    );
    let by = select(
        axis_bounds(c_view.y, cz, r_world, near_z) * frame.proj_params.y,
        vec2f(c_view.y - r_world, c_view.y + r_world) * frame.proj_params.y,
        is_ortho,
    );
    let w = frame.viewport.x;
    let h = frame.viewport.y;
    let px0 = (bx.x * 0.5 + 0.5) * w;
    let px1 = (bx.y * 0.5 + 0.5) * w;
    let py0 = (0.5 - by.y * 0.5) * h;
    let py1 = (0.5 - by.x * 0.5) * h;
    if px1 < 0.0 || px0 >= w || py1 < 0.0 || py0 >= h {
        atomicAdd(&state[STAT_INST_CULLED], 1u);
        return;
    }

    let diam_px = select(
        r_world * frame.proj_params.y * h / max(cz, near_z),
        r_world * frame.proj_params.y * h,
        is_ortho,
    );

    let total = frame.batch_u.z;
    let pin_total = min(frame.batch_u.w, total);
    let shell_total = total - pin_total;
    let lod_density = frame.tuning.y;

    var pin_n = pin_total;
    var shell_n = shell_total;
    var boost = 1.0;

    if lod_density > 0.0 && diam_px < 240.0 {
        if pin_total == 0u {
            pin_n = 0u;
        } else if diam_px > 54.0 {
            pin_n = pin_total;
        } else if diam_px > 16.0 {
            pin_n = min(pin_total, 16u);
        } else {
            pin_n = 1u;
        }
        if shell_total == 0u {
            shell_n = 0u;
        } else {
            let want = u32(lod_density * diam_px * diam_px);
            shell_n = clamp(want, min(12u, shell_total), shell_total);
        }
        if shell_n > 0u && shell_n < shell_total {
            boost = clamp(sqrt(f32(shell_total) / f32(shell_n)), 1.0, 2.5);
        }
    }

    // Pack both spans into 128-lane work tiles matching modern GPU wavefront occupancy.
    let count = pin_n + shell_n;
    let num_tiles = (count + 127u) / 128u;
    let base = atomicAdd(&state[BATCH_TILES], num_tiles);
    atomicAdd(&state[STAT_INST_VIS], 1u);
    atomicAdd(&state[STAT_PARTICLES], count);
    atomicAdd(&state[STAT_WORK_TILES], num_tiles);
    for (var t = 0u; t < num_tiles; t++) {
        let dst = base + t;
        if dst < frame.config.z {
            let start = t * 128u;
            let n = min(128u, count - start);
            let pins = min(128u, max(pin_n, start) - start);
            let first = select(start + (pin_total - pin_n), start, pins > 0u);
            work_tiles[dst] = WorkTile(inst_idx, first, (pins << 16u) | n, bitcast<u32>(boost));
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn prepare_work_dispatch(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        let emitted = atomicLoad(&state[BATCH_TILES]);
        if emitted > frame.config.z {
            atomicAdd(&state[STAT_TILE_OVERFLOW], emitted - frame.config.z);
        }
        atomicStore(&state[WORK_DISPATCH_X], min(emitted, frame.config.z));
    }
}

@compute @workgroup_size(128, 1, 1)
fn expand_cull_and_splat(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    if lid == 0u {
        atomicStore(&wg_micro_count, 0u);
    }
    workgroupBarrier();

    let tile = work_tiles[wid.x];
    if lid < (tile.count & 0xffffu) {
        let inst = instances[tile.inst_idx];
        let pins = tile.count >> 16u;
        let shell_start = max(frame.batch_u.w, tile.start);
        let idx = select(shell_start + lid - pins, tile.start + lid, lid < pins);
        let s_local = template_spheres[idx];
        let abs_scale = abs(inst.pos_scale.w);
        let boost = select(bitcast<f32>(tile.boost_bits), 1.0, lid < pins);
        let raw_r = s_local.center_radius.w;
        let r_core = max(raw_r, 0.0) * abs_scale * boost;
        let orb_op = (s_local.orbital >> 8u) & 0xFFu;
        let orb_kind = (s_local.orbital >> 16u) & 0xFu;
        let has_orbital = orb_op > 0u && orb_kind != 0u;

        if r_core > 0.0 || has_orbital {
            let w_pos = transform_cloud_point(inst, s_local.center_radius.xyz);
            let c_view = (frame.view * vec4f(w_pos, 1.0)).xyz;
            let cz = -c_view.z;
            let near_z = frame.viewport.z;
            let far_z = frame.viewport.w;
            let is_ortho = frame.tuning.w > 0.5;
            let w = frame.viewport.x;
            let h = frame.viewport.y;

            // Emit volumetric / GTO orbital shell into additive indirect render stream.
            if has_orbital && !is_ortho {
                let ratio = 1.0 + f32(s_local.orbital & 0xFFu) * (1.0 / 16.0);
                let r_outer = select(abs(raw_r), raw_r * ratio, raw_r >= 0.0) * abs_scale * boost;
                if r_outer > 0.0 && cz + r_outer > near_z && cz - r_outer < far_z {
                    let obx = axis_bounds(c_view.x, cz, r_outer, near_z) * frame.proj_params.x;
                    let oby = axis_bounds(c_view.y, cz, r_outer, near_z) * frame.proj_params.y;
                    let opx0 = (obx.x * 0.5 + 0.5) * w;
                    let opx1 = (obx.y * 0.5 + 0.5) * w;
                    let opy0 = (0.5 - oby.y * 0.5) * h;
                    let opy1 = (0.5 - oby.x * 0.5) * h;
                    if opx1 >= 0.0 && opx0 < w && opy1 >= 0.0 && opy0 < h {
                        let oslot = atomicAdd(&state[ORBITAL_INST], 1u);
                        if oslot < frame.extra_u.x {
                            orbital_spheres[oslot] = Sphere(
                                vec4f(w_pos, r_outer),
                                s_local.albedo_roughness,
                                s_local.emission_rg,
                                s_local.emission_b_metallic,
                                s_local.orbital,
                            );
                        } else {
                            atomicMin(&state[ORBITAL_INST], frame.extra_u.x);
                            atomicAdd(&state[STAT_ORBITAL_OVERFLOW], 1u);
                        }
                    }
                }
            }

            if r_core > 0.0 && cz + r_core > near_z && cz - r_core < far_z {
                let bx = select(
                    axis_bounds(c_view.x, cz, r_core, near_z) * frame.proj_params.x,
                    vec2f(c_view.x - r_core, c_view.x + r_core) * frame.proj_params.x,
                    is_ortho,
                );
                let by = select(
                    axis_bounds(c_view.y, cz, r_core, near_z) * frame.proj_params.y,
                    vec2f(c_view.y - r_core, c_view.y + r_core) * frame.proj_params.y,
                    is_ortho,
                );
                let px0 = (bx.x * 0.5 + 0.5) * w;
                let px1 = (bx.y * 0.5 + 0.5) * w;
                let py0 = (0.5 - by.y * 0.5) * h;
                let py1 = (0.5 - by.x * 0.5) * h;

                if px1 >= 0.0 && px0 < w && py1 >= 0.0 && py0 < h {
                    let diam_px = max(px1 - px0, py1 - py0);
                    if diam_px <= frame.tuning.x {
                        let wi = i32(frame.config.x);
                        let hi = i32(frame.config.y);
                        var wrote = false;

                        if diam_px <= 1.0 {
                            // Unbiased deterministic PCG32 area-preserving sub-pixel coverage.
                            let area_px = 0.7853982 * (px1 - px0) * (py1 - py0);
                            if subpixel_hash(tile.inst_idx, idx) < area_px {
                                let cx = clamp(i32(floor(0.5 * (px0 + px1))), 0, wi - 1);
                                let cy = clamp(i32(floor(0.5 * (py0 + py1))), 0, hi - 1);
                                let z_front = max(cz - r_core, near_z);
                                let rev_z = select(
                                    -frame.proj_params.z + frame.proj_params.w / z_front,
                                    frame.proj_params.z * (-z_front) + frame.proj_params.w,
                                    is_ortho,
                                );
                                let z17 = pack_depth_z17(rev_z);
                                let pidx = u32(cy * wi + cx);
                                if ((z17 << 15u) | 0x7FFFu) > atomicLoad(&micro_vis[pidx]) {
                                    let ar = unpack4x8unorm(s_local.albedo_roughness);
                                    let erg = unpack2x16float(s_local.emission_rg);
                                    let ebm = unpack2x16float(s_local.emission_b_metallic);
                                    let v_view = select(normalize(-c_view), vec3f(0.0, 0.0, 1.0), is_ortho);
                                    let n_view = normalize(v_view + frame.sun_view.xyz * 0.25);
                                    let rgb = shade_pbr(
                                        frame.sun_view.xyz,
                                        frame.radiance.rgb,
                                        frame.sky.rgb,
                                        frame.ground.rgb,
                                        frame.inv_view,
                                        ar.rgb,
                                        max(ar.w, 0.08),
                                        vec3f(erg.x, erg.y, ebm.x),
                                        clamp(ebm.y, 0.0, 1.0),
                                        n_view,
                                        v_view,
                                    );
                                    let cand = (z17 << 15u) | pack_rgb555(rgb);
                                    if cand > atomicLoad(&micro_vis[pidx]) {
                                        atomicMax(&micro_vis[pidx], cand);
                                    }
                                    wrote = true;
                                }
                            }
                        } else {
                            let ar = unpack4x8unorm(s_local.albedo_roughness);
                            let erg = unpack2x16float(s_local.emission_rg);
                            let ebm = unpack2x16float(s_local.emission_b_metallic);
                            let base = ar.rgb;
                            let rough = max(ar.w, 0.08);
                            let emission = vec3f(erg.x, erg.y, ebm.x);
                            let metal = clamp(ebm.y, 0.0, 1.0);

                            let x0 = i32(floor(clamp(px0, 0.0, w - 1.0)));
                            let x1 = i32(floor(clamp(px1, 0.0, w - 1.0)));
                            let y0 = i32(floor(clamp(py0, 0.0, h - 1.0)));
                            let y1 = i32(floor(clamp(py1, 0.0, h - 1.0)));
                            let r2 = r_core * r_core;
                            let inv_fx = 1.0 / frame.proj_params.x;
                            let inv_fy = 1.0 / frame.proj_params.y;
                            let inv_w = 1.0 / w;
                            let inv_h = 1.0 / h;
                            let guard = max(w, h) * 9.536743e-7; // 8 f32 epsilons
                            let start = max(vec2i(x0, y0), vec2i(ceil(vec2f(px0, py0) - 0.5 - guard)));
                            let end = min(vec2i(x1, y1), vec2i(floor(vec2f(px1, py1) - 0.5 + guard)));
                            for (var py = start.y; py <= end.y; py++) {
                                let ndc_y = 1.0 - ((f32(py) + 0.5) * inv_h) * 2.0;
                                for (var px = start.x; px <= end.x; px++) {
                                    let ndc_x = ((f32(px) + 0.5) * inv_w) * 2.0 - 1.0;
                                    if is_ortho {
                                        let dx = ndc_x * inv_fx - c_view.x;
                                        let dy = ndc_y * inv_fy - c_view.y;
                                        let discrim = r2 - (dx * dx + dy * dy);
                                        if discrim >= 0.0 {
                                            let dz = sqrt(discrim);
                                            let z0 = c_view.z + dz;
                                            let z1 = c_view.z - dz;
                                            var z_hit = z0;
                                            var n_view = normalize(vec3f(dx, dy, dz));
                                            var valid = -z0 >= near_z;
                                            if !valid && -z1 >= near_z {
                                                z_hit = z1;
                                                n_view = normalize(vec3f(-dx, -dy, dz));
                                                valid = true;
                                            }
                                            if valid {
                                                let rev_z = frame.proj_params.z * z_hit + frame.proj_params.w;
                                                let z17 = pack_depth_z17(rev_z);
                                                let pidx = u32(py * wi + px);
                                                if ((z17 << 15u) | 0x7FFFu) > atomicLoad(&micro_vis[pidx]) {
                                                    let rgb = shade_pbr(
                                                        frame.sun_view.xyz,
                                                        frame.radiance.rgb,
                                                        frame.sky.rgb,
                                                        frame.ground.rgb,
                                                        frame.inv_view,
                                                        base,
                                                        rough,
                                                        emission,
                                                        metal,
                                                        n_view,
                                                        vec3f(0.0, 0.0, 1.0),
                                                    );
                                                    let cand = (z17 << 15u) | pack_rgb555(rgb);
                                                    if cand > atomicLoad(&micro_vis[pidx]) {
                                                        atomicMax(&micro_vis[pidx], cand);
                                                    }
                                                    wrote = true;
                                                }
                                            }
                                        }
                                    } else {
                                        let d = normalize(vec3f(ndc_x * inv_fx, ndc_y * inv_fy, -1.0));
                                        let b = dot(c_view, d);
                                        let o_perp = c_view - b * d;
                                        let discrim = r2 - dot(o_perp, o_perp);
                                        if discrim >= 0.0 {
                                            let s = sqrt(discrim);
                                            let p0 = (b - s) * d;
                                            let z0 = -p0.z;
                                            var p_view = p0;
                                            var z_dist = z0;
                                            var inside = false;
                                            var valid = z0 >= near_z;
                                            if !valid {
                                                let p1 = (b + s) * d;
                                                let z1 = -p1.z;
                                                if z1 >= near_z {
                                                    p_view = p1;
                                                    z_dist = z1;
                                                    inside = true;
                                                    valid = true;
                                                }
                                            }
                                            if valid {
                                                let rev_z = -frame.proj_params.z + frame.proj_params.w / z_dist;
                                                let z17 = pack_depth_z17(rev_z);
                                                let pidx = u32(py * wi + px);
                                                if ((z17 << 15u) | 0x7FFFu) > atomicLoad(&micro_vis[pidx]) {
                                                    let n_raw = select(p_view - c_view, c_view - p_view, inside);
                                                    let n_view = select(-d, normalize(n_raw), dot(n_raw, n_raw) > 1e-10);
                                                    let rgb = shade_pbr(
                                                        frame.sun_view.xyz,
                                                        frame.radiance.rgb,
                                                        frame.sky.rgb,
                                                        frame.ground.rgb,
                                                        frame.inv_view,
                                                        base,
                                                        rough,
                                                        emission,
                                                        metal,
                                                        n_view,
                                                        -d,
                                                    );
                                                    let cand = (z17 << 15u) | pack_rgb555(rgb);
                                                    if cand > atomicLoad(&micro_vis[pidx]) {
                                                        atomicMax(&micro_vis[pidx], cand);
                                                    }
                                                    wrote = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if wrote {
                            atomicAdd(&wg_micro_count, 1u);
                        }
                    } else {
                        let slot = atomicAdd(&state[MACRO_INST], 1u);
                        if slot < frame.config.w {
                            macro_spheres[slot] = Sphere(
                                vec4f(w_pos, r_core),
                                s_local.albedo_roughness,
                                s_local.emission_rg,
                                s_local.emission_b_metallic,
                                s_local.orbital,
                            );
                        } else {
                            atomicMin(&state[MACRO_INST], frame.config.w);
                            atomicAdd(&state[STAT_MACRO_OVERFLOW], 1u);
                        }
                    }
                }
            }
        }
    }

    workgroupBarrier();
    if lid == 0u {
        let mc = atomicLoad(&wg_micro_count);
        if mc > 0u {
            atomicAdd(&state[STAT_MICRO], mc);
            if atomicLoad(&state[MICRO_INST]) == 0u {
                atomicStore(&state[MICRO_INST], 1u);
            }
        }
    }
}
