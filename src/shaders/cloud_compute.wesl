// QAVR v3 Compute Stage:
// 1. Instance-level frustum culling & stochastic prefix LOD -> 256-particle WorkTiles
// 2. Indirect workgroup expansion (`dispatch_workgroups_indirect`) over shared templates
// 3. Unlimited-particle RGB565 + 16-bit IEEE Reverse-Z compute micro-splatting (`<= split_px`)
//    and world-space macro sphere compaction (`> split_px`) for exact ray-sphere quads.

import package::lighting::tonemap;

struct CloudFrame {
    view: mat4x4f,
    inv_view: mat4x4f,
    proj_params: vec4f,   // fx, fy, proj_z, proj_w
    viewport: vec4f,      // width, height, near, far
    sun_view: vec4f,
    radiance: vec4f,
    sky: vec4f,
    ground: vec4f,
    config: vec4u,        // width_u, height_u, max_tiles, max_macro
    batch_u: vec4u,       // instance_offset, instance_count, template_count, pinned_prefix
    batch_bounds: vec4f,  // local bounds center xyz, bounding sphere radius
    tuning: vec4f,        // split_px, lod_density, time_seconds, ortho_flag
}

struct Sphere {
    center_radius: vec4f,
    albedo_roughness: u32,
    emission_rg: u32,
    emission_b_metallic: u32,
    orbital: u32,
}

struct CloudInstance {
    pos_scale: vec4f, // xyz translation, w uniform scale
    rotation: vec4f,  // unit quaternion xyzw
}

struct WorkTile {
    inst_idx: u32,
    start: u32,
    count: u32,
    boost_bits: u32,
}

@group(0) @binding(0) var<uniform> frame: CloudFrame;
@group(0) @binding(1) var<storage, read> template_spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> instances: array<CloudInstance>;
// 20 u32s (80 bytes):
// [0..4]  macro_draw_indirect   : (4 verts = TriangleStrip quad, instance_count, 0, 0)
// [4..8]  micro_draw_indirect   : (3 verts = fullscreen tri, 0 or 1, 0, 0)
// [8..12] work_dispatch_indirect: (workgroup_x = clamped tiles, 1, 1, 0)
// [12]    batch_tile_count
// [13]    stat_micro_splats
// [14]    stat_instances_visible
// [15]    stat_instances_culled
// [16]    stat_particles_scheduled
// [17]    stat_work_tiles
// [18]    prev_had_micro
// [19]    stat_macro_overflow
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> work_tiles: array<WorkTile>;
@group(0) @binding(5) var<storage, read_write> macro_spheres: array<Sphere>;
@group(0) @binding(6) var<storage, read_write> micro_vis: array<atomic<u32>>;

const MACRO_INST: u32 = 1u;
const MICRO_INST: u32 = 5u;
const WORK_DISPATCH_X: u32 = 8u;
const BATCH_TILES: u32 = 12u;
const STAT_MICRO: u32 = 13u;
const STAT_INST_VIS: u32 = 14u;
const STAT_INST_CULLED: u32 = 15u;
const STAT_PARTICLES: u32 = 16u;
const STAT_WORK_TILES: u32 = 17u;
const PREV_HAD_MICRO: u32 = 18u;
const STAT_MACRO_OVERFLOW: u32 = 19u;

var<workgroup> wg_micro_count: atomic<u32>;

fn quat_rotate(q: vec4f, v: vec3f) -> vec3f {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn axis_bounds(ca: f32, cz: f32, r: f32, near_z: f32) -> vec2f {
    let d2 = ca * ca + cz * cz;
    let r2 = r * r;
    if d2 <= r2 {
        return vec2f(-1e4, 1e4);
    }
    let t = sqrt(d2 - r2);
    let inv_d2 = 1.0 / d2;
    let near_dz = cz - near_z;
    let h = sqrt(max(0.0, r2 - near_dz * near_dz));

    let dx_l = (ca * t - cz * r) * inv_d2;
    let dz_l = (cz * t + ca * r) * inv_d2;
    let lo = select((ca - h) / near_z, dx_l / dz_l, t * dz_l > near_z);

    let dx_r = (ca * t + cz * r) * inv_d2;
    let dz_r = (cz * t - ca * r) * inv_d2;
    let hi = select((ca + h) / near_z, dx_r / dz_r, t * dz_r > near_z);
    return vec2f(lo, hi);
}

fn shade_pbr(
    base: vec3f,
    rough: f32,
    emission: vec3f,
    metal: f32,
    n_view: vec3f,
    v_view: vec3f,
) -> vec3f {
    let l = frame.sun_view.xyz;
    let h = normalize(v_view + l);
    let nl = max(dot(n_view, l), 0.0);
    let nv = max(dot(n_view, v_view), 0.001);
    let nh = max(dot(n_view, h), 0.0);
    let a = rough * rough;
    let cr = cross(n_view, h);
    let nh_a = nh * a;
    let k = min(a / max(dot(cr, cr) + nh_a * nh_a, 1e-6), 453.5);
    let d_ggx = (k * k) / 3.14159265;
    let smith = 0.5 / max(mix(2.0 * nl * nv, nl + nv, a), 1e-5);
    let f0 = mix(vec3f(0.04), base, metal);
    let vh = 1.0 - clamp(dot(v_view, h), 0.0, 1.0);
    let vh2 = vh * vh;
    let f = f0 + (vec3f(1.0) - f0) * (vh2 * vh2 * vh);
    let albedo = base * (1.0 - metal);
    let direct = (albedo * (1.0 - f) / 3.14159265 + f * d_ggx * smith) * frame.radiance.rgb * nl;

    let n_world_y = (frame.inv_view * vec4f(n_view, 0.0)).y;
    let hemi = mix(frame.ground.rgb, frame.sky.rgb, n_world_y * 0.5 + 0.5);
    let rim = pow(1.0 - nv, 3.0);
    let ao = 0.55 + 0.45 * nv;
    let ambient = hemi * (albedo * (1.0 - f0) + f0 * (1.0 - 0.5 * rough)) * ao;
    return tonemap(emission + ambient + direct + (base * 0.20 + emission * 0.45) * rim);
}

fn pack_rgb565(linear_rgb: vec3f) -> u32 {
    let s = sqrt(clamp(linear_rgb, vec3f(0.0), vec3f(1.0)));
    let r = u32(round(s.r * 31.0));
    let g = u32(round(s.g * 63.0));
    let b = u32(round(s.b * 31.0));
    return max((r << 11u) | (g << 5u) | b, 1u);
}

fn pack_micro_vis(rev_z: f32, linear_rgb: vec3f) -> u32 {
    let z_clamped = clamp(rev_z, 1e-10, 1.0);
    let z16 = bitcast<u32>(z_clamped) >> 14u;
    return (z16 << 16u) | pack_rgb565(linear_rgb);
}

@compute @workgroup_size(64, 1, 1)
fn reset_frame(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        let had = atomicLoad(&state[MICRO_INST]);
        atomicStore(&state[PREV_HAD_MICRO], had);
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
        atomicStore(&state[STAT_MACRO_OVERFLOW], 0u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn reset_batch_tiles(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&state[BATCH_TILES], 0u);
        atomicStore(&state[WORK_DISPATCH_X], 0u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn clear_micro_vis(@builtin(global_invocation_id) gid: vec3u) {
    if atomicLoad(&state[PREV_HAD_MICRO]) == 0u {
        return;
    }
    let idx = gid.x;
    let px_count = frame.config.x * frame.config.y;
    if idx < px_count {
        atomicStore(&micro_vis[idx], 0u);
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
    let scale = inst.pos_scale.w;
    let r_world = frame.batch_bounds.w * scale;
    let w_center = quat_rotate(inst.rotation, frame.batch_bounds.xyz * scale) + inst.pos_scale.xyz;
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
            boost = clamp(pow(f32(shell_total) / f32(shell_n), 0.36), 1.0, 2.4);
        }
    }

    let max_tiles = frame.config.z;
    let boost_one = bitcast<u32>(1.0);
    let boost_shell = bitcast<u32>(boost);

    // Fast path: full contiguous cloud with uniform boost = 1.0
    if pin_n == pin_total && boost == 1.0 {
        let count = pin_n + shell_n;
        let num_tiles = (count + 255u) / 256u;
        let base = atomicAdd(&state[BATCH_TILES], num_tiles);
        atomicAdd(&state[STAT_INST_VIS], 1u);
        atomicAdd(&state[STAT_PARTICLES], count);
        atomicAdd(&state[STAT_WORK_TILES], num_tiles);
        for (var t = 0u; t < num_tiles; t++) {
            let dst = base + t;
            if dst < max_tiles {
                let start = t * 256u;
                let n = min(256u, count - start);
                work_tiles[dst] = WorkTile(inst_idx, start, n, boost_one);
            }
        }
        return;
    }

    let pin_tiles = (pin_n + 255u) / 256u;
    let shell_tiles = (shell_n + 255u) / 256u;
    let num_tiles = pin_tiles + shell_tiles;
    if num_tiles == 0u {
        return;
    }
    let base = atomicAdd(&state[BATCH_TILES], num_tiles);
    atomicAdd(&state[STAT_INST_VIS], 1u);
    atomicAdd(&state[STAT_PARTICLES], pin_n + shell_n);
    atomicAdd(&state[STAT_WORK_TILES], num_tiles);

    for (var t = 0u; t < pin_tiles; t++) {
        let dst = base + t;
        if dst < max_tiles {
            let start = t * 256u;
            let n = min(256u, pin_n - start);
            work_tiles[dst] = WorkTile(inst_idx, start, n, boost_one);
        }
    }
    for (var t = 0u; t < shell_tiles; t++) {
        let dst = base + pin_tiles + t;
        if dst < max_tiles {
            let start = pin_total + t * 256u;
            let n = min(256u, shell_n - t * 256u);
            work_tiles[dst] = WorkTile(inst_idx, start, n, boost_shell);
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn prepare_work_dispatch(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        let emitted = atomicLoad(&state[BATCH_TILES]);
        atomicStore(&state[WORK_DISPATCH_X], min(emitted, frame.config.z));
    }
}

@compute @workgroup_size(256, 1, 1)
fn expand_cull_and_splat(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    if lid == 0u {
        atomicStore(&wg_micro_count, 0u);
    }
    workgroupBarrier();

    let tile = work_tiles[wid.x];
    if lid < tile.count {
        let inst = instances[tile.inst_idx];
        let s_local = template_spheres[tile.start + lid];
        let scale = inst.pos_scale.w;
        let boost = bitcast<f32>(tile.boost_bits);
        let r_core = max(s_local.center_radius.w, 0.0) * scale * boost;

        if r_core > 0.0 {
            let w_pos = quat_rotate(inst.rotation, s_local.center_radius.xyz * scale) + inst.pos_scale.xyz;
            let c_view = (frame.view * vec4f(w_pos, 1.0)).xyz;
            let cz = -c_view.z;
            let near_z = frame.viewport.z;
            let far_z = frame.viewport.w;

            if cz + r_core > near_z && cz - r_core < far_z {
                let is_ortho = frame.tuning.w > 0.5;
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
                let w = frame.viewport.x;
                let h = frame.viewport.y;
                let px0 = (bx.x * 0.5 + 0.5) * w;
                let px1 = (bx.y * 0.5 + 0.5) * w;
                let py0 = (0.5 - by.y * 0.5) * h;
                let py1 = (0.5 - by.x * 0.5) * h;

                if px1 >= 0.0 && px0 < w && py1 >= 0.0 && py0 < h {
                    let diam_px = max(px1 - px0, py1 - py0);
                    if !is_ortho && diam_px <= frame.tuning.x {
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
                        let wi = i32(frame.config.x);

                        if x0 == x1 && y0 == y1 {
                            let z_front = max(cz - r_core, near_z);
                            let rev_z = -frame.proj_params.z + frame.proj_params.w / z_front;
                            let v_view = normalize(-c_view);
                            let n_view = normalize(v_view + frame.sun_view.xyz * 0.25);
                            let rgb = shade_pbr(base, rough, emission, metal, n_view, v_view);
                            let cand = pack_micro_vis(rev_z, rgb);
                            let pidx = u32(y0 * wi + x0);
                            if cand > atomicLoad(&micro_vis[pidx]) {
                                atomicMax(&micro_vis[pidx], cand);
                            }
                        } else {
                            let r2 = r_core * r_core;
                            let inv_fx = 1.0 / frame.proj_params.x;
                            let inv_fy = 1.0 / frame.proj_params.y;
                            let inv_w = 1.0 / w;
                            let inv_h = 1.0 / h;
                            for (var py = y0; py <= y1; py++) {
                                let ndc_y = 1.0 - ((f32(py) + 0.5) * inv_h) * 2.0;
                                for (var px = x0; px <= x1; px++) {
                                    let ndc_x = ((f32(px) + 0.5) * inv_w) * 2.0 - 1.0;
                                    let d = normalize(vec3f(ndc_x * inv_fx, ndc_y * inv_fy, -1.0));
                                    let b = dot(c_view, d);
                                    let o_perp = c_view - b * d;
                                    let discrim = r2 - dot(o_perp, o_perp);
                                    if discrim >= 0.0 {
                                        let t = b - sqrt(discrim);
                                        let p_view = t * d;
                                        let z_dist = -p_view.z;
                                        if z_dist >= near_z {
                                            let rev_z = -frame.proj_params.z + frame.proj_params.w / z_dist;
                                            let z16 = bitcast<u32>(clamp(rev_z, 1e-10, 1.0)) >> 14u;
                                            let pidx = u32(py * wi + px);
                                            if (z16 << 16u) + 0xFFFFu > atomicLoad(&micro_vis[pidx]) {
                                                let n_raw = p_view - c_view;
                                                let n_view = select(-d, normalize(n_raw), dot(n_raw, n_raw) > 1e-10);
                                                let rgb = shade_pbr(base, rough, emission, metal, n_view, -d);
                                                let cand = (z16 << 16u) | pack_rgb565(rgb);
                                                if cand > atomicLoad(&micro_vis[pidx]) {
                                                    atomicMax(&micro_vis[pidx], cand);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        atomicAdd(&wg_micro_count, 1u);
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
