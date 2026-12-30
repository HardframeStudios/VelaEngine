#version 450
#ifdef ENTRY_expand_motion_fog
#define ENTRY_expand_motion
#define CLOUD_FOG
#endif
#ifdef ENTRY_expand_motion
#define ENTRY_expand_cull_and_splat
#endif
#ifdef ENTRY_expand_cull_and_splat_fog
#define ENTRY_expand_cull_and_splat
#define CLOUD_FOG
#endif

// QAVR v3 Compute Stage:
// 1. Instance-level frustum culling & area-conserving stochastic prefix LOD -> 128-particle WorkTiles
// 2. Indirect workgroup expansion (`dispatch_workgroups_indirect`) over shared templates
// 3. Unlimited-particle RGB555 + 17-bit rounded IEEE Reverse-Z compute micro-splatting (`<= split_px`)
//    with deterministic PCG32 sub-pixel coverage, macro ray-sphere compaction, and GTO orbital culling.

#include "cloud_common.glsl"

struct WorkTile {
    uint inst_idx;
    uint start;
    uint count; // high 16 bits: pinned lanes, low 16 bits: active lanes
    uint boost_bits;
};

// set = 0, binding = 0: `frame` (CloudFrame uniform declared in cloud_common.glsl)
layout(std430, set = 0, binding = 1) readonly buffer TemplateSpheresBuf {
    Sphere template_spheres[];
};
layout(std430, set = 0, binding = 2) readonly buffer CloudInstancesBuf {
    CloudInstance instances[];
};
// 28 uints (112 bytes):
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
// [24]     stat_tile_overflow
layout(std430, set = 0, binding = 3) buffer StateBuf {
    uint state[];
};
layout(std430, set = 0, binding = 4) buffer WorkTilesBuf {
    WorkTile work_tiles[];
};
layout(std430, set = 0, binding = 5) buffer MacroSpheresBuf {
    Sphere macro_spheres[];
};
// One Z17/RGB555 plane. For motion the second plane holds another color or a Z17/owner key.
layout(std430, set = 0, binding = 6) buffer MicroVisBuf {
    uint micro_vis[];
};
layout(std430, set = 0, binding = 7) buffer OrbitalSpheresBuf {
    Sphere orbital_spheres[];
};

const uint MACRO_INST = 1u;
const uint MICRO_INST = 5u;
const uint WORK_DISPATCH_X = 8u;
const uint BATCH_TILES = 12u;
const uint STAT_MICRO = 13u;
const uint STAT_INST_VIS = 14u;
const uint STAT_INST_CULLED = 15u;
const uint STAT_PARTICLES = 16u;
const uint STAT_WORK_TILES = 17u;
const uint STAT_ORBITAL_OVERFLOW = 18u;
const uint STAT_MACRO_OVERFLOW = 19u;
const uint ORBITAL_INST = 21u;
const uint STAT_TILE_OVERFLOW = 24u;

#ifdef ENTRY_reset_frame
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) {
        state[0u] = 4u; // macro quad TriangleStrip
        state[MACRO_INST] = 0u;
        state[2u] = 0u;
        state[3u] = 0u;
        state[4u] = 3u; // micro fullscreen triangle
        state[MICRO_INST] = 0u;
        state[6u] = 0u;
        state[7u] = 0u;
        state[WORK_DISPATCH_X] = 0u;
        state[9u] = 1u;
        state[10u] = 1u;
        state[11u] = 0u;
        state[BATCH_TILES] = 0u;
        state[STAT_MICRO] = 0u;
        state[STAT_INST_VIS] = 0u;
        state[STAT_INST_CULLED] = 0u;
        state[STAT_PARTICLES] = 0u;
        state[STAT_WORK_TILES] = 0u;
        state[STAT_ORBITAL_OVERFLOW] = 0u;
        state[STAT_MACRO_OVERFLOW] = 0u;
        state[20u] = 4u; // orbital quad TriangleStrip
        state[ORBITAL_INST] = 0u;
        state[22u] = 0u;
        state[23u] = 0u;
        state[STAT_TILE_OVERFLOW] = 0u;
        state[25u] = 0u;
        state[26u] = 0u;
        state[27u] = 0u;
    }
}
#endif

#ifdef ENTRY_reset_batch_tiles
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) {
        state[BATCH_TILES] = 0u;
        state[WORK_DISPATCH_X] = 0u;
    }
}
#endif

#ifdef ENTRY_classify_instances
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint local_id = gl_GlobalInvocationID.x;
    uint inst_count = frame.batch_u.y;
    if (local_id >= inst_count) {
        return;
    }
    uint tile_start = frame.tile_u.x;
    uint tile_end = frame.tile_u.y;
    bool first_slice = tile_start == 0u;
    uint inst_idx = frame.batch_u.x + local_id;
    CloudInstance inst = instances[inst_idx];
    float abs_scale = abs(inst.pos_scale.w);
    float r_world = frame.batch_bounds.w * abs_scale;
    vec3 w_center = transform_cloud_point(inst, frame.batch_bounds.xyz);
    vec3 c_view = (frame.view * vec4(w_center, 1.0)).xyz;
    float cz = -c_view.z;
    float near_z = frame.viewport.z;
    float far_z = frame.viewport.w;

    if (r_world <= 0.0 || cz + r_world <= near_z || cz - r_world >= far_z) {
        if (first_slice) {
            atomicAdd(state[STAT_INST_CULLED], 1u);
        }
        return;
    }

    bool is_ortho = frame.tuning.w > 0.5;
    vec2 bx = ordered(is_ortho
        ? (vec2(c_view.x - r_world, c_view.x + r_world) * frame.proj_params.x)
        : (axis_bounds(c_view.x, cz, r_world, near_z) * frame.proj_params.x));
    vec2 by = ordered(is_ortho
        ? (vec2(c_view.y - r_world, c_view.y + r_world) * frame.proj_params.y)
        : (axis_bounds(c_view.y, cz, r_world, near_z) * frame.proj_params.y));
    float w = frame.viewport.x;
    float h = frame.viewport.y;
    vec2 shift = cloud_ndc_shift();
    float px0 = ((bx.x + shift.x) * 0.5 + 0.5) * w;
    float px1 = ((bx.y + shift.x) * 0.5 + 0.5) * w;
    float py0 = (0.5 - (by.y + shift.y) * 0.5) * h;
    float py1 = (0.5 - (by.x + shift.y) * 0.5) * h;
    if (px1 < 0.0 || px0 >= w || py1 < 0.0 || py0 >= h) {
        if (first_slice) {
            atomicAdd(state[STAT_INST_CULLED], 1u);
        }
        return;
    }

    float diam_px = is_ortho
        ? (r_world * abs(frame.proj_params.y) * h)
        : (r_world * abs(frame.proj_params.y) * h / max(cz, near_z));

    uint total = frame.batch_u.z;
    uint pin_total = min(frame.batch_u.w, total);
    uint shell_total = total - pin_total;
    float lod_density = frame.tuning.y;

    uint pin_n = pin_total;
    uint shell_n = shell_total;
    float boost = 1.0;

    if (lod_density > 0.0 && diam_px < 240.0) {
        if (pin_total == 0u) {
            pin_n = 0u;
        } else if (diam_px > 54.0) {
            pin_n = pin_total;
        } else if (diam_px > 16.0) {
            pin_n = min(pin_total, 16u);
        } else {
            pin_n = 1u;
        }
        if (shell_total == 0u) {
            shell_n = 0u;
        } else {
            uint want = uint(lod_density * diam_px * diam_px);
            shell_n = clamp(want, min(12u, shell_total), shell_total);
        }
        if (shell_n > 0u && shell_n < shell_total) {
            boost = clamp(sqrt(float(shell_total) / float(shell_n)), 1.0, 2.5);
        }
    }

    // Pack both spans into 128-lane work tiles matching modern GPU wavefront occupancy.
    uint count = pin_n + shell_n;
    uint num_tiles = (count + 127u) / 128u;
    if (first_slice) {
        atomicAdd(state[STAT_INST_VIS], 1u);
    }
    uint slice_end = min(num_tiles, tile_end);
    if (tile_start >= slice_end) {
        return;
    }
    uint slice_tiles = slice_end - tile_start;
    uint p_start = tile_start * 128u;
    uint p_end = min(count, slice_end * 128u);
    uint base = atomicAdd(state[BATCH_TILES], slice_tiles);
    atomicAdd(state[STAT_PARTICLES], p_end - p_start);
    atomicAdd(state[STAT_WORK_TILES], slice_tiles);
    for (uint i = 0u; i < slice_tiles; i++) {
        uint dst = base + i;
        if (dst < frame.config.z) {
            uint start = (tile_start + i) * 128u;
            uint n = min(128u, count - start);
            uint pins = min(128u, max(pin_n, start) - start);
            uint first = (pins > 0u) ? start : (start + (pin_total - pin_n));
            work_tiles[dst] = WorkTile(inst_idx, first, (pins << 16u) | n, floatBitsToUint(boost));
        }
    }
}
#endif

#ifdef ENTRY_prepare_work_dispatch
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) {
        uint emitted = state[BATCH_TILES];
        if (emitted > frame.config.z) {
            atomicAdd(state[STAT_TILE_OVERFLOW], emitted - frame.config.z);
        }
        state[WORK_DISPATCH_X] = min(emitted, frame.config.z);
    }
}
#endif

#ifdef ENTRY_expand_cull_and_splat
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

shared uint wg_micro_count;
// The word can only grow during expansion. Reuse its first load to reject
// losing colors. atomicMax still resolves all writes that raced with it.
// Keep the single-plane hot path independent of all motion pipelines.
#ifdef ENTRY_expand_motion
layout(constant_id = 103) const bool PACKED_OWNERS = false;
layout(constant_id = 104) const bool ELECT_OWNER = false;
layout(constant_id = 105) const bool SHADE_WINNER = false;

// Interleave consecutive instances across one or two planes. Within each plane
// a single atomicMax orders the complete (depth, instance, color) tuple.
uint micro_key(uint z17, uint inst_idx) {
    if (PACKED_OWNERS) {
        uint rank = frame.tile_u.z == 2u ? inst_idx >> 1u : inst_idx;
        return (z17 - MIN_CLOUD_Z17) * OWNERS_PER_WORD + rank + 1u;
    }
    return z17;
}

// For more than six instances elect the owner separately before shading.
// A finished dispatch keeps equal-depth ties. Only a strictly nearer depth can
// replace it, so its color will also lose the packed atomicMax in the next pass.
bool shade_micro_pixel(uint pixel, uint key, uint inst_idx, uint previous) {
    if (ELECT_OWNER) {
        if (key > (previous >> 15u)) {
            atomicMax(micro_vis[frame.config.x * frame.config.y + pixel],
                      (key << 15u) | (inst_idx + 1u));
        }
        return false;
    }
    if (SHADE_WINNER) {
        uint winner = micro_vis[frame.config.x * frame.config.y + pixel];
        if (winner != ((key << 15u) | (inst_idx + 1u))) {
            return false;
        }
    }
    return ((key << 15u) | 0x7FFFu) > previous;
}
#else
#define ELECT_OWNER false
#define micro_key(z, id) z
#define shade_micro_pixel(pixel, key, id, previous) (((key << 15u) | 0x7FFFu) > previous)
#endif

void main() {
    uvec3 wid = gl_WorkGroupID;
    uint lid = gl_LocalInvocationIndex;

    if (lid == 0u) {
        wg_micro_count = 0u;
    }
    barrier();

    WorkTile tile = work_tiles[wid.x];
#ifdef ENTRY_expand_motion
    uint plane = 0u;
    if (PACKED_OWNERS && frame.tile_u.z == 2u) {
        plane = (tile.inst_idx & 1u) * frame.config.x * frame.config.y;
    }
#else
    const uint plane = 0u;
#endif
    if (lid < (tile.count & 0xffffu)) {
        CloudInstance inst = instances[tile.inst_idx];
        uint pins = tile.count >> 16u;
        uint shell_start = max(frame.batch_u.w, tile.start);
        uint idx = (lid < pins) ? (tile.start + lid) : (shell_start + lid - pins);
        Sphere s_local = template_spheres[idx];
        float abs_scale = abs(inst.pos_scale.w);
        float boost = (lid < pins) ? 1.0 : uintBitsToFloat(tile.boost_bits);
        float raw_r = s_local.center_radius.w;
        float r_core = max(raw_r, 0.0) * abs_scale * boost;
        uint orb_op = (s_local.orbital >> 8u) & 0xFFu;
        uint orb_kind = (s_local.orbital >> 16u) & 0xFu;
        bool has_orbital = orb_op > 0u && orb_kind != 0u;

        if (r_core > 0.0 || has_orbital) {
            vec3 w_pos = transform_cloud_point(inst, s_local.center_radius.xyz);
            vec3 c_view = (frame.view * vec4(w_pos, 1.0)).xyz;
            float cz = -c_view.z;
            float near_z = frame.viewport.z;
            float far_z = frame.viewport.w;
            bool is_ortho = frame.tuning.w > 0.5;
            float w = frame.viewport.x;
            float h = frame.viewport.y;
            vec2 shift = cloud_ndc_shift();

            // Emit volumetric / GTO orbital shell into additive indirect render stream.
            if (!ELECT_OWNER && has_orbital && !is_ortho) {
                float ratio = 1.0 + float(s_local.orbital & 0xFFu) * (1.0 / 16.0);
                float r_outer = ((raw_r >= 0.0) ? (raw_r * ratio) : abs(raw_r)) * abs_scale * boost;
                if (r_outer > 0.0 && cz + r_outer > near_z && cz - r_outer < far_z) {
                    vec2 obx = ordered(axis_bounds(c_view.x, cz, r_outer, near_z) * frame.proj_params.x);
                    vec2 oby = ordered(axis_bounds(c_view.y, cz, r_outer, near_z) * frame.proj_params.y);
                    float opx0 = ((obx.x + shift.x) * 0.5 + 0.5) * w;
                    float opx1 = ((obx.y + shift.x) * 0.5 + 0.5) * w;
                    float opy0 = (0.5 - (oby.y + shift.y) * 0.5) * h;
                    float opy1 = (0.5 - (oby.x + shift.y) * 0.5) * h;
                    if (opx1 >= 0.0 && opx0 < w && opy1 >= 0.0 && opy0 < h) {
                        uint oslot = atomicAdd(state[ORBITAL_INST], 1u);
                        if (oslot < frame.extra_u.x) {
                            orbital_spheres[oslot] = Sphere(
                                vec4(w_pos, r_outer),
                                s_local.albedo_roughness,
                                s_local.emission_rg,
                                s_local.emission_b_metallic,
                                s_local.orbital
                            );
                        } else {
                            atomicMin(state[ORBITAL_INST], frame.extra_u.x);
                            atomicAdd(state[STAT_ORBITAL_OVERFLOW], 1u);
                        }
                    }
                }
            }

            if (r_core > 0.0 && cz + r_core > near_z && cz - r_core < far_z) {
                vec2 bx = ordered(is_ortho
                    ? (vec2(c_view.x - r_core, c_view.x + r_core) * frame.proj_params.x)
                    : (axis_bounds(c_view.x, cz, r_core, near_z) * frame.proj_params.x));
                vec2 by = ordered(is_ortho
                    ? (vec2(c_view.y - r_core, c_view.y + r_core) * frame.proj_params.y)
                    : (axis_bounds(c_view.y, cz, r_core, near_z) * frame.proj_params.y));
                float px0 = ((bx.x + shift.x) * 0.5 + 0.5) * w;
                float px1 = ((bx.y + shift.x) * 0.5 + 0.5) * w;
                float py0 = (0.5 - (by.y + shift.y) * 0.5) * h;
                float py1 = (0.5 - (by.x + shift.y) * 0.5) * h;

                if (px1 >= 0.0 && px0 < w && py1 >= 0.0 && py0 < h) {
                    float diam_px = max(px1 - px0, py1 - py0);
                    if (diam_px <= frame.tuning.x) {
                        int wi = int(frame.config.x);
                        int hi = int(frame.config.y);
                        bool wrote = false;

                        if (diam_px <= 1.0) {
                            // Unbiased deterministic PCG32 area-preserving sub-pixel coverage.
                            float area_px = 0.7853982 * (px1 - px0) * (py1 - py0);
                            if (subpixel_hash(tile.inst_idx, idx) < area_px) {
                                int cx = clamp(int(floor(0.5 * (px0 + px1))), 0, wi - 1);
                                int cy = clamp(int(floor(0.5 * (py0 + py1))), 0, hi - 1);
                                float z_front = max(cz - r_core, near_z);
                                float rev_z = is_ortho
                                    ? (frame.proj_params.z * (-z_front) + frame.proj_params.w)
                                    : (-frame.proj_params.z + frame.proj_params.w / z_front);
                                uint key = micro_key(pack_depth_z17(rev_z), tile.inst_idx);
                                uint pidx = plane + uint(cy * wi + cx);
                                uint previous = micro_vis[pidx];
                                if (shade_micro_pixel(pidx, key, tile.inst_idx, previous)) {
                                    vec4 ar = unpackUnorm4x8(s_local.albedo_roughness);
                                    vec2 erg = unpackHalf2x16(s_local.emission_rg);
                                    vec2 ebm = unpackHalf2x16(s_local.emission_b_metallic);
                                    vec3 v_view = is_ortho ? vec3(0.0, 0.0, 1.0) : normalize(-c_view);
                                    vec3 n_view = normalize(v_view + frame.sun_view.xyz * 0.25);
#ifdef CLOUD_FOG
                                    vec3 lit_rad = frame.radiance.rgb * cloud_sun_transmission(w_pos.y);
                                    vec3 lin = shade_pbr_linear(
                                        frame.sun_view.xyz,
                                        lit_rad,
                                        frame.sky.rgb,
                                        frame.ground.rgb,
                                        frame.inv_view,
                                        ar.rgb,
                                        max(ar.w, 0.08),
                                        vec3(erg.x, erg.y, ebm.x),
                                        clamp(ebm.y, 0.0, 1.0),
                                        n_view,
                                        v_view
                                    );
                                    if (!cloud_linear_output()) {
                                        float cam_dist = is_ortho ? z_front : length(c_view);
                                        vec4 fog = cloud_eval_fog(w_pos, cam_dist, is_ortho);
                                        lin = lin * fog.a + fog.rgb;
                                    }
                                    vec3 rgb = cloud_output(lin);
#else
                                    vec3 rgb = shade_pbr(
                                        frame.sun_view.xyz,
                                        frame.radiance.rgb,
                                        frame.sky.rgb,
                                        frame.ground.rgb,
                                        frame.inv_view,
                                        ar.rgb,
                                        max(ar.w, 0.08),
                                        vec3(erg.x, erg.y, ebm.x),
                                        clamp(ebm.y, 0.0, 1.0),
                                        n_view,
                                        v_view
                                    );
#endif
                                    uint cand = (key << 15u) | pack_rgb555(rgb);
                                    if (cand > previous) {
                                        atomicMax(micro_vis[pidx], cand);
                                    }
                                    wrote = true;
                                }
                            }
                        } else {
                            vec4 ar = unpackUnorm4x8(s_local.albedo_roughness);
                            vec2 erg = unpackHalf2x16(s_local.emission_rg);
                            vec2 ebm = unpackHalf2x16(s_local.emission_b_metallic);
                            vec3 base = ar.rgb;
                            float rough = max(ar.w, 0.08);
                            vec3 emission = vec3(erg.x, erg.y, ebm.x);
                            float metal = clamp(ebm.y, 0.0, 1.0);
#ifdef CLOUD_FOG
                            bool ldr_haze = !cloud_linear_output();
                            vec3 lit_rad = frame.radiance.rgb * cloud_sun_transmission(w_pos.y);
                            vec4 sphere_fog = vec4(0.0, 0.0, 0.0, 1.0);
                            if (ldr_haze) {
                                float cam_dist = is_ortho ? max(cz - r_core, near_z) : length(c_view);
                                sphere_fog = cloud_eval_fog(w_pos, cam_dist, is_ortho);
                            }
#endif

                            int x0 = int(floor(clamp(px0, 0.0, w - 1.0)));
                            int x1 = int(floor(clamp(px1, 0.0, w - 1.0)));
                            int y0 = int(floor(clamp(py0, 0.0, h - 1.0)));
                            int y1 = int(floor(clamp(py1, 0.0, h - 1.0)));
                            float r2 = r_core * r_core;
                            float inv_fx = 1.0 / frame.proj_params.x;
                            float inv_fy = 1.0 / frame.proj_params.y;
                            float inv_w = 1.0 / w;
                            float inv_h = 1.0 / h;
                            float guard = max(w, h) * 9.536743e-7; // 8 f32 epsilons
                            ivec2 p_start = max(ivec2(x0, y0), ivec2(ceil(vec2(px0, py0) - 0.5 - guard)));
                            ivec2 p_end = min(ivec2(x1, y1), ivec2(floor(vec2(px1, py1) - 0.5 + guard)));
                            for (int py = p_start.y; py <= p_end.y; py++) {
                                float ndc_y = 1.0 - ((float(py) + 0.5) * inv_h) * 2.0 - shift.y;
                                for (int px = p_start.x; px <= p_end.x; px++) {
                                    float ndc_x = ((float(px) + 0.5) * inv_w) * 2.0 - 1.0 - shift.x;
                                    if (is_ortho) {
                                        float dx = ndc_x * inv_fx - c_view.x;
                                        float dy = ndc_y * inv_fy - c_view.y;
                                        float discrim = r2 - (dx * dx + dy * dy);
                                        if (discrim >= 0.0) {
                                            float dz = sqrt(discrim);
                                            float z0 = c_view.z + dz;
                                            float z1 = c_view.z - dz;
                                            float z_hit = z0;
                                            vec3 n_view = normalize(vec3(dx, dy, dz));
                                            bool valid = -z0 >= near_z;
                                            if (!valid && -z1 >= near_z) {
                                                z_hit = z1;
                                                n_view = normalize(vec3(-dx, -dy, dz));
                                                valid = true;
                                            }
                                            if (valid) {
                                                float rev_z = frame.proj_params.z * z_hit + frame.proj_params.w;
                                                uint key = micro_key(pack_depth_z17(rev_z), tile.inst_idx);
                                                uint pidx = plane + uint(py * wi + px);
                                                uint previous = micro_vis[pidx];
                                                if (shade_micro_pixel(pidx, key, tile.inst_idx, previous)) {
#ifdef CLOUD_FOG
                                                    vec3 lin = shade_pbr_linear(
                                                        frame.sun_view.xyz,
                                                        lit_rad,
                                                        frame.sky.rgb,
                                                        frame.ground.rgb,
                                                        frame.inv_view,
                                                        base,
                                                        rough,
                                                        emission,
                                                        metal,
                                                        n_view,
                                                        vec3(0.0, 0.0, 1.0)
                                                    );
                                                    if (ldr_haze) {
                                                        lin = lin * sphere_fog.a + sphere_fog.rgb;
                                                    }
                                                    vec3 rgb = cloud_output(lin);
#else
                                                    vec3 rgb = shade_pbr(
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
                                                        vec3(0.0, 0.0, 1.0)
                                                    );
#endif
                                                    uint cand = (key << 15u) | pack_rgb555(rgb);
                                                    if (cand > previous) {
                                                        atomicMax(micro_vis[pidx], cand);
                                                    }
                                                    wrote = true;
                                                }
                                            }
                                        }
                                    } else {
                                        vec3 d = normalize(vec3(ndc_x * inv_fx, ndc_y * inv_fy, -1.0));
                                        float b = dot(c_view, d);
                                        vec3 o_perp = c_view - b * d;
                                        float discrim = r2 - dot(o_perp, o_perp);
                                        if (discrim >= 0.0) {
                                            float s = sqrt(discrim);
                                            vec3 p0 = (b - s) * d;
                                            float z0 = -p0.z;
                                            vec3 p_view = p0;
                                            float z_dist = z0;
                                            bool inside = false;
                                            bool valid = z0 >= near_z;
                                            if (!valid) {
                                                vec3 p1 = (b + s) * d;
                                                float z1 = -p1.z;
                                                if (z1 >= near_z) {
                                                    p_view = p1;
                                                    z_dist = z1;
                                                    inside = true;
                                                    valid = true;
                                                }
                                            }
                                            if (valid) {
                                                float rev_z = -frame.proj_params.z + frame.proj_params.w / z_dist;
                                                uint key = micro_key(pack_depth_z17(rev_z), tile.inst_idx);
                                                uint pidx = plane + uint(py * wi + px);
                                                uint previous = micro_vis[pidx];
                                                if (shade_micro_pixel(pidx, key, tile.inst_idx, previous)) {
                                                    vec3 n_raw = inside ? (c_view - p_view) : (p_view - c_view);
                                                    vec3 n_view = (dot(n_raw, n_raw) > 1e-10) ? normalize(n_raw) : (-d);
#ifdef CLOUD_FOG
                                                    vec3 lin = shade_pbr_linear(
                                                        frame.sun_view.xyz,
                                                        lit_rad,
                                                        frame.sky.rgb,
                                                        frame.ground.rgb,
                                                        frame.inv_view,
                                                        base,
                                                        rough,
                                                        emission,
                                                        metal,
                                                        n_view,
                                                        -d
                                                    );
                                                    if (ldr_haze) {
                                                        lin = lin * sphere_fog.a + sphere_fog.rgb;
                                                    }
                                                    vec3 rgb = cloud_output(lin);
#else
                                                    vec3 rgb = shade_pbr(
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
                                                        -d
                                                    );
#endif
                                                    uint cand = (key << 15u) | pack_rgb555(rgb);
                                                    if (cand > previous) {
                                                        atomicMax(micro_vis[pidx], cand);
                                                    }
                                                    wrote = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (wrote) {
                            atomicAdd(wg_micro_count, 1u);
                        }
                    } else if (!ELECT_OWNER) {
                        uint slot = atomicAdd(state[MACRO_INST], 1u);
                        if (slot < frame.config.w) {
                            macro_spheres[slot] = Sphere(
                                vec4(w_pos, r_core),
                                s_local.albedo_roughness,
                                s_local.emission_rg,
                                s_local.emission_b_metallic,
                                // Orbitals have a separate draw buffer. Reuse this
                                // word for a non-mesh visibility ID (row + 1).
                                0x40000001u + tile.inst_idx
                            );
                        } else {
                            atomicMin(state[MACRO_INST], frame.config.w);
                            atomicAdd(state[STAT_MACRO_OVERFLOW], 1u);
                        }
                    }
                }
            }
        }
    }

    barrier();
    if (lid == 0u) {
        uint mc = wg_micro_count;
        if (mc > 0u) {
            atomicAdd(state[STAT_MICRO], mc);
            if (state[MICRO_INST] == 0u) {
                state[MICRO_INST] = 1u;
            }
        }
    }
}
#endif
