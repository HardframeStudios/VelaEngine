#version 450
// Adaptive Edge-Aware Software Variable Rate / Coarse Shading (`RenderMethod::CoarseVrs`):
// - [8, 8, 1] workgroup = 16 `2x2` quads per tile
// - Step 1: Cooperative load of visibility, depth, normals (+ surface albedo/roughness under materials)
// - Step 2: Per-quad homogeneity test (normal dot, relative depth span, roughness, material albedo)
// - Step 3: Shared-memory pixel compaction (eliminates SIMD idle lanes across coarse & fine quads)
// - Step 4: Edge-preserving bilateral reconstruction across quad leaders (no 2x2 blocking, zero edge bleed)

#define STAGE_FRAGMENT 1
#define VELA_COMPUTE_SHADE 1
#define ENTRY_vis_resolve_fs 1
#include "lit_shade_core.glsl"
#undef STAGE_FRAGMENT

layout(std140, set = 2, binding = 0) uniform VrsUniform {
    vec4 clear_color; // rgb = linear clear color, a = clear alpha (0 if distance_blur else 1)
    vec4 params;      // x = normal_dot_thresh, y = depth_rel_thresh, z = roughness_min, w = unused
    uvec4 flags;      // x = sky_coarse, y = checkerboard_temporal, zw = 0
} vrs_u;

layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;
#ifdef VELA_MATERIALS
layout(set = 2, binding = 12) uniform utexture2D surface_tex;
#endif
layout(set = 2, binding = 13, rgba16f) uniform writeonly image2D hdr_out;

#include "visibility_surface.glsl"
#ifdef VELA_SSR
#include "reflections.glsl"
#endif

vec3 resolve_color(vec3 radiance) {
    if ((frame.flags.w & 65536u) != 0u) {
        return min(radiance, vec3(65504.0));
    }
    return tonemap(radiance * frame.eye.w);
}

vec4 pack_output_color(vec3 radiance, vec3 world_p, bool is_sky) {
    vec4 out_c = vec4(resolve_color(radiance), 1.0);
#ifdef VELA_MIP_BLUR
    float z = is_sky ? 0.0 : dot(frame.view_z_row, vec4(world_p, 1.0));
    float t = smoothstep(0.0, 1.0, (z - frame.mip_blur.x) * frame.mip_blur.y);
    out_c.a = frame.mip_blur.w + t * frame.mip_blur.z;
#endif
    return out_c;
}

vec3 sky_ray_dir(vec2 screen_uv) {
    vec2 sky_ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    vec4 sh = frame.inv_clip_rel * vec4(sky_ndc.x, sky_ndc.y, 0.0, 1.0);
    float sw = (abs(sh.w) < 1e-18) ? ((sh.w < 0.0) ? -1e-18 : 1e-18) : sh.w;
    return (frame.parallel.w > 0.0) ? -frame.parallel.xyz : normalize(sh.xyz / sw);
}

vec4 shade_pixel_full(ivec2 px, uvec2 vis_xy) {
    vec2 pixel = vec2(px) + vec2(0.5);
    vec2 screen_uv = pixel * frame.viewport.zw;
    uint debug_mode = frame.flags.z;
    bool sky = vis_xy.x == 0u;
    vec3 p;
    vec3 glow = vec3(0.0);
    Lighting lit = Lighting(vec3(0.0), vec3(0.0), vec2(0.0), 0u);
    if (sky) {
        if (fog_u.vol_flags.x == 0u) {
            return vec4(resolve_color(vrs_u.clear_color.rgb), vrs_u.clear_color.a);
        }
        p = sky_ray_dir(screen_uv);
    } else {
        if (debug_mode == DEBUG_GEOMETRY_CLUSTERS) {
            return cluster_debug(vis_xy.x & 0x7FFFFFFFu, unpack_oct_normal(vis_xy.y));
        }
        Surface receiver = visible_surface(px, pixel, uvec4(vis_xy, 0u, 0u));
        p = receiver.p;
        glow = receiver.glow.rgb;
#ifdef VELA_SSR
        lit = shade_reflection(receiver);
#else
        lit = shade(receiver, vec4(0.0));
#endif
    }
    vec4 color = finish_surface(p, glow, pixel, lit, sky);
    return pack_output_color(color.rgb, p, sky);
}

#ifdef ENTRY_vrs_coarse_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

const uint QUAD_FINE = 0u;
const uint QUAD_COARSE_OPAQUE = 1u;
const uint QUAD_COARSE_SKY = 2u;
const uint QUAD_CLEAR_SKY = 3u;

shared uvec2 s_vis[64];
shared float s_depth[64];
shared vec3 s_normal[64];
#ifdef VELA_MATERIALS
shared vec4 s_base[64]; // rgb = material base factor, a = orm roughness factor
#endif
shared uint s_quad_mode[16];
shared uint s_work_count;
shared uint s_work_px[64];
shared vec4 s_shaded[64];

void accum_neighbor_bilateral(
    ivec2 tile_origin,
    ivec2 sz,
    uint lx,
    uint ly,
    uint q_mode,
    uint lead_dx,
    uint lead_dy,
    int nqx,
    int nqy,
    int fine_x,
    int fine_y,
    uint my_vis_x,
    float my_z,
    vec3 my_n,
#ifdef VELA_MATERIALS
    vec3 my_base,
#endif
    inout vec4 sum_c,
    inout float sum_w
) {
    if (nqx < 0 || nqx >= 4 || nqy < 0 || nqy >= 4) {
        return;
    }
    uint nq = uint(nqy) * 4u + uint(nqx);
    uint nq_mode = s_quad_mode[nq];
    if (nq_mode == QUAD_CLEAR_SKY) {
        return;
    }
    uint sx = (nq_mode == QUAD_FINE) ? uint(fine_x) : (uint(nqx) * 2u + lead_dx);
    uint sy = (nq_mode == QUAD_FINE) ? uint(fine_y) : (uint(nqy) * 2u + lead_dy);
    if (tile_origin.x + int(sx) >= sz.x || tile_origin.y + int(sy) >= sz.y) {
        return;
    }
    uint n_idx = sy * 8u + sx;
    float dx = abs(float(sx) - float(lx));
    float dy = abs(float(sy) - float(ly));
    float w_s = max(0.0, 1.0 - 0.5 * dx) * max(0.0, 1.0 - 0.5 * dy);
    if (w_s <= 0.0) {
        return;
    }
    float w = w_s;
    if (q_mode == QUAD_COARSE_SKY) {
        if (s_vis[n_idx].x != 0u) {
            return;
        }
    } else {
        if (s_vis[n_idx].x != my_vis_x) {
            return;
        }
        float dz = abs(s_depth[n_idx] - my_z) / max(max(s_depth[n_idx], my_z), 1e-4);
        float w_z = max(0.0, 1.0 - dz / max(vrs_u.params.y * 1.5, 1e-4));
        float nd = dot(s_normal[n_idx], my_n);
        float w_n = smoothstep(vrs_u.params.x * 0.98, 1.0, nd);
        w *= w_z * w_n;
#ifdef VELA_MATERIALS
        vec3 dc = abs(s_base[n_idx].rgb - my_base);
        float cd = max(dc.r, max(dc.g, dc.b));
        float w_m = max(0.0, 1.0 - cd * 12.0);
        w *= w_m;
#endif
    }
    if (w > 0.0) {
        sum_c += s_shaded[n_idx] * w;
        sum_w += w;
    }
}

void main() {
    ivec2 tile_origin = ivec2(gl_WorkGroupID.xy) * 8;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint tid = ly * 8u + lx;
    ivec2 px = tile_origin + ivec2(int(lx), int(ly));
    ivec2 sz = imageSize(hdr_out);
    bool in_bounds = px.x < sz.x && px.y < sz.y;

    // Uniform debug-view early-outs (safe before workgroup barriers).
    uint debug_mode = frame.flags.z;
    if (debug_mode == DEBUG_GTAO) {
        if (in_bounds) {
            vec2 screen_uv = (vec2(px) + vec2(0.5)) * frame.viewport.zw;
            float ao = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).a;
            imageStore(hdr_out, px, vec4(vec3(ao), 1.0));
        }
        return;
    }
    if (debug_mode == DEBUG_BENT_NORMALS) {
        if (in_bounds) {
            vec2 screen_uv = (vec2(px) + vec2(0.5)) * frame.viewport.zw;
            vec3 bn = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).rgb;
            imageStore(hdr_out, px, vec4(bn, 1.0));
        }
        return;
    }
    if (debug_mode == DEBUG_CONTACT_SHADOWS) {
        if (in_bounds) {
            vec2 screen_uv = (vec2(px) + vec2(0.5)) * frame.viewport.zw;
            float cs = textureLod(sampler2D(contact_tex, linear_sampler), screen_uv, 0.0).r;
            imageStore(hdr_out, px, vec4(vec3(cs), 1.0));
        }
        return;
    }

    // Step 1: Cooperative visibility + depth + normal load into shared memory.
    if (tid == 0u) {
        s_work_count = 0u;
    }
    uvec2 vis_xy = uvec2(0u);
    float z_ndc = 0.0;
    vec3 norm = vec3(0.0, 1.0, 0.0);
#ifdef VELA_MATERIALS
    vec4 mat_base_r = vec4(1.0);
#endif
    if (in_bounds) {
        uvec4 vis = texelFetch(vis_tex, px, 0);
        vis_xy = vis.xy;
        if (vis_xy.x != 0u) {
            z_ndc = texelFetch(vis_depth_tex, px, 0).r;
            norm = unpack_oct_normal(vis_xy.y);
#ifdef VELA_MATERIALS
            uvec4 packed = texelFetch(surface_tex, px, 0);
            vec3 orm = unpackUnorm4x8(packed.x).rgb;
            vec2 be = unpackHalf2x16(packed.z);
            mat_base_r = vec4(unpackHalf2x16(packed.y), be.x, orm.g);
#endif
        }
    }
    s_vis[tid] = vis_xy;
    s_depth[tid] = z_ndc;
    s_normal[tid] = norm;
#ifdef VELA_MATERIALS
    s_base[tid] = mat_base_r;
#endif
    barrier();

    // Step 2: Per-2x2-quad homogeneity check (16 quad leaders).
    uint qx = lx >> 1u;
    uint qy = ly >> 1u;
    uint q = qy * 4u + qx;
    uint lane = (ly & 1u) * 2u + (lx & 1u);

    if (lane == 0u) {
        uint mode = QUAD_FINE;
        bool quad_in_bounds = (tile_origin.x + int(qx * 2u + 1u) < sz.x)
            && (tile_origin.y + int(qy * 2u + 1u) < sz.y);
        if (debug_mode == 0u && quad_in_bounds) {
            uint q_base = (qy * 2u) * 8u + (qx * 2u);
            uint i0 = q_base;
            uint i1 = q_base + 1u;
            uint i2 = q_base + 8u;
            uint i3 = q_base + 9u;
            uint v0 = s_vis[i0].x;
            uint v1 = s_vis[i1].x;
            uint v2 = s_vis[i2].x;
            uint v3 = s_vis[i3].x;
            if ((v0 | v1 | v2 | v3) == 0u) {
                if (fog_u.vol_flags.x == 0u) {
                    mode = QUAD_CLEAR_SKY;
                } else if (vrs_u.flags.x != 0u) {
                    mode = QUAD_COARSE_SKY;
                }
            } else if (v0 != 0u && v0 == v1 && v0 == v2 && v0 == v3) {
                uint row = (v0 & 0x7FFFFFFFu) - 1u;
                Instance inst = instances[row];
                if (inst.base.w != FOLIAGE && inst.base.w > -16.0) {
                    float rough = instance_roughness(inst.glow.w);
#ifdef VELA_MATERIALS
                    float min_orm_r = min(
                        min(s_base[i0].a, s_base[i1].a),
                        min(s_base[i2].a, s_base[i3].a)
                    );
                    rough *= min_orm_r;
#endif
                    bool rough_ok = rough >= vrs_u.params.z;
                    vec3 n0 = s_normal[i0];
                    float min_ndot = min(
                        dot(n0, s_normal[i1]),
                        min(dot(n0, s_normal[i2]), dot(n0, s_normal[i3]))
                    );
                    bool norm_ok = min_ndot >= vrs_u.params.x;
                    float z0 = s_depth[i0];
                    float z1 = s_depth[i1];
                    float z2 = s_depth[i2];
                    float z3 = s_depth[i3];
                    float min_z = min(min(z0, z1), min(z2, z3));
                    float max_z = max(max(z0, z1), max(z2, z3));
                    bool depth_ok = (max_z - min_z) <= vrs_u.params.y * max(max_z, 1e-4);
                    bool mat_ok = true;
#ifdef VELA_MATERIALS
                    vec3 c0 = s_base[i0].rgb;
                    vec3 dmax = max(
                        abs(s_base[i1].rgb - c0),
                        max(abs(s_base[i2].rgb - c0), abs(s_base[i3].rgb - c0))
                    );
                    mat_ok = max(dmax.r, max(dmax.g, dmax.b)) <= 0.06;
#endif
                    if (rough_ok && norm_ok && depth_ok && mat_ok) {
                        mode = QUAD_COARSE_OPAQUE;
                    }
                }
            }
        }
        s_quad_mode[q] = mode;
    }
    barrier();

    // Step 3: Shared-memory workgroup pixel compaction (zero SIMD idle waste).
    uint q_mode = s_quad_mode[q];
    uint leader_lane = (vrs_u.flags.y != 0u) ? (fog_u.vol_flags.w & 3u) : 0u;
    bool need_shade = in_bounds
        && (q_mode == QUAD_FINE
            || ((q_mode == QUAD_COARSE_OPAQUE || q_mode == QUAD_COARSE_SKY) && lane == leader_lane));
    if (need_shade) {
        uint slot = atomicAdd(s_work_count, 1u);
        s_work_px[slot] = tid;
    }
    barrier();

    uint work_total = s_work_count;
    if (tid < work_total) {
        uint work_idx = s_work_px[tid];
        uint wx = work_idx & 7u;
        uint wy = work_idx >> 3u;
        ivec2 wpx = tile_origin + ivec2(int(wx), int(wy));
        s_shaded[work_idx] = shade_pixel_full(wpx, s_vis[work_idx]);
    }
    barrier();

    // Step 4: Direct write or edge-preserving bilateral reconstruction.
    if (!in_bounds) {
        return;
    }
    if (q_mode == QUAD_CLEAR_SKY) {
        imageStore(hdr_out, px, vec4(resolve_color(vrs_u.clear_color.rgb), vrs_u.clear_color.a));
        return;
    }
    if (q_mode == QUAD_FINE || lane == leader_lane) {
        imageStore(hdr_out, px, s_shaded[tid]);
        return;
    }

    uint lead_dx = leader_lane & 1u;
    uint lead_dy = leader_lane >> 1u;
    uint own_x = qx * 2u + lead_dx;
    uint own_y = qy * 2u + lead_dy;
    uint own_idx = own_y * 8u + own_x;

    int step_x = (int(lx) < int(own_x)) ? -1 : ((int(lx) > int(own_x)) ? 1 : 0);
    int step_y = (int(ly) < int(own_y)) ? -1 : ((int(ly) > int(own_y)) ? 1 : 0);

    float own_w = max(0.0, 1.0 - 0.5 * abs(float(own_x) - float(lx)))
        * max(0.0, 1.0 - 0.5 * abs(float(own_y) - float(ly)));
    own_w = max(own_w, 1e-4);
    vec4 sum_c = s_shaded[own_idx] * own_w;
    float sum_w = own_w;

    uint my_vis_x = s_vis[tid].x;
    float my_z = s_depth[tid];
    vec3 my_n = s_normal[tid];
#ifdef VELA_MATERIALS
    vec3 my_base = s_base[tid].rgb;
#endif

    if (step_x != 0) {
        accum_neighbor_bilateral(
            tile_origin, sz, lx, ly, q_mode, lead_dx, lead_dy,
            int(qx) + step_x, int(qy), int(lx) + step_x, int(ly),
            my_vis_x, my_z, my_n,
#ifdef VELA_MATERIALS
            my_base,
#endif
            sum_c, sum_w
        );
    }
    if (step_y != 0) {
        accum_neighbor_bilateral(
            tile_origin, sz, lx, ly, q_mode, lead_dx, lead_dy,
            int(qx), int(qy) + step_y, int(lx), int(ly) + step_y,
            my_vis_x, my_z, my_n,
#ifdef VELA_MATERIALS
            my_base,
#endif
            sum_c, sum_w
        );
    }
    if (step_x != 0 && step_y != 0) {
        accum_neighbor_bilateral(
            tile_origin, sz, lx, ly, q_mode, lead_dx, lead_dy,
            int(qx) + step_x, int(qy) + step_y, int(lx) + step_x, int(ly) + step_y,
            my_vis_x, my_z, my_n,
#ifdef VELA_MATERIALS
            my_base,
#endif
            sum_c, sum_w
        );
    }

    imageStore(hdr_out, px, sum_c / max(sum_w, 1e-5));
}
#endif
