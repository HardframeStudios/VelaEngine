#version 450
// Implementation 4: Half-Resolution Pre-Split CSM Shadow-Space Raymarched Volumetric God-Rays
// & Analytically Bounded Spot/Point Shafts (inspired by iX-Ray 1.6 STCoP + Toth 2009 + Killzone 2014).
//
// Key speed trick: Cascade interval splitting and ray projection into orthographic CSM UVZ space
// execute OUTSIDE the inner raymarch loop, reducing every step to 1 vec3 addition + 1 HW PCF tap!

#include "common.glsl"
#include "fog_common.glsl"

layout(std140, set = 0, binding = 0) uniform GodRayUniform {
    mat4 inv_clip_rel;
    mat4 cascade_vp[4];
    mat4 movable_vp[4];
    vec4 cascade_end;
    vec4 view_z_row;
    vec4 eye_and_max;      // xyz = eye, w = max_distance
    vec4 sun_dir_g;        // xyz = sun_dir, w = phase_mode_f
    vec4 sun_rad_ext;      // xyz = sun_radiance, w = extinction
    vec4 half_viewport;    // half_w, half_h, inv_half_w, inv_half_h
    vec4 light_z_params;   // b, o, s, sun angular radius
    uvec4 light_grid_dims; // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 counts_and_flags;// steps, local_steps, cascade_count, shadow layers | (frame << 8)
    vec4 phase_a;
    vec4 phase_b;
    vec4 camera_depth;     // near, far, is_ortho, intensity
} gr;

struct GpuLocalLight {
    vec4 world_pos_radius;
    vec4 color_falloff;
    vec4 spot_dir_cos;
    vec4 attenuation;
};

// One array of shadow maps: a layer per cascade for casters that move (or for
// all of them without a cache), then a layer per cascade of the static cache.
layout(set = 0, binding = 1) uniform texture2DArray shadow_array;
layout(set = 0, binding = 3) uniform samplerShadow shadow_sampler;
layout(set = 0, binding = 4) uniform texture2D half_depth_tex;
#ifdef VELA_LOCAL_SHADOWS
struct LocalShadowSlot {
    mat4 view_proj;
    vec4 apex_inv_res;
    vec4 params; // x = depth_bias, y = normal_bias, z = sample_layer, w = far
};
layout(set = 0, binding = 9) uniform texture2DArray local_shadow_array;
layout(std140, set = 0, binding = 10) uniform LocalShadows {
    uvec4 counts;
    LocalShadowSlot slots[32];
} local_shadows;

uint vol_local_point_face(vec3 dir) {
    vec3 a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        return (dir.x >= 0.0) ? 0u : 1u;
    }
    if (a.y >= a.z) {
        return (dir.y >= 0.0) ? 2u : 3u;
    }
    return (dir.z >= 0.0) ? 4u : 5u;
}

float vol_local_shadow(GpuLocalLight light, vec3 world_pos) {
    uint slot_p1 = uint(light.attenuation.y + 0.5);
    if (slot_p1 == 0u) {
        return 1.0;
    }
    uint slot_idx = slot_p1 - 1u;
    if (light.spot_dir_cos.w >= -2.5 && light.spot_dir_cos.w <= -1.5) {
        slot_idx = slot_idx + vol_local_point_face(world_pos - light.world_pos_radius.xyz);
    }
    if (slot_idx >= local_shadows.counts.x || slot_idx >= 32u) {
        return 1.0;
    }
    LocalShadowSlot slot = local_shadows.slots[slot_idx];
    vec4 clip = slot.view_proj * vec4(world_pos, 1.0);
    if (clip.w <= 1e-5) {
        return 0.0;
    }
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    float ref_z = clamp(ndc.z + slot.params.x, 0.0, 1.0);
    float inv_res = slot.apex_inv_res.w;
    uv = clamp(uv, vec2(inv_res * 0.5), vec2(1.0 - inv_res * 0.5));
    return texture(sampler2DArrayShadow(local_shadow_array, shadow_sampler), vec4(uv, slot.params.z, ref_z));
}
#endif

layout(std430, set = 0, binding = 5) readonly buffer LightsBuf {
    GpuLocalLight lights[];
};
layout(std430, set = 0, binding = 6) readonly buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
layout(std430, set = 0, binding = 7) readonly buffer CellIndicesBuf {
    uint cell_indices[];
};
layout(set = 0, binding = 8, rgba16f) uniform writeonly image2D god_rays_out;

#include "volume_shadow.glsl"

#ifdef ENTRY_god_rays_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// An 8x8 half-resolution group covers 16x16 full-resolution pixels,
// aligned to one light tile (16, 32 or 64 pixels). One lane per slice
// compares adjacent lists for all rays in the group.
shared uint same_as_next[64];

// Equal cell memberships can share one ray/sphere intersection per
// light. The allocator's overflow sentinel denotes the full light list.
bool same_lights(uvec2 a, uvec2 b) {
    if (a.x != b.x) { return false; }
    if (a.y == b.y) { return true; }
    if (a.y == 0xffffffffu || b.y == 0xffffffffu) { return false; }
    for (uint i = 0u; i < a.x; ++i) {
        if (cell_indices[a.y + i] != cell_indices[b.y + i]) { return false; }
    }
    return true;
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    uint local_steps = min(gr.counts_and_flags.y, 16u);
    bool local_on = local_steps > 0u
        && gr.light_grid_dims.x > 0u
        && gr.light_grid_dims.y > 0u
        && gr.light_grid_dims.z > 0u;
    // Froxels already own the near part of the ray. For the remaining
    // tail go straight to its first cell instead of scanning the column.
    bool merge = local_on
        && gr.light_grid_dims.z > 1u
        && gr.light_grid_dims.z <= 64u
        && (fog_u.vol_flags.x & STAGE_FROXEL_FOG) == 0u;
    uint stride = gr.light_grid_dims.x * gr.light_grid_dims.y;
    uvec2 tile = min(
        (gl_WorkGroupID.xy * 16u) >> uvec2(gr.light_grid_dims.w),
        max(gr.light_grid_dims.xy, uvec2(1u)) - uvec2(1u)
    );
    uint column = tile.y * gr.light_grid_dims.x + tile.x;
    if (merge) {
        uint z = gl_LocalInvocationIndex;
        same_as_next[z] = 0u;
        if (z + 1u < gr.light_grid_dims.z) {
            uint cell = z * stride + column;
            same_as_next[z] = same_lights(cell_headers[cell], cell_headers[cell + stride]) ? 1u : 0u;
        }
        // Edge lanes must load their slice before any early return.
        barrier();
    }
    uint hw = uint(gr.half_viewport.x);
    uint hh = uint(gr.half_viewport.y);
    if (gid.x >= hw || gid.y >= hh) {
        return;
    }

    vec2 uv = (vec2(gid) + vec2(0.5)) * gr.half_viewport.zw;
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float z_ndc = texelFetch(half_depth_tex, ivec2(gid), 0).r;

    vec4 h_far = gr.inv_clip_rel * vec4(ndc.x, ndc.y, 0.0, 1.0);
    float w_far = (abs(h_far.w) < 1e-18) ? ((h_far.w < 0.0) ? -1e-18 : 1e-18) : h_far.w;
    vec3 ray_offset;
    vec3 ray_dir = volume_ray(h_far.xyz / w_far, gr.view_z_row.xyz, gr.camera_depth.z > 0.5, ray_offset);
    vec3 eye = gr.eye_and_max.xyz + ray_offset;
    float view_z_rate = axial_rate(gr.view_z_row.xyz, ray_dir);
    float max_dist = gr.eye_and_max.w;
    float ray_len = min(max_dist, fog_u.distance_params.z);
    if (z_ndc > 1e-7) {
        vec4 h_hit = gr.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
        float w_hit = (abs(h_hit.w) < 1e-18) ? 1e-18 : h_hit.w;
        ray_len = min(length(h_hit.xyz / w_hit - ray_offset), max_dist);
    }

    // Replace, rather than add to, the analytic direct source on this interval.
    // Only a standalone shaft pass defines its own finite homogeneous medium.
    bool shared_fog = (fog_u.vol_flags.x & STAGE_HEIGHT_FOG) != 0u;
    float ray_start = froxel_handoff(view_z_rate);
    if (shared_fog) { ray_start = max(ray_start, fog_u.distance_params.x); }
    if (ray_len <= ray_start || gr.camera_depth.w <= 0.0) {
        imageStore(god_rays_out, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    float obs_y = min(eye.y, fog_u.clear_and_observer.w);
    uint total_steps = clamp(gr.counts_and_flags.x, 4u, 64u);
    uint cascade_count = min(gr.counts_and_flags.z, 4u);
    uint layers = gr.counts_and_flags.w & 255u;
    float frame_phase = float((gr.counts_and_flags.w >> 8u) & 63u);
    float jitter = spatial_noise(vec2(gid), frame_phase);

    float ext = gr.sun_rad_ext.w;
    float mu = dot(ray_dir, gr.sun_dir_g.xyz);
    uint phase_mode = uint(gr.sun_dir_g.w + 0.5);
    float phase = eval_phase_fn(phase_mode, gr.phase_a, gr.phase_b, mu);

    float splits[5];
    splits[0] = 0.0;
    splits[1] = gr.cascade_end.x;
    splits[2] = gr.cascade_end.y;
    splits[3] = gr.cascade_end.z;
    splits[4] = gr.cascade_end.w;

    float accum_lit = 0.0;
    float accum_t = 1.0;
    // sun_optical_depth() per layer is density / rate, or opaque when a
    // nonempty layer does not thin out towards the sun. Both are per frame.
    vec2 sun_rate = vec2(fog_u.layer0.z, fog_u.layer1.z) * gr.sun_dir_g.y;
    vec2 sun_scale = mix(vec2(0.0), 1.0 / max(sun_rate, vec2(1e-30)), greaterThan(sun_rate, vec2(0.0)));
    bvec2 sun_blocked = bvec2(fog_u.layer0.x > 0.0 && sun_rate.x <= 0.0, fog_u.layer1.x > 0.0 && sun_rate.y <= 0.0);
    float sun_floor = any(sun_blocked) ? 1e30 : 0.0;

    {
        // Distribute the existing taps across a finite solar disk. Rotate by
        // the golden angle at each step, avoiding a second shadow fetch or
        // a per-step trig call. A zero radius preserves the point-light path.
        bool soft_sun = gr.light_z_params.w > 0.0;
        vec2 disk = vec2(0.0);
        if (soft_sun) {
            float angle = 6.2831853 * spatial_noise(vec2(gid.yx), frame_phase + 17.0);
            disk = vec2(cos(angle), sin(angle));
        }
        mat2 turn = mat2(-0.737369, 0.675490, -0.675490, -0.737369);
        // A final unshadowed interval also handles disabled CSM. Extinction
        // must continue beyond the last map, never stop at its split plane.
        for (uint interval = 0u; interval <= cascade_count; interval = interval + 1u) {
            bool mapped = interval < cascade_count;
            uint c = min(interval, 3u);
            float ta = max(ray_start, splits[interval] / view_z_rate);
            float tb = mapped ? min(ray_len, splits[c + 1u] / view_z_rate) : ray_len;
            if (tb <= ta) { continue; }
            float span = tb - ta;
            uint steps_c = max(1u, uint(round(float(total_steps) * (span / (ray_len - ray_start)))));
            float dt = span / float(steps_c);

            // Pre-project start point and linear step into orthographic CSM UVZ space ONCE.
            vec3 p0 = eye + ray_dir * (ta + dt * jitter);
            vec3 p1 = p0 + ray_dir * dt;
            vec3 uvw = volume_uvz(gr.cascade_vp[c], p0);
            vec3 duvw = volume_uvz(gr.cascade_vp[c], p1) - uvw;
            vec3 live = volume_uvz(gr.movable_vp[c], p0);
            vec3 dlive = volume_uvz(gr.movable_vp[c], p1) - live;

            // A representative blocker distance converts the angular radius
            // to a world footprint; keep it continuous across cascade scales.
            vec3 row_x = vec3(gr.cascade_vp[c][0].x, gr.cascade_vp[c][1].x, gr.cascade_vp[c][2].x);
            float penumbra = 0.5 * length(row_x) * min(6.0, max_dist * 0.15) * gr.light_z_params.w;
            vec3 live_x = vec3(gr.movable_vp[c][0].x, gr.movable_vp[c][1].x, gr.movable_vp[c][2].x);
            float live_scale = length(live_x) / max(length(row_x), 1e-8);
            // Equal steps along a ray see each exponential layer in geometric
            // progression. Anchor the densities once per interval: a step then
            // costs two exponentials, for the path to the sun and for itself.
            vec2 step_depth = vec2(dt);
            vec2 sigma_step = vec2(ext, 0.0);
            vec2 sigma_sun = vec2(0.0);
            vec2 ratio = vec2(1.0);
            float y_step = obs_y + ray_dir.y * (ta + ((ray_dir.y < 0.0) ? dt : 0.0));
            float y_sun = obs_y + ray_dir.y * (ta + dt * jitter);
            float dy_step = ray_dir.y * dt;
            bool recur_safe = false;
            if (shared_fog) {
                vec2 base_d = vec2(fog_u.layer0.x, fog_u.layer1.x);
                vec2 heights = vec2(fog_u.layer0.y, fog_u.layer1.y);
                vec2 falloff = vec2(fog_u.layer0.z, fog_u.layer1.z);
                float dh = abs(dy_step);
                step_depth = dt * vec2(phi1_neg(falloff.x * dh), phi1_neg(falloff.y * dh));
                // Check whether both interval endpoints stay inside the un-clamped,
                // non-underflowing/non-overflowing exponent range for active layers.
                float y_min = min(obs_y + ray_dir.y * ta, obs_y + ray_dir.y * tb);
                float y_max = max(obs_y + ray_dir.y * ta, obs_y + ray_dir.y * tb);
                bvec2 active_l = greaterThan(base_d, vec2(0.0));
                vec2 e_lo = mix(vec2(0.0), -falloff * (y_max - heights), active_l);
                vec2 e_hi = mix(vec2(0.0), -falloff * (y_min - heights), active_l);
                recur_safe = all(greaterThan(e_lo, vec2(-75.0)))
                    && all(lessThan(e_hi, vec2(35.0)))
                    && all(lessThan(base_d, vec2(1e20)));
                if (recur_safe) {
                    sigma_step = height_density(y_step);
                    sigma_sun = height_density(y_sun);
                    ratio = exp(clamp(-falloff * dy_step, vec2(-75.0), vec2(35.0)));
                }
            }
            float sun_fade = exp(-ext * max_dist);
            for (uint s = 0u; s < steps_c; s = s + 1u) {
                vec3 offset = vec3(0.0);
                if (soft_sun) {
                    float radius = penumbra * sqrt(fract(jitter + float(s) * 0.754878));
                    offset = vec3(disk * radius, 0.0);
                    disk = turn * disk;
                }
                float vis = mapped ? volume_shadow(c, uvw + offset, live + offset * live_scale, layers) : 1.0;
                if (shared_fog && !recur_safe) {
                    sigma_step = height_density(y_step);
                    sigma_sun = height_density(y_sun);
                    y_step += dy_step;
                    y_sun += dy_step;
                }
                float tau = dot(sigma_step, step_depth);
                if (shared_fog) {
                    sun_fade = exp(-(dot(sigma_sun, sun_scale) + sun_floor));
                    if (recur_safe) {
                        sigma_step *= ratio;
                        sigma_sun *= ratio;
                    }
                }
                // tau * phi1(-tau) is 1 - exp(-tau): share the exponential with the transmittance.
                float fade = exp(-tau);
                float scattered = (tau < 1e-2)
                    ? tau * (1.0 + tau * (-0.5 + tau * (0.16666667 - tau * 0.041666668)))
                    : 1.0 - fade;
                accum_lit += accum_t * vis * sun_fade * scattered;
                accum_t *= fade;
                uvw += duvw;
                live += dlive;
            }
        }
    }

    vec3 inscatter = gr.sun_rad_ext.xyz * (accum_lit * phase * gr.camera_depth.w);

    // Analytically bounded [t_min, min(t_max, ray_len)] local spot/point light shafts.
    if (local_on) {
        // A shaft can cross many light cells. Keep each light's quadrature
        // fixed over its sphere; a tap belongs to just one half-open cell.
        vec3 zp = gr.light_z_params.xyz;
        float first_z = max(ray_start * view_z_rate * zp.x + zp.y, 1.0);
        uint first = min(uint(log2(first_z) * zp.z), gr.light_grid_dims.z - 1u);
        float cell_start = ray_start;
        for (uint z_slice = first; z_slice < gr.light_grid_dims.z; z_slice += 1u) {
            // The quadrature is fixed over the sphere, not the cell. Removing
            // an interior boundary keeps the same taps in this half-open range.
            if (merge) {
                while (same_as_next[z_slice] != 0u) { z_slice += 1u; }
            }
            float cell_end = ray_len;
            if (z_slice + 1u < gr.light_grid_dims.z) {
                float edge = (exp2(float(z_slice + 1u) / zp.z) - zp.y) / max(zp.x, 1e-7);
                cell_end = min(edge / view_z_rate, ray_len);
            }
            uvec2 header = cell_headers[z_slice * stride + column];
            uint lcount = header.x;
            uint lstart = header.y;
            for (uint li = 0u; li < lcount; li = li + 1u) {
                uint light_id = li;
                if (lstart != 0xffffffffu) { light_id = cell_indices[lstart + li]; }
                GpuLocalLight light = lights[light_id];
                vec3 oc = eye - light.world_pos_radius.xyz;
                float rad = light.world_pos_radius.w;
                float b = dot(ray_dir, oc);
                vec3 perp = oc - ray_dir * b;
                float h = rad * rad - dot(perp, perp);
                if (h <= 0.0) {
                    continue;
                }
                float sh = sqrt(h);
                float t0 = max(-b - sh, ray_start);
                float t1 = min(-b + sh, ray_len);
                if (t1 <= t0 + 1e-3 || t1 <= cell_start || t0 >= cell_end) { continue; }
                float dt_l = (t1 - t0) / float(local_steps);
                float inv_r2 = 1.0 / max(rad * rad, 1e-4);
                float sum_l = 0.0;
                // A light spans many cells but each tap belongs to one: visit
                // only the taps near this cell. The exact test below still
                // decides, so one tap of slack on either side costs nothing.
                float inv_dt = 1.0 / dt_l;
                uint s_first = uint(clamp((cell_start - t0) * inv_dt - jitter - 1.0, 0.0, float(local_steps)));
                uint s_end = uint(clamp((cell_end - t0) * inv_dt - jitter + 2.0, 0.0, float(local_steps)));
                for (uint s = s_first; s < s_end; s = s + 1u) {
                    float t_cur = t0 + (float(s) + jitter) * dt_l;
                    if (t_cur < cell_start || t_cur >= cell_end) { continue; }
                    vec3 pos = eye + ray_dir * t_cur;
                    vec3 to_l = light.world_pos_radius.xyz - pos;
                    float d2 = dot(to_l, to_l);
                    float r2 = d2 * inv_r2;
                    if (r2 < 1.0) {
                        vec3 ldir = to_l * inversesqrt(max(d2, 1e-6));
                        float att;
                        if (light.spot_dir_cos.w < -2.5) {
                            float front = max(dot(ldir, -light.spot_dir_cos.xyz), 0.0);
                            float area = 4.0 * light.attenuation.x * light.attenuation.z;
                            att = distance_attenuation(max(d2, 0.5), r2, 2.0, light.color_falloff.w) * area * front;
                        } else {
                            att = distance_attenuation(max(d2, 0.5), r2, light.attenuation.x, light.color_falloff.w);
                            if (light.spot_dir_cos.w > -1.5) {
                                float cone = clamp((dot(ldir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.attenuation.w, 0.0, 1.0);
                                att = att * cone * cone;
                            }
                        }
                        if (att > 1e-5) {
#ifdef VELA_LOCAL_SHADOWS
                            att *= vol_local_shadow(light, pos);
                            if (att <= 1e-5) {
                                continue;
                            }
#endif
                            float a = t0 + float(s) * dt_l;
                            float prior = shared_fog ? height_tau(obs_y, ray_dir.y, ray_start, a) : ext * (a - ray_start);
                            float tau = shared_fog ? height_tau(obs_y, ray_dir.y, a, a + dt_l) : ext * dt_l;
                            vec3 l = to_l * inversesqrt(max(d2, 1e-6));
                            float ph = hg_phase(dot(ray_dir, l), clamp(gr.phase_a.y, -0.85, 0.85));
                            sum_l += att * ph * exp(-prior) * (tau * phi1_neg(tau));
                        }
                    }
                }
                inscatter += light.color_falloff.rgb * (sum_l * gr.camera_depth.w);
            }
            if (cell_end >= ray_len) { break; }
            cell_start = cell_end;
        }
    }

    vec4 out_val = sanitize_positive_finite(vec4(inscatter, accum_t));
    imageStore(god_rays_out, ivec2(gid), out_val);
}
#endif
