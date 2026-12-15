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
    vec4 view_pos_inv_cos;
};

layout(set = 0, binding = 1) uniform texture2DArray shadow_array;
layout(set = 0, binding = 2) uniform texture2DArray static_shadow_array;
layout(set = 0, binding = 3) uniform samplerShadow shadow_sampler;
layout(set = 0, binding = 4) uniform texture2D half_depth_tex;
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

// Compute orthographic shadow-space UVZ coordinate for world point `p`.
vec3 world_to_csm_uvz(uint c, vec3 p) {
    vec4 sc = gr.cascade_vp[c] * vec4(p, 1.0);
    return vec3(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5, sc.z);
}

#ifdef ENTRY_god_rays_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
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
    vec3 ray_vec = h_far.xyz / w_far;
    vec3 ray_dir = normalize(ray_vec);

    float max_dist = gr.eye_and_max.w;
    float ray_len = max_dist;
    if (z_ndc > 1e-7) {
        vec4 h_hit = gr.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
        float w_hit = (abs(h_hit.w) < 1e-18) ? 1e-18 : h_hit.w;
        ray_len = min(length(h_hit.xyz / w_hit), max_dist);
    }

    uint total_steps = clamp(gr.counts_and_flags.x, 4u, 64u);
    uint cascade_count = min(gr.counts_and_flags.z, 4u);
    uint layers = gr.counts_and_flags.w & 255u;
    float frame_phase = float((gr.counts_and_flags.w >> 8u) & 63u);
    float jitter = spatial_noise(vec2(gid), frame_phase);

    float ext = max(gr.sun_rad_ext.w, 1e-4);
    float mu = dot(ray_dir, gr.sun_dir_g.xyz);
    uint phase_mode = uint(gr.sun_dir_g.w + 0.5);
    float phase = eval_phase_fn(phase_mode, gr.phase_a, gr.phase_b, mu);

    // View-space forward projection factor `d_view_z / d_t` for exact cascade interval splitting.
    float view_z_rate = max(dot(gr.view_z_row.xyz, ray_dir), 1e-4);
    float splits[5];
    splits[0] = 0.0;
    splits[1] = gr.cascade_end.x;
    splits[2] = gr.cascade_end.y;
    splits[3] = gr.cascade_end.z;
    splits[4] = gr.cascade_end.w;

    vec3 eye = gr.eye_and_max.xyz;
    float accum_lit = 0.0;
    float accum_t = 1.0;

    if (cascade_count > 0u && ray_len > 0.05) {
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
        for (uint c = 0u; c < cascade_count; c = c + 1u) {
            float ta = splits[c] / view_z_rate;
            float tb = min(ray_len, splits[c + 1u] / view_z_rate);
            if (tb <= ta + 1e-4) {
                continue;
            }
            float span = tb - ta;
            uint steps_c = max(1u, uint(round(float(total_steps) * (span / max(ray_len, 1e-3)))));
            float dt = span / float(steps_c);
            float step_trans = exp(-ext * dt);
            float step_int = dt * phi1_neg(ext * dt);

            // Pre-project start point and linear step into orthographic CSM UVZ space ONCE.
            vec3 p0 = eye + ray_dir * (ta + dt * jitter);
            vec3 p1 = p0 + ray_dir * dt;
            vec3 uvw = world_to_csm_uvz(c, p0);
            vec3 duvw = world_to_csm_uvz(c, p1) - uvw;

            // A representative blocker distance converts the angular radius
            // to a world footprint; keep it continuous across cascade scales.
            vec3 row_x = vec3(gr.cascade_vp[c][0].x, gr.cascade_vp[c][1].x, gr.cascade_vp[c][2].x);
            float penumbra = 0.5 * length(row_x) * min(6.0, max_dist * 0.15) * gr.light_z_params.w;
            for (uint s = 0u; s < steps_c; s = s + 1u) {
                vec3 tap = uvw;
                if (soft_sun) {
                    float radius = penumbra * sqrt(fract(jitter + float(s) * 0.754878));
                    tap += vec3(disk * radius, 0.0);
                    disk = turn * disk;
                }
                float vis = volume_shadow(c, tap, layers);
                accum_lit = accum_lit + accum_t * vis * step_int;
                accum_t = accum_t * step_trans;
                uvw = uvw + duvw;
            }
        }
    } else if (ray_len > 0.05) {
        float u = ext * ray_len;
        accum_lit = ray_len * phi1_neg(u);
        accum_t = exp(-u);
    }

    vec3 inscatter = gr.sun_rad_ext.xyz * (accum_lit * ext * phase * gr.camera_depth.w);

    // Analytically bounded [t_min, min(t_max, ray_len)] local spot/point light shafts.
    uint local_steps = min(gr.counts_and_flags.y, 16u);
    if (local_steps > 0u && gr.light_grid_dims.x > 0u && gr.light_grid_dims.y > 0u) {
        uvec2 full_px = gid * 2u;
        uvec2 tile_xy = min(full_px >> uvec2(gr.light_grid_dims.w), gr.light_grid_dims.xy - uvec2(1u));
        float mid_depth = min(ray_len * 0.5, max_dist) * view_z_rate;
        float z_arg = max(mid_depth * gr.light_z_params.x + gr.light_z_params.y, 1.0);
        uint z_slice = min(uint(max(log2(z_arg) * gr.light_z_params.z, 0.0)), gr.light_grid_dims.z - 1u);
        uint cell_idx = (z_slice * gr.light_grid_dims.y + tile_xy.y) * gr.light_grid_dims.x + tile_xy.x;
        uvec2 header = cell_headers[cell_idx];
        uint lcount = min(header.x, 8u);
        uint lstart = header.y;
        for (uint li = 0u; li < lcount; li = li + 1u) {
            GpuLocalLight light = lights[cell_indices[lstart + li]];
            vec3 oc = eye - light.world_pos_radius.xyz;
            float rad = light.world_pos_radius.w;
            float b = dot(ray_dir, oc);
            float h = b * b - (dot(oc, oc) - rad * rad);
            if (h <= 0.0) {
                continue;
            }
            float sh = sqrt(h);
            float t0 = max(-b - sh, 0.0);
            float t1 = min(-b + sh, ray_len);
            if (t1 <= t0 + 1e-3) {
                continue;
            }
            float dt_l = (t1 - t0) / float(local_steps);
            float inv_r2 = 1.0 / max(rad * rad, 1e-4);
            float sum_l = 0.0;
            for (uint s = 0u; s < local_steps; s = s + 1u) {
                float t_cur = t0 + (float(s) + jitter) * dt_l;
                vec3 pos = eye + ray_dir * t_cur;
                vec3 to_l = light.world_pos_radius.xyz - pos;
                float d2 = dot(to_l, to_l);
                float r2 = d2 * inv_r2;
                if (r2 < 1.0) {
                    float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                    float att = (win * win) / (d2 + 0.5);
                    if (light.spot_dir_cos.w > -1.5) {
                        vec3 ldir = to_l * inversesqrt(max(d2, 1e-6));
                        float cone = clamp((dot(ldir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.view_pos_inv_cos.w, 0.0, 1.0);
                        att = att * cone * cone;
                    }
                    sum_l = sum_l + att * exp(-ext * t_cur);
                }
            }
            float beam = 1.0 - exp(-sum_l * dt_l * ext);
            inscatter = inscatter + light.color_falloff.rgb * (beam * 0.35 * gr.camera_depth.w);
        }
    }

    vec4 out_val = sanitize_positive_finite(vec4(inscatter, accum_t));
    imageStore(god_rays_out, ivec2(gid), out_val);
}
#endif
