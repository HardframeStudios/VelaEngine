#version 450
// Implementation 5 (Pass 1/2): Unified 3D Froxel Volumetric Scattering Injection
// (Unreal Engine VolumetricFog + Frostbite Hillaire SIGGRAPH 2015 + Wrenninge Oz Multi-Scattering).
//
// Features:
// - HZB conservative-depth early-exit via DepthPyramid (skips occluded froxels behind walls)
// - Wall anti-leaking depth constraint clamping slice offset in front of opaque surfaces
// - Dual-layer exponential height fog + tile-culled LocalFogVolume density voxelization
// - CSM + Static Shadow Cache directional sun + Jendersie-d'Eon Mie phase + Wrenninge multi-scattering
// - Forward+ LightGrid clustered point/spot volumetric scattering with singularity guard
// - Temporal reprojection via prev_clip_rel + 7-tap cross variance clamping + MakePositiveFinite

#include "common.glsl"
#include "fog_common.glsl"

layout(std140, set = 0, binding = 0) uniform FroxelUniform {
    mat4 inv_clip_rel;
    mat4 prev_clip_rel;
    mat4 cascade_vp[4];
    vec4 cascade_end;
    vec4 view_z_row;
    vec4 eye_and_near;      // xyz = eye, w = near
    vec4 sun_dir_max;       // xyz = sun_dir, w = froxel_max_dist
    vec4 sun_rad_hist;      // xyz = sun_radiance, w = history_weight
    vec4 sky_ambient;       // xyz = sky, w = phase_mode_f
    vec4 ground_ambient;    // xyz = ground, w = 0
    vec4 froxel_z_params;   // b, o, s, inv_nz
    vec4 light_z_params;    // b, o, s, 0
    vec4 jitter_and_ms;     // jx, jy, jz, ms_attenuation
    vec4 ms_params;         // ms_contribution, ms_eccentricity, hiz_mip_f, inv_nz
    vec4 layer0;            // density, height, falloff, 0
    vec4 layer1;            // density, height, falloff, 0
    vec4 inscatter_and_sun; // inscatter_rgb, sun_inscatter_intensity
    vec4 phase_a;
    vec4 phase_b;
    uvec4 froxel_dims;      // nx, ny, nz, tile_shift
    uvec4 light_grid_dims;  // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 lfv_dims;         // tiles_x, tiles_y, lfv_tile_shift, lfv_count
    uvec4 flags;            // vol_mask, cascade_count, cache_hit_mask, packed(ms_octaves, hist_valid, frame)
    vec4 camera_depth;      // near, far, is_ortho, 0
} fx;

struct GpuLocalLight {
    vec4 world_pos_radius;
    vec4 color_falloff;
    vec4 spot_dir_cos;
    vec4 view_pos_inv_cos;
};

layout(set = 0, binding = 1) uniform texture2DArray shadow_array;
layout(set = 0, binding = 2) uniform texture2DArray static_shadow_array;
layout(set = 0, binding = 3) uniform samplerShadow shadow_sampler;
layout(set = 0, binding = 4) uniform texture2D hiz_pyramid;
layout(set = 0, binding = 5) uniform texture3D history_tex;
layout(set = 0, binding = 6) uniform sampler linear_sampler;
layout(std430, set = 0, binding = 7) readonly buffer LightsBuf {
    GpuLocalLight lights[];
};
layout(std430, set = 0, binding = 8) readonly buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
layout(std430, set = 0, binding = 9) readonly buffer CellIndicesBuf {
    uint cell_indices[];
};
layout(std430, set = 0, binding = 10) readonly buffer LfvInstancesBuf {
    GpuFogVolume lfv_instances[];
};
layout(std430, set = 0, binding = 11) readonly buffer LfvTilesBuf {
    uint lfv_tiles[];
};
layout(set = 0, binding = 12, rgba16f) uniform writeonly image3D scatter_out;

float froxel_depth_from_slice_gl(float slice) {
    return max(exp2(slice / fx.froxel_z_params.z) - fx.froxel_z_params.y, 0.0) / max(fx.froxel_z_params.x, 1e-6);
}

float froxel_slice_from_depth_gl(float depth) {
    return log2(max(depth * fx.froxel_z_params.x + fx.froxel_z_params.y, 1.0)) * fx.froxel_z_params.z;
}

float sample_csm_froxel(vec3 world_p, float view_depth) {
    uint count = min(fx.flags.y, 4u);
    if (count == 0u) {
        return 1.0;
    }
    vec4 gt = vec4(
        (view_depth >= fx.cascade_end.x) ? 1.0 : 0.0,
        (view_depth >= fx.cascade_end.y) ? 1.0 : 0.0,
        (view_depth >= fx.cascade_end.z) ? 1.0 : 0.0,
        (view_depth >= fx.cascade_end.w) ? 1.0 : 0.0
    );
    uint c = min(uint(gt.x + gt.y + gt.z + gt.w), count - 1u);
    vec4 sc = fx.cascade_vp[c] * vec4(world_p, 1.0);
    vec2 uv = vec2(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || sc.z < 0.0 || sc.z > 1.0) {
        return 1.0;
    }
    float fl = float(c);
    if ((fx.flags.z & (1u << c)) != 0u) {
        return texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(uv, fl, sc.z));
    }
    return texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(uv, fl, sc.z));
}

#ifdef ENTRY_froxel_scatter_cs
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    if (gid.x >= fx.froxel_dims.x || gid.y >= fx.froxel_dims.y || gid.z >= fx.froxel_dims.z) {
        return;
    }

    vec2 inv_xy = vec2(1.0 / float(fx.froxel_dims.x), 1.0 / float(fx.froxel_dims.y));
    float z_near_slice = froxel_depth_from_slice_gl(float(gid.z));
    float z_far_slice = froxel_depth_from_slice_gl(float(gid.z + 1u));

    // HZB conservative-depth early-exit: Reverse-Z min-depth is farthest depth in the tile.
    int hiz_mip = int(fx.ms_params.z);
    ivec2 hiz_size = max(textureSize(hiz_pyramid, hiz_mip), ivec2(1));
    ivec2 hiz_coord = clamp(ivec2((vec2(gid.xy) + vec2(0.5)) * inv_xy * vec2(hiz_size)), ivec2(0), hiz_size - ivec2(1));
    float tile_min_z_ndc = texelFetch(hiz_pyramid, hiz_coord, hiz_mip).r;
    float tile_max_depth = fx.camera_depth.y;
    if (tile_min_z_ndc > 1e-7) {
        tile_max_depth = view_depth_from_ndc(
            tile_min_z_ndc,
            fx.camera_depth.x,
            fx.camera_depth.y,
            fx.camera_depth.z > 0.5
        );
        // Early-exit froxels strictly behind opaque geometry (+1 slice safety margin for trilinear).
        float prev_slice_near = froxel_depth_from_slice_gl(max(float(gid.z) - 1.0, 0.0));
        if (prev_slice_near > tile_max_depth) {
            imageStore(scatter_out, ivec3(gid), vec4(0.0));
            return;
        }
    }

    uint packed_flags = fx.flags.w;
    uint ms_octaves = clamp(packed_flags & 255u, 1u, 4u);
    bool hist_valid = ((packed_flags >> 8u) & 1u) != 0u;
    float frame_f = float((packed_flags >> 16u) & 255u);

    // Spatio-temporal jitter with wall anti-leaking Z offset clamping (UE FroxelGrid.ush).
    float ign = spatial_noise(vec2(gid.xy) + vec2(float(gid.z) * 17.0, float(gid.z) * 31.0), frame_f);
    float jz = hist_valid ? fract(fx.jitter_and_ms.z + ign) : 0.5;
    float slice_sample = float(gid.z) + jz;
    if (tile_min_z_ndc > 1e-7) {
        float surface_slice = froxel_slice_from_depth_gl(tile_max_depth) - 0.5;
        if (surface_slice < slice_sample && (slice_sample - surface_slice) < 1.25) {
            slice_sample = max(float(gid.z), surface_slice);
        }
    }
    float sample_depth = froxel_depth_from_slice_gl(slice_sample);

    vec2 uv_center = (vec2(gid.xy) + vec2(0.5)) * inv_xy;
    vec2 ndc = vec2(uv_center.x * 2.0 - 1.0, 1.0 - uv_center.y * 2.0);
    vec4 h_dir = fx.inv_clip_rel * vec4(ndc.x, ndc.y, 0.0, 1.0);
    float w_dir = (abs(h_dir.w) < 1e-18) ? ((h_dir.w < 0.0) ? -1e-18 : 1e-18) : h_dir.w;
    vec3 ray_dir = normalize(h_dir.xyz / w_dir);
    float inv_cos = clamp(1.0 / max(dot(fx.view_z_row.xyz, ray_dir), 0.15), 1.0, 3.5);
    vec3 rel_pos = ray_dir * (sample_depth * inv_cos);
    vec3 world_p = fx.eye_and_near.xyz + rel_pos;

    // 1. Media injection: dual-layer exponential height fog + voxelized Local Fog Volumes.
    float sigma_t = 0.0;
    vec3 sigma_s = vec3(0.0);
    vec3 emissive = vec3(0.0);
    if (fx.layer0.x > 0.0) {
        float d0 = fx.layer0.x * exp(clamp(-fx.layer0.z * (world_p.y - fx.layer0.y), -85.0, 40.0));
        sigma_t = sigma_t + d0;
        sigma_s = sigma_s + vec3(d0);
    }
    if (fx.layer1.x > 0.0) {
        float d1 = fx.layer1.x * exp(clamp(-fx.layer1.z * (world_p.y - fx.layer1.y), -85.0, 40.0));
        sigma_t = sigma_t + d1;
        sigma_s = sigma_s + vec3(d1);
    }

    if ((fx.flags.x & STAGE_LOCAL_FOG) != 0u && fx.lfv_dims.w > 0u) {
        uvec2 px_approx = gid.xy << uvec2(fx.froxel_dims.w);
        uvec2 lfv_tile = min(px_approx >> uvec2(fx.lfv_dims.z), fx.lfv_dims.xy - uvec2(1u));
        uint tile_idx = lfv_tile.y * fx.lfv_dims.x + lfv_tile.x;
        uint hdr = lfv_tiles[tile_idx];
        uint lfv_count = min(hdr & 0xFFFFu, 16u);
        uint lfv_word = hdr >> 16u;
        for (uint k = 0u; k < lfv_count; k = k + 1u) {
            uint packed_idx = lfv_tiles[lfv_word + (k >> 1u)];
            uint v_idx = ((k & 1u) == 0u) ? (packed_idx & 0xFFFFu) : (packed_idx >> 16u);
            GpuFogVolume vol = lfv_instances[v_idx];
            if (vol.meta.y != 0u) {
                float d_lfv = eval_lfv_point_density(vol, world_p);
                if (d_lfv > 1e-6) {
                    sigma_t = sigma_t + d_lfv;
                    sigma_s = sigma_s + vol.albedo_phase.rgb * d_lfv;
                    emissive = emissive + vol.emissive_scale.rgb * d_lfv;
                }
            }
        }
    }

    vec3 total_scatter = emissive;
    if (sigma_t > 1e-6) {
        // 2. Directional sun + CSM/Static shadow cache + Wrenninge multi-scattering octaves.
        float vis = sample_csm_froxel(world_p, sample_depth);
        float mu = dot(ray_dir, fx.sun_dir_max.xyz);
        uint phase_mode = uint(fx.sky_ambient.w + 0.5);
        float ms_a = fx.jitter_and_ms.w;
        float ms_b = fx.ms_params.x;
        float ms_c = fx.ms_params.y;
        float oct_contrib = 1.0;
        float oct_ecc = 1.0;
        float oct_atten = 1.0;
        float sun_phase_sum = 0.0;
        float approx_tau = max(sigma_t * 6.0, 0.0);
        for (uint o = 0u; o < ms_octaves; o = o + 1u) {
            vec4 pa = vec4(fx.phase_a.x, fx.phase_a.y * oct_ecc, fx.phase_a.z * oct_ecc, fx.phase_a.w);
            float ph = eval_phase_fn(phase_mode, pa, fx.phase_b, mu);
            float shadow_oct = mix(exp(-approx_tau * oct_atten), 1.0, vis);
            sun_phase_sum = sun_phase_sum + oct_contrib * ph * shadow_oct;
            oct_contrib = oct_contrib * ms_b;
            oct_ecc = oct_ecc * ms_c;
            oct_atten = oct_atten * ms_a;
        }
        vec3 sun_lit = fx.sun_rad_hist.xyz * (fx.inscatter_and_sun.w * sun_phase_sum);

        // 3. Rotated zonal-harmonic hemisphere ambient along `-ray_dir * g`.
        float g_sky = fx.phase_a.y;
        float hemi_t = clamp((-ray_dir.y * g_sky) * 0.5 + 0.5, 0.0, 1.0);
        vec3 sky_lit = mix(fx.ground_ambient.xyz, fx.sky_ambient.xyz, hemi_t) + fx.inscatter_and_sun.xyz * 0.5;

        // 4. Clustered Forward+ local lights with cell-radius singularity guard.
        vec3 local_lit = vec3(0.0);
        if (fx.light_grid_dims.x > 0u && fx.light_grid_dims.y > 0u) {
            uvec2 px_approx = gid.xy << uvec2(fx.froxel_dims.w);
            uvec2 ltile = min(px_approx >> uvec2(fx.light_grid_dims.w), fx.light_grid_dims.xy - uvec2(1u));
            float lz_arg = max(sample_depth * fx.light_z_params.x + fx.light_z_params.y, 1.0);
            uint lz_slice = min(uint(max(log2(lz_arg) * fx.light_z_params.z, 0.0)), fx.light_grid_dims.z - 1u);
            uint cell_idx = (lz_slice * fx.light_grid_dims.y + ltile.y) * fx.light_grid_dims.x + ltile.x;
            uvec2 header = cell_headers[cell_idx];
            uint lcount = min(header.x, 16u);
            uint lstart = header.y;
            float cell_bias_sq = max(0.25 * (z_far_slice - z_near_slice), 0.25);
            cell_bias_sq = cell_bias_sq * cell_bias_sq;
            for (uint li = 0u; li < lcount; li = li + 1u) {
                GpuLocalLight light = lights[cell_indices[lstart + li]];
                vec3 to_l = light.world_pos_radius.xyz - world_p;
                float d2 = dot(to_l, to_l);
                float rad = light.world_pos_radius.w;
                float r2 = d2 / max(rad * rad, 1e-4);
                if (r2 >= 1.0) {
                    continue;
                }
                vec3 ldir = to_l * inversesqrt(max(d2, 1e-6));
                float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
                float att = (win * win) / (d2 + cell_bias_sq);
                if (light.spot_dir_cos.w > -1.5) {
                    float cone = clamp((dot(ldir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.view_pos_inv_cos.w, 0.0, 1.0);
                    att = att * cone * cone;
                }
                float lphase = hg_phase(dot(ray_dir, ldir), clamp(fx.phase_a.y, -0.85, 0.85));
                local_lit = local_lit + light.color_falloff.rgb * (att * lphase);
            }
        }
        total_scatter = total_scatter + sigma_s * (sky_lit + sun_lit + local_lit);
    }

    vec4 curr = sanitize_positive_finite(vec4(total_scatter, sigma_t));

    // 5. Temporal reprojection using unjittered center + 7-tap cross history variance clamp.
    float hist_w = fx.sun_rad_hist.w;
    if (hist_valid && hist_w > 0.001) {
        float unj_depth = froxel_depth_from_slice_gl(float(gid.z) + 0.5);
        vec3 unj_rel = ray_dir * (unj_depth * inv_cos);
        vec4 prev_clip = fx.prev_clip_rel * vec4(unj_rel, 1.0);
        if (prev_clip.w > 1e-4) {
            vec2 prev_ndc = prev_clip.xy / prev_clip.w;
            vec2 prev_uv = vec2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            float prev_view_z = prev_clip.w;
            float prev_w = froxel_slice_from_depth_gl(prev_view_z) * fx.froxel_z_params.w;
            if (prev_uv.x > 0.0 && prev_uv.x < 1.0 && prev_uv.y > 0.0 && prev_uv.y < 1.0 && prev_w > 0.0 && prev_w < 1.0) {
                vec3 uvw = vec3(prev_uv, prev_w);
                vec4 h_c = textureLod(sampler3D(history_tex, linear_sampler), uvw, 0.0);
                // Soft variance clamp against current-frame value to suppress moving-light ghosting.
                vec3 duvw = vec3(inv_xy, fx.froxel_z_params.w);
                vec4 h_px = textureLod(sampler3D(history_tex, linear_sampler), clamp(uvw + vec3(duvw.x, 0.0, 0.0), vec3(0.0), vec3(1.0)), 0.0);
                vec4 h_nx = textureLod(sampler3D(history_tex, linear_sampler), clamp(uvw - vec3(duvw.x, 0.0, 0.0), vec3(0.0), vec3(1.0)), 0.0);
                vec4 h_py = textureLod(sampler3D(history_tex, linear_sampler), clamp(uvw + vec3(0.0, duvw.y, 0.0), vec3(0.0), vec3(1.0)), 0.0);
                vec4 h_ny = textureLod(sampler3D(history_tex, linear_sampler), clamp(uvw - vec3(0.0, duvw.y, 0.0), vec3(0.0), vec3(1.0)), 0.0);
                vec4 m1 = (curr + h_c + h_px + h_nx + h_py + h_ny) * (1.0 / 6.0);
                vec4 m2 = (curr * curr + h_c * h_c + h_px * h_px + h_nx * h_nx + h_py * h_py + h_ny * h_ny) * (1.0 / 6.0);
                vec4 sig = sqrt(max(m2 - m1 * m1, vec4(0.0)));
                vec4 clamped_h = clamp(h_c, m1 - sig * 1.35, m1 + sig * 1.35);
                curr = sanitize_positive_finite(mix(curr, clamped_h, hist_w));
            }
        }
    }

    imageStore(scatter_out, ivec3(gid), curr);
}
#endif
