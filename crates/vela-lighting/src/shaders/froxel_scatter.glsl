#version 450
// Pass 1 of 2: Inject volumetric scattering into the 3D froxel grid.
//
// Features:
// - HZB conservative-depth early-exit via DepthPyramid (skips occluded froxels behind walls)
// - Wall anti-leaking depth constraint clamping slice offset in front of opaque surfaces
// - Dual-layer exponential height fog + tile-culled LocalFogVolume density voxelization
// - CSM + Static Shadow Cache directional sun + Jendersie-d'Eon Mie phase + Wrenninge multi-scattering
// - Forward+ LightGrid clustered point/spot volumetric scattering with singularity guard
// - Unfiltered current scatter for reprojection and clamping in the integration pass

#include "common.glsl"
#include "fog_common.glsl"

layout(std140, set = 0, binding = 0) uniform FroxelUniform {
    mat4 inv_clip_rel;
    mat4 prev_clip_rel;
    mat4 cascade_vp[4];
    mat4 movable_vp[4];
    vec4 cascade_end;
    vec4 view_z_row;
    vec4 eye_and_near;      // xyz = eye, w = near
    vec4 sun_dir_max;       // xyz = sun_dir, w = froxel_max_dist
    vec4 sun_rad_hist;      // xyz = sun_radiance, w = history_weight
    vec4 sky_ambient;       // xyz = sky, w = phase_mode_f
    vec4 ground_ambient;    // xyz = ground, w = 0
    vec4 froxel_z_params;   // b, o, s, inv_nz
    vec4 light_z_params;    // b, o, s, 0
    vec4 jitter_and_ms;     // viewport width, height, jz, ms_attenuation
    vec4 ms_params;         // ms_contribution, ms_eccentricity, hiz_mip_f, inv_nz
    vec4 layer0;            // density, height, falloff, 0
    vec4 layer1;            // density, height, falloff, 0
    vec4 inscatter_and_sun; // inscatter_rgb, sun_inscatter_intensity
    vec4 phase_a;
    vec4 phase_b;
    uvec4 froxel_dims;      // nx, ny, nz, tile_shift
    uvec4 light_grid_dims;  // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 lfv_dims;         // tiles_x, tiles_y, lfv_tile_shift, lfv_count
    uvec4 flags;            // vol_mask, cascade_count, shadow layers, packed(ms_octaves, hist_valid, frame)
    vec4 camera_depth;      // near, far, is_ortho, 0
} fx;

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
layout(set = 0, binding = 4) uniform texture2D hiz_pyramid;
#ifdef VELA_LOCAL_SHADOWS
struct LocalShadowSlot {
    mat4 view_proj;
    vec4 apex_inv_res;
    vec4 params; // x = depth_bias, y = normal_bias, z = sample_layer, w = far
};
layout(set = 0, binding = 5) uniform texture2DArray local_shadow_array;
layout(std140, set = 0, binding = 6) uniform LocalShadows {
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
    return max(exp2(slice / fx.froxel_z_params.z) - fx.froxel_z_params.y, 0.0) / max(fx.froxel_z_params.x, 1e-12);
}

float froxel_slice_from_depth_gl(float depth) {
    return log2(max(depth * fx.froxel_z_params.x + fx.froxel_z_params.y, 1.0)) * fx.froxel_z_params.z;
}

#include "volume_shadow.glsl"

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
    uint c = uint(gt.x + gt.y + gt.z + gt.w);
    if (c >= count) { return 1.0; }
    return volume_shadow(c, volume_uvz(fx.cascade_vp[c], world_p),
                            volume_uvz(fx.movable_vp[c], world_p), fx.flags.z);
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
    vec3 offset;
    vec3 ray_dir = volume_ray(h_dir.xyz / w_dir, fx.view_z_row.xyz, fx.camera_depth.z > 0.5, offset);
    float distance_along_ray = sample_depth / axial_rate(fx.view_z_row.xyz, ray_dir);
    vec3 world_p = fx.eye_and_near.xyz + offset + ray_dir * distance_along_ray;

    // 1. Add extinction and scattering in world units. The sun sees the
    // global height layers along the light path, not along the eye ray.
    vec2 density = height_density(world_p.y);
    float sigma_t = density.x + density.y;
    vec3 sigma_s = vec3(sigma_t);
    vec3 emissive = vec3(0.0);
    uvec2 px = uvec2(uv_center * fx.jitter_and_ms.xy);
    if ((fx.flags.x & STAGE_LOCAL_FOG) != 0u && fx.lfv_dims.w > 0u) {
        uvec2 lfv_tile = min(px >> uvec2(fx.lfv_dims.z), fx.lfv_dims.xy - uvec2(1u));
        uint tile_idx = lfv_tile.y * fx.lfv_dims.x + lfv_tile.x;
        uint hdr = lfv_tiles[tile_idx];
        uint lfv_count = min(hdr & 0xFFFFu, fx.lfv_dims.w);
        uint lfv_word = hdr >> 16u;
        for (uint k = 0u; k < lfv_count; k = k + 1u) {
            uint packed_idx = lfv_tiles[lfv_word + (k >> 1u)];
            uint v_idx = ((k & 1u) == 0u) ? (packed_idx & 0xFFFFu) : (packed_idx >> 16u);
            GpuFogVolume vol = lfv_instances[v_idx];
            if (vol.meta.y != 0u && distance_along_ray >= uintBitsToFloat(vol.meta.z)) {
                float d_lfv = eval_lfv_point_density(vol, world_p);
                if (d_lfv > 0.0) {
                    sigma_t = sigma_t + d_lfv;
                    sigma_s = sigma_s + vol.albedo_phase.rgb * d_lfv;
                    emissive = emissive + vol.emissive_scale.rgb * d_lfv;
                }
            }
        }
    }

    bool shadowed = false;
    vec3 total_scatter = emissive;
    if (sigma_t > 0.0) {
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
        float beam = vis * exp(-sun_optical_depth(density, fx.sun_dir_max.y));
        shadowed = vis <= 0.0;
        for (uint o = 0u; o < ms_octaves; o = o + 1u) {
            float ph = octave_phase(phase_mode, fx.phase_a, fx.phase_b, mu, oct_ecc);
            float shadow_oct = (beam > 0.0) ? pow(beam, oct_atten) : 0.0;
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
            uvec2 ltile = min(px >> uvec2(fx.light_grid_dims.w), fx.light_grid_dims.xy - uvec2(1u));
            float lz_arg = max(sample_depth * fx.light_z_params.x + fx.light_z_params.y, 1.0);
            uint lz_slice = min(uint(max(log2(lz_arg) * fx.light_z_params.z, 0.0)), fx.light_grid_dims.z - 1u);
            uint cell_idx = (lz_slice * fx.light_grid_dims.y + ltile.y) * fx.light_grid_dims.x + ltile.x;
            uvec2 header = cell_headers[cell_idx];
            uint lcount = header.x;
            uint lstart = header.y;
            float cell_bias_sq = max(0.25 * (z_far_slice - z_near_slice), 0.25);
            cell_bias_sq = cell_bias_sq * cell_bias_sq;
            for (uint li = 0u; li < lcount; li = li + 1u) {
                uint light_id = li;
                if (lstart != 0xffffffffu) { light_id = cell_indices[lstart + li]; }
                GpuLocalLight light = lights[light_id];
                vec3 to_l = light.world_pos_radius.xyz - world_p;
                float d2 = dot(to_l, to_l);
                float rad = light.world_pos_radius.w;
                float r2 = d2 / max(rad * rad, 1e-4);
                if (r2 >= 1.0) {
                    continue;
                }
                vec3 ldir = to_l * inversesqrt(max(d2, 1e-6));
                float att;
                if (light.spot_dir_cos.w < -2.5) {
                    float front = max(dot(ldir, -light.spot_dir_cos.xyz), 0.0);
                    float area = 4.0 * light.attenuation.x * light.attenuation.z;
                    att = distance_attenuation(max(d2, cell_bias_sq), r2, 2.0, light.color_falloff.w) * area * front;
                } else {
                    att = distance_attenuation(max(d2, cell_bias_sq), r2, light.attenuation.x, light.color_falloff.w);
                    if (light.spot_dir_cos.w > -1.5) {
                        float cone = clamp((dot(ldir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.attenuation.w, 0.0, 1.0);
                        att = att * cone * cone;
                    }
                }
                if (att > 1e-5) {
#ifdef VELA_LOCAL_SHADOWS
                    att *= vol_local_shadow(light, world_p);
                    if (att <= 1e-5) {
                        continue;
                    }
#endif
                    float lphase = hg_phase(dot(ray_dir, ldir), clamp(fx.phase_a.y, -0.85, 0.85));
                    local_lit = local_lit + light.color_falloff.rgb * (att * lphase);
                }
            }
        }
        total_scatter = total_scatter + sigma_s * (sky_lit + sun_lit + local_lit);
    }

    vec4 curr = sanitize_positive_finite(vec4(total_scatter, sigma_t));

    // The sign of raw extinction carries the hard-occlusion bit for resolve.
    // Never blend illuminated history back into a fully shadowed sample.
    if (shadowed) { curr.w = -curr.w; }
    imageStore(scatter_out, ivec3(gid), curr);
}
#endif
