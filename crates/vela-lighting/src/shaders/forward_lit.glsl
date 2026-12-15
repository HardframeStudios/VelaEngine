#version 450
// Unified Forward+ HDR / LDR Lit Shader (Stages 1-6):
// - Stage 1: 4-cascade CSM + tangential distance-scaled normal offset + 4-tap bilinear tent PCF
// - Stage 2: Cache hit/miss overlay support
// - Stage 3: Orthogonal direct/indirect radiance split (linear HDR or inline ACES fallback)
// - Stage 4: Screen-space GTAO multi-bounce + specular occlusion + world Bent Normal hemisphere
// - Stage 5: Screen-space contact shadows combined exclusively with sun direct term
// - Stage 6: Forward+ 3D logarithmic froxel clustered point & spot lights

#include "common.glsl"
#include "fog_common.glsl"

const uint STAGE_CSM = 1u;
const uint STAGE_SHADOW_CACHE = 2u;
const uint STAGE_HDR = 4u;
const uint STAGE_GTAO = 8u;
const uint STAGE_BENT_NORMAL = 16u;
const uint STAGE_CONTACT_SHADOWS = 32u;
const uint STAGE_CLUSTERED_LIGHTS = 64u;

const uint DEBUG_LIT = 0u;
const uint DEBUG_CASCADES = 1u;
const uint DEBUG_CACHE_STATUS = 2u;
const uint DEBUG_DIRECT_ONLY = 3u;
const uint DEBUG_INDIRECT_ONLY = 4u;
const uint DEBUG_GTAO = 5u;
const uint DEBUG_BENT_NORMALS = 6u;
const uint DEBUG_CONTACT_SHADOWS = 7u;
const uint DEBUG_LIGHT_CLUSTERS = 8u;
const uint DEBUG_GEOMETRY_CLUSTERS = 9u;

layout(std140, set = 0, binding = 0) uniform LitFrame {
    mat4 clip;
    mat4 inv_clip_rel;
    mat4 cascade_vp[4];
    vec4 cascade_end;
    vec4 cascade_fade_plane;
    vec4 cascade_fade_inv;
    vec4 cascade_texel;
    vec4 cascade_depth_bias;
    vec4 view_z_row;
    vec4 eye;           // xyz = eye, w = exposure
    vec4 parallel;      // xyz = parallel view dir, w = is_ortho
    vec4 sun;           // xyz = sun dir, w = source_radius
    vec4 radiance;      // xyz = sun radiance, w = inv_shadow_size
    vec4 sky;           // xyz = sky ambient, w = normal_bias
    vec4 ground;        // xyz = ground ambient, w = texel_normal_bias
    vec4 shadow_tuning; // receiver_depth_bias, pcf_radius, inv_focal_x, shadow_size_f
    vec4 viewport;      // width, height, inv_w, inv_h
    vec4 z_params;      // b, o, s, 0
    uvec4 grid_dims;    // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 flags;        // stage_mask, cascade_count, debug_view, cache_hit_mask
    vec4 environment;   // fog density, surface grain, sky fade start, solar radius
} frame;

struct GpuLocalLight {
    vec4 world_pos_radius;
    vec4 color_falloff;
    vec4 spot_dir_cos;
    vec4 view_pos_inv_cos;
};

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

layout(std430, set = 1, binding = 0) readonly buffer InstancesBuf {
    Instance instances[];
};

#ifdef ENTRY_vertex
layout(location = 0) in vec3 in_p;
layout(location = 1) in vec3 in_n;
layout(location = 2) in uint in_row;

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out vec4 v_base;
layout(location = 3) flat out vec4 v_glow;
layout(location = 4) out vec3 v_object_p;
layout(location = 5) flat out uint v_lod;

void main() {
    Instance inst = instances[instance_row(in_row)];
    vec4 p4 = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, in_n), dot(y, in_n), dot(z, in_n))) * sign(dot(x, inst.a.xyz));
    vec4 base = (frame.flags.z == DEBUG_GEOMETRY_CLUSTERS) ? vec4(1.0, 0.0, 0.0, 0.0) : inst.base;
    gl_Position = frame.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_base = base;
    v_glow = inst.glow;
    v_object_p = p4.xyz;
    v_lod = lod_code(in_row, 0u);
}
#endif

#ifdef ENTRY_vertex_virtual
layout(std430, set = 2, binding = 0) readonly buffer PoolVertsBuf {
    float v_pool_verts[];
};
layout(std430, set = 2, binding = 1) readonly buffer ClusterVertsBuf {
    uint v_cluster_verts[];
};
layout(std430, set = 2, binding = 2) readonly buffer VisClustersBuf {
    uvec4 v_vis_clusters[];
};

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out vec4 v_base;
layout(location = 3) flat out vec4 v_glow;
layout(location = 4) out vec3 v_object_p;
layout(location = 5) flat out uint v_lod;

void main() {
    uint vid = uint(gl_VertexIndex);
    uvec4 vis = v_vis_clusters[vid >> 9u];
    uint local_v = vid & 511u;
    vec3 vp;
    vec3 vn;
    if ((vis.y & 0x80000000u) != 0u) {
        uint qoff = vis.y & 0x7FFFFFFFu;
        float ox = uintBitsToFloat(v_cluster_verts[qoff]);
        float oy = uintBitsToFloat(v_cluster_verts[qoff + 1u]);
        float oz = uintBitsToFloat(v_cluster_verts[qoff + 2u]);
        float q = uintBitsToFloat(v_cluster_verts[qoff + 3u]);
        uint pv = qoff + 4u + local_v * 3u;
        uint w0 = v_cluster_verts[pv];
        uint w1 = v_cluster_verts[pv + 1u];
        uint w2 = v_cluster_verts[pv + 2u];
        float dx = float(w0 & 0x1FFFFFu);
        float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        float dz = float((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3(dx, dy, dz), vec3(q), vec3(ox, oy, oz));
        vn = unpack_oct_normal(w2);
    } else {
        uint gv = v_cluster_verts[vis.y + local_v] * 6u;
        vp = vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
        vn = vec3(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
    }
    Instance inst = instances[instance_row(vis.x)];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, vn), dot(y, vn), dot(z, vn))) * sign(dot(x, inst.a.xyz));
    vec4 base = (frame.flags.z == DEBUG_GEOMETRY_CLUSTERS)
        ? vec4(float((vis.y & 0x3FFFFFFFu) + 2u), 0.0, 0.0, 0.0)
        : inst.base;
    gl_Position = frame.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_base = base;
    v_glow = inst.glow;
    v_object_p = p4.xyz;
    v_lod = lod_code(vis.x, vis.w);
}
#endif

#ifdef ENTRY_vis_resolve_vs
void main() {
    uint vid = uint(gl_VertexIndex);
    float x = float(int(vid & 1u) * 4 - 1);
    float y = float(int((vid >> 1u) & 1u) * 4 - 1);
    gl_Position = vec4(x, y, 0.0, 1.0);
}
#endif

#ifdef STAGE_FRAGMENT
layout(set = 0, binding = 1) uniform texture2DArray shadow_array;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;
layout(set = 0, binding = 3) uniform texture2D gtao_tex;
layout(set = 0, binding = 4) uniform texture2D contact_tex;
layout(set = 0, binding = 5) uniform sampler linear_sampler;
layout(std430, set = 0, binding = 6) readonly buffer LightsBuf {
    GpuLocalLight lights[];
};
layout(std430, set = 0, binding = 7) readonly buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
layout(std430, set = 0, binding = 8) readonly buffer CellIndicesBuf {
    uint cell_indices[];
};
layout(set = 0, binding = 9) uniform texture2DArray static_shadow_array;
layout(std140, set = 0, binding = 10) uniform FogUniform {
    vec4 layer0;
    vec4 layer1;
    vec4 layer0_albedo;
    vec4 layer1_albedo;
    vec4 inscatter_params;
    vec4 distance_params;
    vec4 sun_phase_a;
    vec4 sun_phase_b;
    vec4 clear_and_observer;
    vec4 froxel_z_params;
    vec4 froxel_uv_clamp;
    uvec4 froxel_dims;
    uvec4 lfv_dims;
    uvec4 vol_flags;
    vec4 god_ray_params;
    vec4 camera_depth;
} fog_u;
layout(std430, set = 0, binding = 11) readonly buffer LfvInstancesBuf {
    GpuFogVolume lfv_instances[];
};
layout(std430, set = 0, binding = 12) readonly buffer LfvTilesBuf {
    uint lfv_tiles[];
};
layout(set = 0, binding = 13) uniform texture3D froxel_lut;
layout(set = 0, binding = 14) uniform texture2D god_rays_tex;
layout(set = 0, binding = 15) uniform texture2D half_depth_tex;

// Sample half-res god-rays via scale-invariant 2x2 Joint Bilateral Upsampling (Toth / Killzone).
vec4 sample_god_rays_jbu(vec2 screen_uv, float view_depth, float ray_dist) {
    vec2 half_size = max(fog_u.god_ray_params.zw, vec2(1.0));
    vec2 p = screen_uv * half_size - vec2(0.5);
    ivec2 b = ivec2(floor(p));
    vec2 f = clamp(p - vec2(b), vec2(0.0), vec2(1.0));
    ivec2 max_c = ivec2(half_size) - ivec2(1);
    float inv_ref = 1.0 / max(view_depth, 1e-3);
    // Convert the radial march limit to the same axial depth as the mip.
    float limit_z = fog_u.sun_phase_b.w * view_depth / max(ray_dist, 1e-3);
    float eps = max(fog_u.god_ray_params.y, 1e-4);
    bool is_ortho = fog_u.camera_depth.z > 0.5;

    vec4 sum_v = vec4(0.0);
    float sum_w = 0.0;
    float best_diff = 1e9;
    vec4 best_v = vec4(0.0, 0.0, 0.0, 1.0);

    for (int j = 0; j < 2; j = j + 1) {
        float wy = (j == 0) ? (1.0 - f.y) : f.y;
        for (int i = 0; i < 2; i = i + 1) {
            float wx = (i == 0) ? (1.0 - f.x) : f.x;
            ivec2 tc = clamp(b + ivec2(i, j), ivec2(0), max_c);
            float z_lo_ndc = texelFetch(half_depth_tex, tc, 0).r;
            float z_lo = (z_lo_ndc > 1e-7)
                ? view_depth_from_ndc(z_lo_ndc, fog_u.camera_depth.x, fog_u.camera_depth.y, is_ortho)
                : fog_u.camera_depth.y;
            vec4 v_lo = texelFetch(god_rays_tex, tc, 0);
            // The depth mip retains the farthest of four samples. Thin leaves
            // can have *no* matching sample: don't integrate light behind them.
            float march_end = min(z_lo, limit_z);
            v_lo.rgb *= min(view_depth / max(march_end, 1e-3), 1.0);
            float rel_diff = abs(view_depth - z_lo) * inv_ref;
            if (rel_diff < best_diff) {
                best_diff = rel_diff;
                best_v = v_lo;
            }
            float w = (wx * wy) / (eps + rel_diff);
            sum_v = sum_v + v_lo * w;
            sum_w = sum_w + w;
        }
    }
    return (sum_w > 1e-5) ? (sum_v / sum_w) : best_v;
}

// Sample integrated 3D froxel scattering LUT with dynamic-resolution half-texel UV clamp.
vec4 sample_froxel_volume(vec2 screen_uv, float view_depth) {
    float slice = log2(max(view_depth * fog_u.froxel_z_params.x + fog_u.froxel_z_params.y, 1.0)) * fog_u.froxel_z_params.z;
    float w_coord = clamp(slice * fog_u.froxel_z_params.w, 0.0, 1.0);
    vec2 uv_clamped = clamp(screen_uv * vec2(fog_u.camera_depth.w, 1.0), vec2(0.0), fog_u.froxel_uv_clamp.xy);
    vec3 uvw = vec3(uv_clamped, w_coord);
    if (fog_u.vol_flags.z == 0u) {
        return textureLod(sampler3D(froxel_lut, linear_sampler), uvw, 0.0);
    }
    vec2 duv = fog_u.froxel_uv_clamp.zw * 0.5;
    vec4 s0 = textureLod(sampler3D(froxel_lut, linear_sampler), clamp(uvw + vec3(-duv.x, -duv.y, 0.0), vec3(0.0), vec3(fog_u.froxel_uv_clamp.xy, 1.0)), 0.0);
    vec4 s1 = textureLod(sampler3D(froxel_lut, linear_sampler), clamp(uvw + vec3( duv.x, -duv.y, 0.0), vec3(0.0), vec3(fog_u.froxel_uv_clamp.xy, 1.0)), 0.0);
    vec4 s2 = textureLod(sampler3D(froxel_lut, linear_sampler), clamp(uvw + vec3(-duv.x,  duv.y, 0.0), vec3(0.0), vec3(fog_u.froxel_uv_clamp.xy, 1.0)), 0.0);
    vec4 s3 = textureLod(sampler3D(froxel_lut, linear_sampler), clamp(uvw + vec3( duv.x,  duv.y, 0.0), vec3(0.0), vec3(fog_u.froxel_uv_clamp.xy, 1.0)), 0.0);
    return (s0 + s1 + s2 + s3) * 0.25;
}

// Composite all active volumetric & fog layers in linear HDR (returns (inscatter_rgb, transmittance)).
vec4 evaluate_volumetric_stack(
    vec2 pixel,
    vec2 screen_uv,
    vec3 ray_dir,
    float ray_dist,
    float view_depth,
    out uint tile_lfv_count
) {
    uint vmask = fog_u.vol_flags.x;
    tile_lfv_count = 0u;
    vec3 acc_inscatter = vec3(0.0);
    float acc_trans = 1.0;

    // 1. Far-field analytic height/distance fog (automatically excludes [0..froxel_max_dist] when froxels are active!).
    bool froxel_on = (vmask & STAGE_FROXEL_FOG) != 0u;
    if ((vmask & STAGE_HEIGHT_FOG) != 0u) {
        float exclude_d = froxel_on ? fog_u.sun_phase_b.z : 0.0;
        float t_start = max(fog_u.distance_params.x, exclude_d);
        float cutoff = fog_u.distance_params.y;
        uint curve_mode = uint(fog_u.layer0_albedo.w + 0.5);
        if (ray_dist > t_start && (cutoff <= 0.0 || curve_mode == 2u || ray_dist <= cutoff)) {
            float dt = max(ray_dist - t_start, 0.0);
            float obs_y = min(frame.eye.y, fog_u.clear_and_observer.w);
            float y_a = obs_y + t_start * ray_dir.y;
            float tau = 0.0;
            if (fog_u.layer0.x > 0.0) {
                float s0 = (t_start <= 1e-5)
                    ? fog_u.layer0.w
                    : (fog_u.layer0.x * exp(clamp(-fog_u.layer0.z * (y_a - fog_u.layer0.y), -85.0, 40.0)));
                tau = tau + max(s0 * dt * phi1_neg(fog_u.layer0.z * ray_dir.y * dt), 0.0);
            }
            if (fog_u.layer1.x > 0.0) {
                float s1 = (t_start <= 1e-5)
                    ? fog_u.layer1.w
                    : (fog_u.layer1.x * exp(clamp(-fog_u.layer1.z * (y_a - fog_u.layer1.y), -85.0, 40.0)));
                tau = tau + max(s1 * dt * phi1_neg(fog_u.layer1.z * ray_dir.y * dt), 0.0);
            }
            float trans = exp(-tau);
            if (curve_mode == 1u) {
                trans = exp(-(tau * tau));
            } else if (curve_mode == 2u) {
                float end_d = max(cutoff, t_start + 1.0);
                trans = 1.0 - clamp((ray_dist - t_start) / (end_d - t_start), 0.0, 1.0);
            }
            trans = clamp(max(trans, fog_u.inscatter_params.w), 0.0, 1.0);
            float fog_f = 1.0 - trans;
            float mu = dot(ray_dir, frame.sun.xyz);
            float ph = eval_phase_fn(fog_u.vol_flags.y, fog_u.sun_phase_a, fog_u.sun_phase_b, mu);
            float sun_gate = (ray_dist > fog_u.distance_params.w)
                ? (1.0 - exp(-tau * clamp((ray_dist - fog_u.distance_params.w) / max(dt, 1e-4), 0.0, 1.0)))
                : 0.0;
            vec3 sun_add = frame.radiance.rgb * (fog_u.sun_phase_a.x * ph * sun_gate);
            float dissolve = clamp(fog_f * fog_f * fog_u.layer1_albedo.w, 0.0, 1.0);
            vec3 sky_horizon = mix(frame.ground.rgb, frame.sky.rgb, clamp(ray_dir.y * 0.5 + 0.5, 0.0, 1.0));
            vec3 base_col = mix(fog_u.inscatter_params.rgb, sky_horizon, dissolve);
            acc_inscatter = base_col * fog_f + sun_add;
            acc_trans = trans;
        }
    }

    // 2. Closed-form analytical Local Fog Volumes (back-to-front per culled screen tile).
    if ((vmask & STAGE_LOCAL_FOG) != 0u && fog_u.lfv_dims.w > 0u) {
        uvec2 px = uvec2(pixel);
        uvec2 tile_xy = min(px >> uvec2(fog_u.lfv_dims.z), fog_u.lfv_dims.xy - uvec2(1u));
        uint tile_idx = tile_xy.y * fog_u.lfv_dims.x + tile_xy.x;
        uint hdr = lfv_tiles[tile_idx];
        uint count = min(hdr & 0xFFFFu, 32u);
        uint word_off = hdr >> 16u;
        tile_lfv_count = count;
        float mu = dot(ray_dir, frame.sun.xyz);
        for (uint k = 0u; k < count; k = k + 1u) {
            uint word = lfv_tiles[word_off + (k >> 1u)];
            uint v_idx = ((k & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
            GpuFogVolume vol = lfv_instances[v_idx];
            if (froxel_on && vol.meta.y != 0u && ray_dist <= fog_u.sun_phase_b.z) {
                continue;
            }
            float tau_v = eval_lfv_optical_depth(vol, frame.eye.xyz, ray_dir, ray_dist);
            if (tau_v > 1e-5) {
                float tv = exp(-tau_v);
                float cov = 1.0 - tv;
                float lph = hg_phase(mu, vol.albedo_phase.w);
                vec3 lit = (frame.radiance.rgb * lph + frame.sky.rgb * 0.55) * vol.albedo_phase.rgb + vol.emissive_scale.rgb;
                acc_inscatter = acc_inscatter * tv + lit * cov;
                acc_trans = acc_trans * tv;
            }
        }
    }

    // 3. Half-resolution pre-split CSM & local light god-rays via 2x2 JBU.
    if ((vmask & STAGE_GOD_RAYS) != 0u) {
        vec4 gr_val = sample_god_rays_jbu(screen_uv, view_depth, ray_dist);
        acc_inscatter = acc_inscatter + gr_val.rgb;
    }

    // 4. Unified 3D Froxel Volumetric Scattering over near field [0..froxel_max_dist].
    if (froxel_on) {
        vec4 fx_val = sample_froxel_volume(screen_uv, min(view_depth, fog_u.sun_phase_b.z));
        acc_inscatter = fx_val.rgb + acc_inscatter * fx_val.a;
        acc_trans = fx_val.a * acc_trans;
    }

    return vec4(acc_inscatter, clamp(acc_trans, 0.0, 1.0));
}

// Pool offsets are stable across culling passes, unlike compacted draw slots.
vec4 cluster_debug(uint key, vec3 n) {
    float light = 0.38 + 0.62 * max(dot(n, frame.sun.xyz), 0.0);
    uint h = key * 0x9E3779B9u;
    h = (h ^ (h >> 16u)) * 0x85EBCA6Bu;
    vec3 rgb = vec3(uvec3(h, h >> 8u, h >> 16u) & uvec3(255u)) / 255.0;
    vec3 tint = (key == 1u) ? vec3(0.14) : (0.08 + rgb * 0.92);
    return vec4(light * tint, 1.0);
}

uint select_cascade(float view_depth, uint count) {
    vec4 gt = vec4(
        (view_depth >= frame.cascade_end.x) ? 1.0 : 0.0,
        (view_depth >= frame.cascade_end.y) ? 1.0 : 0.0,
        (view_depth >= frame.cascade_end.z) ? 1.0 : 0.0,
        (view_depth >= frame.cascade_end.w) ? 1.0 : 0.0
    );
    uint idx = uint(gt.x + gt.y + gt.z + gt.w);
    return min(idx, count);
}

float tent4_active(vec2 base, vec2 off0, vec2 off1, vec2 w0, vec2 w1, int layer, float ref_z) {
    float flayer = float(layer);
    float s00 = texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off0.y), flayer, ref_z));
    float s10 = texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off0.y), flayer, ref_z));
    float s01 = texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off1.y), flayer, ref_z));
    float s11 = texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off1.y), flayer, ref_z));
    return ((w0.x * s00 + w1.x * s10) * w0.y + (w0.x * s01 + w1.x * s11) * w1.y) * 0.0625;
}

float tent4_static(vec2 base, vec2 off0, vec2 off1, vec2 w0, vec2 w1, int layer, float ref_z) {
    float flayer = float(layer);
    float s00 = texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off0.y), flayer, ref_z));
    float s10 = texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off0.y), flayer, ref_z));
    float s01 = texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off1.y), flayer, ref_z));
    float s11 = texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off1.y), flayer, ref_z));
    return ((w0.x * s00 + w1.x * s10) * w0.y + (w0.x * s01 + w1.x * s11) * w1.y) * 0.0625;
}

float tent9_active(
    vec2 base,
    vec2 off0,
    vec2 off1,
    vec2 off2,
    vec2 w0,
    vec2 w1,
    vec2 w2,
    int layer,
    float ref_z
) {
    float flayer = float(layer);
    float r0 = w0.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off0.y), flayer, ref_z))
        + w1.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off0.y), flayer, ref_z))
        + w2.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off2.x, off0.y), flayer, ref_z));
    float r1 = w0.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off1.y), flayer, ref_z))
        + w1.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off1.y), flayer, ref_z))
        + w2.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off2.x, off1.y), flayer, ref_z));
    float r2 = w0.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off2.y), flayer, ref_z))
        + w1.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off2.y), flayer, ref_z))
        + w2.x * texture(sampler2DArrayShadow(shadow_array, shadow_sampler), vec4(base + vec2(off2.x, off2.y), flayer, ref_z));
    return (w0.y * r0 + w1.y * r1 + w2.y * r2) * (1.0 / 81.0);
}

float tent9_static(
    vec2 base,
    vec2 off0,
    vec2 off1,
    vec2 off2,
    vec2 w0,
    vec2 w1,
    vec2 w2,
    int layer,
    float ref_z
) {
    float flayer = float(layer);
    float r0 = w0.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off0.y), flayer, ref_z))
        + w1.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off0.y), flayer, ref_z))
        + w2.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off2.x, off0.y), flayer, ref_z));
    float r1 = w0.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off1.y), flayer, ref_z))
        + w1.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off1.y), flayer, ref_z))
        + w2.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off2.x, off1.y), flayer, ref_z));
    float r2 = w0.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off0.x, off2.y), flayer, ref_z))
        + w1.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off1.x, off2.y), flayer, ref_z))
        + w2.x * texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), vec4(base + vec2(off2.x, off2.y), flayer, ref_z));
    return (w0.y * r0 + w1.y * r1 + w2.y * r2) * (1.0 / 81.0);
}

// Exact hardware-bilinear separable Castano tent PCF: 4-tap 3x3 (spread <= 1.15)
// or 9-tap 5x5 (spread > 1.15) with strictly 1-texel-unit offsets for C0 monotonicity.
float sample_cascade_tent4(vec3 world_p, vec3 n, float nl, float cam_dist, uint cascade) {
    float texel_world = frame.cascade_texel[cascade];
    float dist_bias = max(0.0002, frame.sky.w * cam_dist * frame.shadow_tuning.z);
    float offset_len = max(dist_bias, texel_world * frame.ground.w);

    // Shift purely perpendicular to the sun ray so surface XY clears shadow texel steps
    // without introducing light-space depth detachment (Peter-Panning).
    vec3 l = frame.sun.xyz;
    vec3 perp = n - l * dot(n, l);
    float perp_len = length(perp);
    vec3 n_perp = (perp_len > 1e-4) ? (perp / max(perp_len, 1e-5)) : n;
    float slope_scale = sqrt(max(1.0 - nl * nl, 0.0));
    vec3 biased_p = world_p + n_perp * (offset_len * max(slope_scale, 0.25)) + l * (texel_world * 0.25);

    vec4 q = frame.cascade_vp[cascade] * vec4(biased_p, 1.0);
    vec3 ndc = q.xyz / q.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    vec2 uv = ndc.xy * vec2(0.5, -0.5) + vec2(0.5);
    float ref_z = min(ndc.z + frame.cascade_depth_bias[cascade], 1.0);

    float size = frame.shadow_tuning.w;
    float inv_size = frame.radiance.w;
    vec2 tc = uv * size - vec2(0.5);
    vec2 f = fract(tc);
    vec2 base_center = (floor(tc) + vec2(0.5)) * inv_size;

    float spread = frame.shadow_tuning.y * max(frame.sun.w, 0.25);
    int layer = int(cascade);
    bool use_cache = (frame.flags.x & STAGE_SHADOW_CACHE) != 0u;
    bool has_movable = ((frame.flags.w >> 8u) & (1u << cascade)) != 0u;

    if (spread <= 1.15) {
        vec2 w0 = vec2(3.0) - 2.0 * f;
        vec2 w1 = vec2(1.0) + 2.0 * f;
        vec2 off0 = (-(vec2(1.0) - f) / w0) * inv_size;
        vec2 off1 = (vec2(1.0) + f / w1) * inv_size;
        if (use_cache) {
            float vis_static = tent4_static(base_center, off0, off1, w0, w1, layer, ref_z);
            if (vis_static > 0.001 && has_movable) {
                return min(vis_static, tent4_active(base_center, off0, off1, w0, w1, layer, ref_z));
            }
            return vis_static;
        }
        return tent4_active(base_center, off0, off1, w0, w1, layer, ref_z);
    }

    vec2 w0 = vec2(3.0) - 2.0 * f;
    vec2 w1 = vec2(5.0);
    vec2 w2 = vec2(1.0) + 2.0 * f;
    vec2 off0 = (vec2(-1.0) - (vec2(1.0) - f) / w0) * inv_size;
    vec2 off1 = ((vec2(2.0) + f) * 0.2) * inv_size;
    vec2 off2 = (vec2(2.0) + f / w2) * inv_size;
    if (use_cache) {
        float vis_static = tent9_static(base_center, off0, off1, off2, w0, w1, w2, layer, ref_z);
        if (vis_static > 0.001 && has_movable) {
            return min(vis_static, tent9_active(base_center, off0, off1, off2, w0, w1, w2, layer, ref_z));
        }
        return vis_static;
    }
    return tent9_active(base_center, off0, off1, off2, w0, w1, w2, layer, ref_z);
}

vec2 evaluate_csm(vec3 world_p, vec3 n, float nl, float view_depth, float cam_dist) {
    uint count = frame.flags.y;
    if ((frame.flags.x & STAGE_CSM) == 0u || count == 0u) {
        return vec2(1.0, 0.0);
    }
    uint idx = select_cascade(view_depth, count);
    if (idx >= count) {
        return vec2(1.0, float(count));
    }

    float vis = sample_cascade_tent4(world_p, n, nl, cam_dist, idx);
    float fade_start = frame.cascade_fade_plane[idx];
    float fade_inv = frame.cascade_fade_inv[idx];
    if (fade_inv > 0.0 && view_depth > fade_start) {
        float t = smoothstep(0.0, 1.0, (view_depth - fade_start) * fade_inv);
        if (idx + 1u < count) {
            float next_vis = sample_cascade_tent4(world_p, n, nl, cam_dist, idx + 1u);
            vis = mix(vis, next_vis, t);
        } else {
            vis = mix(vis, 1.0, t);
        }
    }
    return vec2(vis, float(idx));
}

vec3 cascade_color(uint idx) {
    if (idx == 0u) { return vec3(0.15, 0.85, 0.35); }
    if (idx == 1u) { return vec3(0.95, 0.82, 0.12); }
    if (idx == 2u) { return vec3(0.95, 0.42, 0.10); }
    if (idx == 3u) { return vec3(0.85, 0.14, 0.55); }
    return vec3(0.35, 0.40, 0.50);
}

vec3 heatmap_color(float norm) {
    float t = clamp(norm, 0.0, 1.0);
    float r = clamp(1.5 - abs(4.0 * t - 3.0), 0.0, 1.0);
    float g = clamp(1.5 - abs(4.0 * t - 2.0), 0.0, 1.0);
    float b = clamp(1.5 - abs(4.0 * t - 1.0), 0.0, 1.0);
    return vec3(r, g, b);
}

float grain_hash(vec3 p) {
    vec3 a = fract(p * vec3(0.1031, 0.1030, 0.0973));
    vec3 b = a + dot(a, a.yzx + vec3(33.33));
    return fract((b.x + b.y) * b.z);
}

float grain_noise(vec3 p) {
    vec3 cell = floor(p);
    vec3 u = smoothstep(vec3(0.0), vec3(1.0), fract(p));
    vec3 dx = vec3(1.0, 0.0, 0.0);
    vec3 dy = dx.zxy;
    vec3 dz = dx.yzx;
    vec4 l = mix(
        vec4(grain_hash(cell), grain_hash(cell + dy), grain_hash(cell + dz), grain_hash(cell + dy + dz)),
        vec4(grain_hash(cell + dx), grain_hash(cell + dx + dy), grain_hash(cell + dx + dz), grain_hash(cell + dx + dy + dz)),
        u.x
    );
    vec2 m = mix(l.xz, l.yw, u.y);
    return mix(m.x, m.y, u.z);
}

struct Surface {
    vec3 object_p;
    vec3 p;
    vec3 n;
    vec3 ng;
    vec4 base;
    vec4 glow;
    vec2 pixel;
};

#include "surface_detail.glsl"

// Angular separation via chord length retains precision at the solar limb.
// Geometry occludes the disk before the atmosphere attenuates its radiance.
vec3 sky_radiance(vec3 ray_dir) {
    vec3 sky = fog_u.clear_and_observer.rgb;
    float radius = frame.environment.w;
    if (radius > 0.0) {
        float r = length(ray_dir - frame.sun.xyz) / radius;
        float disk = 1.0 - smoothstep(0.9, 1.1, r);
        float halo = 1.0 / (1.0 + r * r);
        // At grazing solar elevations, long paths through the atmosphere
        // tint the horizon while preserving the original color overhead.
        float dusk = 1.0 - smoothstep(0.0, 0.4, abs(frame.sun.y));
        float haze = exp(-4.5 * abs(ray_dir.y)) * dusk;
        vec3 amber = frame.radiance.rgb * vec3(0.147, 0.105, 0.060);
        sky = mix(sky, amber, haze);
        // Long, wind-stretched wisps on the upper hemisphere. Use direction
        // rather than screen UVs so the pattern stays put while looking around.
        vec3 p = ray_dir * vec3(3.2, 19.0, 3.2);
        float banks = grain_noise(p);
        float streaks = grain_noise(p * 3.1 + vec3(1.8 * banks));
        float mist = smoothstep(0.46, 0.73, 0.67 * banks + 0.33 * streaks);
        sky = mix(sky, mix(vec3(0.88), amber * 1.29, dusk), mist * 0.38 * smoothstep(0.0, 0.14, ray_dir.y));
        sky += frame.radiance.rgb * (12.0 * disk + 1.35 * halo);
    }
    return sky;
}

// All lighting of one surface point: sun with cascaded and contact shadows,
// clustered local lights, ambient with occlusion, and the debug views.
vec4 shade(Surface i) {
    float metal = clamp(i.base.w, 0.0, 1.0);
    float rough = clamp(abs(i.glow.w), 0.08, 1.0);
    vec3 to_eye = frame.eye.xyz - i.p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1e-5));
    vec3 front = normalize(i.n);
    vec3 raw_ng = i.ng;
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    bool flip_n = (dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
    vec3 n = flip_n ? -front : front;
    vec3 l_sun = frame.sun.xyz;
    float nl = max(dot(n, l_sun), 0.0);
    float nv = max(dot(n, v), 0.001);
    float view_depth = max(dot(frame.view_z_row, vec4(i.p, 1.0)), 0.001);

    vec3 f0 = mix(vec3(0.04), i.base.rgb, metal);
    vec3 albedo = surface_color(i, n, rough, cam_dist, i.base.rgb * (1.0 - metal));

    vec2 csm = evaluate_csm(i.p, n, nl, view_depth, cam_dist);
    float sun_vis = csm.x;
    uint cascade_idx = uint(csm.y);

    vec2 screen_uv = i.pixel * frame.viewport.zw;
    if ((frame.flags.x & STAGE_CONTACT_SHADOWS) != 0u) {
        // Full-resolution contact visibility maps one-to-one to framebuffer
        // pixels. Do not filter across neighboring silhouettes.
        float contact = texelFetch(contact_tex, ivec2(i.pixel), 0).r;
        sun_vis = min(sun_vis, contact);
    }

    // Orthogonal Stage 3 direct split: sun + clustered local lights.
    BrdfSplit sun_brdf = eval_pbr_split(albedo, f0, rough, n, v, l_sun);
    if (i.base.w == FOLIAGE) {
        sun_brdf.diffuse += transmitted_sun(albedo, n, v);
    }
    vec3 direct_diff = sun_brdf.diffuse * frame.radiance.rgb * sun_vis;
    vec3 direct_spec = sun_brdf.specular * frame.radiance.rgb * sun_vis;

    uint cell_light_count = 0u;
    if ((frame.flags.x & STAGE_CLUSTERED_LIGHTS) != 0u && frame.grid_dims.x > 0u) {
        uvec2 px = uvec2(i.pixel);
        uvec2 tile_xy = min(px >> uvec2(frame.grid_dims.w), frame.grid_dims.xy - uvec2(1u));
        float z_arg = max(view_depth * frame.z_params.x + frame.z_params.y, 1.0);
        uint z_slice = min(uint(max(log2(z_arg) * frame.z_params.z, 0.0)), frame.grid_dims.z - 1u);
        uint cell_idx = (z_slice * frame.grid_dims.y + tile_xy.y) * frame.grid_dims.x + tile_xy.x;
        uvec2 header = cell_headers[cell_idx];
        cell_light_count = header.x;
        uint start = header.y;

        for (uint k = 0u; k < cell_light_count; k = k + 1u) {
            GpuLocalLight light = lights[cell_indices[start + k]];
            vec3 to_light = light.world_pos_radius.xyz - i.p;
            float dist_sq = dot(to_light, to_light);
            float rad = light.world_pos_radius.w;
            float inv_r2 = 1.0 / max(rad * rad, 1e-6);
            float ratio_sq = dist_sq * inv_r2;
            if (ratio_sq >= 1.0 || dist_sq <= 1e-8) {
                continue;
            }
            vec3 l_dir = to_light * inversesqrt(dist_sq);
            float falloff_exp = light.color_falloff.w;
            float atten = 0.0;
            if (falloff_exp <= 0.0) {
                float win = clamp(1.0 - ratio_sq * ratio_sq, 0.0, 1.0);
                atten = (win * win) / (dist_sq + 1.0);
            } else {
                atten = pow(clamp(1.0 - ratio_sq, 0.0, 1.0), falloff_exp);
            }
            if (light.spot_dir_cos.w > -1.5) {
                float cone = clamp((dot(l_dir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.view_pos_inv_cos.w, 0.0, 1.0);
                atten = atten * cone * cone;
            }
            if (atten > 1e-5) {
                BrdfSplit lb = eval_pbr_split(albedo, f0, rough, n, v, l_dir);
                vec3 l_rad = light.color_falloff.rgb * atten;
                direct_diff = direct_diff + lb.diffuse * l_rad;
                direct_spec = direct_spec + lb.specular * l_rad;
            }
        }
    }

    // Orthogonal Stage 4 indirect split: Bent Normal hemisphere + multi-bounce GTAO.
    float gtao_vis = 1.0;
    vec3 indirect_n = n;
    if ((frame.flags.x & STAGE_GTAO) != 0u) {
        vec4 ao_sample = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0);
        gtao_vis = ao_sample.a;
        if ((frame.flags.x & STAGE_BENT_NORMAL) != 0u) {
            vec3 decoded = ao_sample.rgb * 2.0 - vec3(1.0);
            if (dot(decoded, decoded) > 1e-4) {
                indirect_n = normalize(decoded);
            }
        }
    }

    vec3 hemi = mix(frame.ground.rgb, frame.sky.rgb, indirect_n.y * 0.5 + 0.5);
    vec3 refl = reflect(-v, indirect_n);
    vec3 env_spec = mix(frame.ground.rgb, frame.sky.rgb, refl.y * 0.5 + 0.5);
    vec2 env_brdf = env_brdf_approx(nv, rough);
    vec3 diff_ao = ao_multibounce(gtao_vis, albedo);
    float spec_ao = specular_ao(nv, gtao_vis, rough);
    vec3 indirect_diff = hemi * albedo * (vec3(1.0) - f0) * diff_ao;
    vec3 indirect_spec = env_spec * (f0 * env_brdf.x + vec3(env_brdf.y)) * spec_ao;

    vec3 direct_total = direct_diff + direct_spec;
    vec3 indirect_total = indirect_diff + indirect_spec;
    vec3 hdr = i.glow.rgb + indirect_total + direct_total;

    uint tile_lfv_count = 0u;
    vec4 vol_result = vec4(0.0, 0.0, 0.0, 1.0);
    if (fog_u.vol_flags.x != 0u) {
        vec3 ray_dir = (cam_dist > 1e-5) ? ((i.p - frame.eye.xyz) / cam_dist) : -v;
        float start = frame.environment.z;
        float end = fog_u.distance_params.z;
        float fog_dist = cam_dist;
        if (start > 0.0 && end > start && cam_dist > start) {
            hdr = mix(hdr, sky_radiance(ray_dir), smoothstep(start, end, cam_dist));
            fog_dist = min(cam_dist, end);
        }
        vol_result = evaluate_volumetric_stack(i.pixel, screen_uv, ray_dir, fog_dist, view_depth, tile_lfv_count);
        hdr = hdr * vol_result.a + vol_result.rgb;
    } else if (frame.environment.x > 0.0) {
        float optical_depth = cam_dist * frame.environment.x;
        hdr = mix(frame.sky.rgb, hdr, exp(-optical_depth * optical_depth));
    }
    uint debug_mode = frame.flags.z;
    if (debug_mode == DEBUG_CASCADES) {
        vec3 tint = cascade_color(cascade_idx);
        hdr = mix(hdr * 0.45, tint * (0.35 + 0.65 * sun_vis), 0.65);
    } else if (debug_mode == DEBUG_CACHE_STATUS) {
        bool is_hit = cascade_idx < 4u && ((frame.flags.w & (1u << cascade_idx)) != 0u);
        vec3 tint = is_hit ? vec3(0.12, 0.88, 0.36) : vec3(0.95, 0.18, 0.12);
        hdr = mix(hdr * 0.40, tint * (0.40 + 0.60 * sun_vis), 0.65);
    } else if (debug_mode == DEBUG_DIRECT_ONLY) {
        hdr = direct_total;
    } else if (debug_mode == DEBUG_INDIRECT_ONLY) {
        hdr = indirect_total;
    } else if (debug_mode == DEBUG_LIGHT_CLUSTERS) {
        vec3 heat = heatmap_color(float(cell_light_count) / 24.0);
        hdr = (cell_light_count > 0u) ? mix(hdr * 0.3, heat * 1.4, 0.72) : (hdr * 0.25);
    } else if (debug_mode == DEBUG_FOG_TRANSMITTANCE) {
        hdr = vec3(vol_result.a);
    } else if (debug_mode == DEBUG_VOLUMETRIC_INSCATTER) {
        hdr = vol_result.rgb;
    } else if (debug_mode == DEBUG_LOCAL_FOG_TILES) {
        vec3 heat = heatmap_color(float(tile_lfv_count) / 8.0);
        hdr = (tile_lfv_count > 0u) ? mix(hdr * 0.35, heat * 1.35, 0.75) : (hdr * 0.25);
    }

    if ((frame.flags.x & STAGE_HDR) == 0u) {
        return vec4(tonemap(hdr * frame.eye.w), 1.0);
    }
    return vec4(hdr, 1.0);
}
#endif

#ifdef ENTRY_fragment
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) in vec3 v_object_p;
layout(location = 5) flat in uint v_lod;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 ng = cross(dFdx(v_p), dFdy(v_p));
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
    if (frame.flags.z == DEBUG_GEOMETRY_CLUSTERS) {
        o_color = cluster_debug(uint(v_base.x), normalize(v_n));
        return;
    }
    o_color = shade(Surface(v_object_p, v_p, v_n, ng, v_base, v_glow, gl_FragCoord.xy));
}
#endif

#ifdef ENTRY_vis_resolve_fs
layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;

layout(location = 0) out vec4 o_color;

// Single-pass Visibility Buffer resolve calling `shade(Surface)` with fused ACES tonemap.
void main() {
    uint debug_mode = frame.flags.z;
    vec2 screen_uv = gl_FragCoord.xy * frame.viewport.zw;
    if (debug_mode == DEBUG_GTAO) {
        float ao = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).a;
        o_color = vec4(vec3(ao), 1.0);
        return;
    }
    if (debug_mode == DEBUG_BENT_NORMALS) {
        vec3 bn = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).rgb;
        o_color = vec4(bn, 1.0);
        return;
    }
    if (debug_mode == DEBUG_CONTACT_SHADOWS) {
        float cs = textureLod(sampler2D(contact_tex, linear_sampler), screen_uv, 0.0).r;
        o_color = vec4(vec3(cs), 1.0);
        return;
    }

    ivec2 px = ivec2(gl_FragCoord.xy);
    uvec4 vis = texelFetch(vis_tex, px, 0);
    if (vis.x == 0u) {
        if (fog_u.vol_flags.x == 0u) {
            discard;
        }
        vec2 sky_ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
        vec4 sh = frame.inv_clip_rel * vec4(sky_ndc.x, sky_ndc.y, 0.0, 1.0);
        float sw = (abs(sh.w) < 1e-18) ? ((sh.w < 0.0) ? -1e-18 : 1e-18) : sh.w;
        vec3 ray_dir = normalize(sh.xyz / sw);
        float sky_dist = fog_u.distance_params.z;
        float sky_view_z = max(dot(frame.view_z_row.xyz, ray_dir) * sky_dist, 1.0);
        uint sky_lfv_count = 0u;
        vec4 vol = evaluate_volumetric_stack(gl_FragCoord.xy, screen_uv, ray_dir, sky_dist, sky_view_z, sky_lfv_count);
        vec3 sky_hdr = sky_radiance(ray_dir) * vol.a + vol.rgb;
        if (debug_mode == DEBUG_FOG_TRANSMITTANCE) {
            sky_hdr = vec3(vol.a);
        } else if (debug_mode == DEBUG_VOLUMETRIC_INSCATTER) {
            sky_hdr = vol.rgb;
        } else if (debug_mode == DEBUG_LOCAL_FOG_TILES) {
            vec3 heat = heatmap_color(float(sky_lfv_count) / 8.0);
            sky_hdr = (sky_lfv_count > 0u) ? heat : vec3(0.05);
        }
        o_color = vec4(tonemap(sky_hdr * frame.eye.w), 1.0);
        return;
    }
    if (debug_mode == DEBUG_GEOMETRY_CLUSTERS) {
        o_color = cluster_debug(vis.x & 0x7FFFFFFFu, unpack_oct_normal(vis.y));
        return;
    }
    uint row = (vis.x & 0x7FFFFFFFu) - 1u;
    Instance inst = instances[row];
    vec3 n = unpack_oct_normal(vis.y);
    float z_ndc = texelFetch(vis_depth_tex, px, 0).r;
    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    vec4 h = frame.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
    vec3 world_p = frame.eye.xyz + h.xyz * (1.0 / h.w);

    // `n` was already oriented against `ng = cross(dFdx(p), dFdy(p))` in `prepass_fs`,
    // so passing `ng = n` preserves smooth grazing silhouette normals without double-flipping.
    vec3 rel = world_p - vec3(inst.a.w, inst.b.w, inst.c.w);
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 object_p = (rel.x * x + rel.y * y + rel.z * z) / dot(inst.a.xyz, x);
    vec4 hdr = shade(Surface(object_p, world_p, n, n, inst.base, inst.glow, gl_FragCoord.xy));
    o_color = vec4(tonemap(hdr.rgb * frame.eye.w), 1.0);
}
#endif
