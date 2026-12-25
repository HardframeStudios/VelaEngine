#version 450
// Unified Forward+ HDR / LDR Lit Shader (Stages 1-6):
// - Stage 1: 4-cascade CSM + tangential distance-scaled normal offset + receiver-plane PCSS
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
    mat4 movable_vp[4];
    vec4 movable_texel;
    vec4 movable_depth_bias;
    vec4 cascade_end;
    vec4 cascade_fade_plane;
    vec4 cascade_fade_inv;
    vec4 cascade_texel;
    vec4 cascade_depth_bias;
    vec4 view_z_row;
    vec4 eye;           // xyz = eye, w = exposure
    vec4 parallel;      // xyz = parallel view dir, w = signed texture gradient scale (+ortho, -perspective)
    vec4 sun;           // xyz = sun dir, w = source_radius
    vec4 radiance;      // xyz = sun radiance, w = inv_shadow_size
    vec4 sky;           // xyz = sky ambient, w = normal_bias
    vec4 ground;        // xyz = ground ambient, w = texel_normal_bias
    vec4 shadow_tuning; // tan(sun radius), PCSS limit (world), inv_focal_x, shadow_size_f
    vec4 viewport;      // width, height, inv_w, inv_h
    vec4 z_params;      // b, o, s, 0
    uvec4 grid_dims;    // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 flags;        // stage_mask, cascade_count, debug_view, cache_hit_mask
    vec4 environment;   // fog density, surface grain, sky fade start, solar radius
#ifdef VELA_MIP_BLUR
    vec4 mip_blur;      // start distance, inverse span, maximum level, opaque bypass
#endif
#ifdef VELA_SUNSET_CLOUDS
    vec4 sunset;        // wind offset.xy, coverage, enabled
#endif
#ifdef VELA_SSR
    vec4 ssr;       // distance, thickness, roughness cutoff, strength
    vec4 ssr_range; // near, far, steps, unused
#endif
#ifdef VELA_COLORED_SHADOWS
    uvec4 lens_count;
    mat4 casters[16];
#endif
} frame;
struct GpuLocalLight {
    vec4 world_pos_radius;
    vec4 color_falloff;
    vec4 spot_dir_cos;
    vec4 attenuation;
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
#include "material.glsl"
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
#ifdef VELA_MATERIALS
    v_map = map_ids[instance_row(in_row)];
    v_uv = vec2(0.0);
    if (v_map != 0u) { v_uv = uvs[gl_VertexIndex]; }
#endif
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
        uint qoff = vis.y & 0x3FFFFFFFu;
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
    } else if ((vis.y & 0x40000000u) != 0u) {
        uint pv = (vis.y & 0x3FFFFFFFu) + local_v * 6u;
        vp = uintBitsToFloat(uvec3(v_cluster_verts[pv], v_cluster_verts[pv + 1u], v_cluster_verts[pv + 2u]));
        vn = uintBitsToFloat(uvec3(v_cluster_verts[pv + 3u], v_cluster_verts[pv + 4u], v_cluster_verts[pv + 5u]));
    } else {
        uint gv = v_cluster_verts[vis.y + local_v] * 6u;
        vp = vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
        vn = vec3(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
    }
#include "virtual_uv.glsl"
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
// One array of shadow maps: a layer per cascade for casters that move (or for
// all of them without a cache), then a layer per cascade of the static cache.
layout(set = 0, binding = 1) uniform texture2DArray shadow_array;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;
layout(set = 0, binding = 3) uniform texture2D gtao_tex;
layout(set = 0, binding = 4) uniform texture2D contact_tex;
layout(set = 0, binding = 5) uniform sampler linear_sampler;
#ifdef VELA_IBL
layout(set = 0, binding = 18) uniform textureCube environment_cube;
layout(std140, set = 0, binding = 19) uniform Environment {
    vec4 sh[9];
    vec4 params; // sin(yaw), cos(yaw), intensity, max mip
} probe;
vec3 probe_direction(vec3 d) {
    return vec3(d.x * probe.params.y - d.z * probe.params.x, d.y, dot(d.xz, probe.params.xy));
}
#endif
layout(std430, set = 0, binding = 6) readonly buffer LightsBuf {
    GpuLocalLight lights[];
};
layout(std430, set = 0, binding = 7) readonly buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
layout(std430, set = 0, binding = 8) readonly buffer CellIndicesBuf {
    uint cell_indices[];
};
// `shadow_array` again, for fetching depth itself instead of comparing it.
layout(set = 0, binding = 16) uniform texture2DArray shadow_blockers;
layout(std430, set = 0, binding = 11) readonly buffer LfvInstancesBuf {
    GpuFogVolume lfv_instances[];
};
layout(std430, set = 0, binding = 12) readonly buffer LfvTilesBuf {
    uint lfv_tiles[];
};
layout(set = 0, binding = 13) uniform texture3D froxel_lut;
layout(set = 0, binding = 14) uniform texture2D god_rays_tex;
layout(set = 0, binding = 15) uniform texture2D half_depth_tex;
#include "local_lights.glsl"

// Reconstruct the direct source from half-resolution radiance and extinction.
// A farthest-depth mip may contain no matching tap for a foreground leaf. Use
// its actual full-resolution optical depth rather than fog behind the leaf.
vec4 sample_god_rays_jbu(vec2 screen_uv, float view_depth, float tau) {
    vec2 half_size = fog_u.god_ray_params.zw;
    vec2 p = screen_uv * half_size - vec2(0.5);
    ivec2 b = ivec2(floor(p));
    vec2 f = fract(p);
    float inv_ref = 1.0 / max(view_depth, 1e-3);
    vec4 sum_v = vec4(0.0);
    float sum_w = 0.0;
    for (int j = 0; j < 2; j = j + 1) {
        float wy = (j == 0) ? (1.0 - f.y) : f.y;
        for (int i = 0; i < 2; i = i + 1) {
            float wx = (i == 0) ? (1.0 - f.x) : f.x;
            ivec2 tc = clamp(b + ivec2(i, j), ivec2(0), ivec2(half_size) - ivec2(1));
            float depth = texelFetch(half_depth_tex, tc, 0).r;
            float z = (depth > 1e-7)
                ? view_depth_from_ndc(depth, fog_u.camera_depth.x, fog_u.camera_depth.y, fog_u.camera_depth.z > 0.5)
                : fog_u.camera_depth.y;
            float w = wx * wy / (fog_u.god_ray_params.y + abs(view_depth - z) * inv_ref);
            sum_v += texelFetch(god_rays_tex, tc, 0) * w;
            sum_w += w;
        }
    }
    vec4 gr = sum_v / max(sum_w, 1e-20);
    float opacity = tau * phi1_neg(tau);
    // Alpha can round to one in FP16 for optically thin paths.
    float correction = (gr.a < 1.0) ? min(opacity / max(1.0 - gr.a, 1e-7), 2.0) : 1.0;
    return vec4(gr.rgb * correction, exp(-tau));
}

// Integration writes the far edge of each slice. Texel 0 is edge 1; the
// implicit edge 0 has zero in-scatter and unit transmission.
vec4 sample_froxel_volume(vec2 screen_uv, float view_depth) {
    vec4 zp = fog_u.froxel_z_params;
    float slice = log2(max(view_depth * zp.x + zp.y, 1.0)) * zp.z;
    float w = clamp((slice - 0.5) * zp.w, 0.5 * zp.w, 1.0 - 0.5 * zp.w);
    vec2 hi = fog_u.froxel_uv_clamp.xy;
    vec2 lo = 0.5 * fog_u.froxel_uv_clamp.zw;
    vec2 grid_uv = screen_uv * (hi + lo);
    vec4 value = vec4(0.0);
    if (fog_u.vol_flags.z == 0u) {
        value = textureLod(sampler3D(froxel_lut, linear_sampler), vec3(clamp(grid_uv, lo, hi), w), 0.0);
    } else {
        for (int j = -1; j <= 1; j += 2) {
            for (int i = -1; i <= 1; i += 2) {
                vec2 uv = clamp(grid_uv + lo * vec2(i, j), lo, hi);
                value += 0.25 * textureLod(sampler3D(froxel_lut, linear_sampler), vec3(uv, w), 0.0);
            }
        }
    }
    return mix(vec4(0.0, 0.0, 0.0, 1.0), value, clamp(slice, 0.0, 1.0));
}

#include "volume_shadow.glsl"

float sun_transmission(vec3 p) {
    float beam = 1.0;
    if ((fog_u.vol_flags.x & (STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG)) != 0u) {
        beam = exp(-sun_optical_depth(height_density(p.y), frame.sun.y));
    }
    return beam;
}

float fog_sun(vec3 p, float depth) {
    float beam = sun_transmission(p);
    if ((frame.flags.x & STAGE_CSM) == 0u || beam == 0.0) { return beam; }
    uint count = min(frame.flags.y, 4u);
    uint c = 0u;
    for (; c < count; c += 1u) {
        if (depth < frame.cascade_end[c]) { break; }
    }
    if (c >= count) { return beam; }
    uint layers = ((frame.flags.x & STAGE_SHADOW_CACHE) != 0u)
        ? (15u | ((frame.flags.w >> 4u) & 240u)) : 240u;
    return beam * volume_shadow(c, volume_uvz(frame.cascade_vp[c], p),
                                volume_uvz(frame.movable_vp[c], p), layers);
}

// Composite disjoint intervals in linear HDR, returning (in-scatter, transmission).
vec4 evaluate_volumetric_stack(
    vec2 pixel, vec2 screen_uv, vec3 direction, float distance_in, out uint tile_lfv_count
) {
    uint vmask = fog_u.vol_flags.x;
    tile_lfv_count = 0u;
    vec3 ray_dir = direction;
    float ray_dist = distance_in;
    vec3 eye = frame.eye.xyz;
    if (fog_u.camera_depth.z > 0.5) {
        vec2 ndc = screen_uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
        vec4 far_point = frame.inv_clip_rel * vec4(ndc, 0.0, 1.0);
        vec3 offset;
        ray_dir = volume_ray(far_point.xyz / far_point.w, frame.view_z_row.xyz, true, offset);
        eye += offset;
    }
    float rate = axial_rate(frame.view_z_row.xyz, ray_dir);
    float axial_depth = ray_dist * rate;
    float handoff = froxel_handoff(rate);
    bool height_on = (vmask & STAGE_HEIGHT_FOG) != 0u;
    float start = height_on ? max(fog_u.distance_params.x, handoff) : handoff;
    float cutoff = fog_u.distance_params.y;
    uint curve = uint(fog_u.layer0_albedo.w + 0.5);
    float obs_y = min(eye.y, fog_u.clear_and_observer.w);
    vec3 acc_inscatter = vec3(0.0);
    float acc_trans = 1.0;
    if (ray_dist > start && (!height_on || cutoff <= 0.0 || curve == 2u || ray_dist <= cutoff)) {
        // Shafts replace direct lighting after the froxel grid. When height fog
        // is on both passes use its density, not a second homogeneous medium.
        float end_gr = start;
        if ((vmask & STAGE_GOD_RAYS) != 0u && fog_u.god_ray_params.x > 0.0 && fog_u.sun_phase_b.w > start) {
            end_gr = min(ray_dist, fog_u.sun_phase_b.w);
            float tau = height_on ? height_tau(obs_y, ray_dir.y, start, end_gr)
                                  : fog_u.camera_depth.w * (end_gr - start);
            vec4 gr = sample_god_rays_jbu(screen_uv, axial_depth, tau);
            acc_inscatter = gr.rgb;
            acc_trans = gr.a;
        }
        if (height_on) {
            // An empty interval has no depth: most shaft pixels end inside
            // the shaft range and skip the eight exponentials of this integral.
            float tail_tau = (ray_dist > end_gr) ? height_tau(obs_y, ray_dir.y, end_gr, ray_dist) : 0.0;
            float trans = acc_trans * exp(-tail_tau);
            float physical_opacity = 1.0 - trans;
            if (curve == 1u) {
                float tau = height_tau(obs_y, ray_dir.y, start, ray_dist);
                trans = exp(-tau * tau);
            } else if (curve == 2u) {
                trans = 1.0 - clamp((ray_dist - start) / max(cutoff - start, 1.0), 0.0, 1.0);
            }
#ifdef VELA_AERIAL
            if (curve == 3u) {
                trans = mix(trans, 1.0, fog_u.inscatter_params.w);
            }
#endif
            trans = clamp(max(trans, fog_u.inscatter_params.w), 0.0, 1.0);
            float fog_f = 1.0 - trans;
            float lit_start = max(end_gr, fog_u.distance_params.w);
            if (lit_start < ray_dist && fog_u.sun_phase_a.x > 0.0) {
                // Lit from where the shafts end: nothing before it, and the
                // rest is the tail integral above with the same endpoints.
                bool split = lit_start > end_gr;
                float prior_tau = split ? height_tau(obs_y, ray_dir.y, end_gr, lit_start) : 0.0;
                float lit_tau = split ? height_tau(obs_y, ray_dir.y, lit_start, ray_dist) : tail_tau;
                float weight = acc_trans * exp(-prior_tau) * (lit_tau * phi1_neg(lit_tau));
                float t = (lit_start + ray_dist) * 0.5;
                float beam = fog_sun(eye + ray_dir * t, rate * t);
                float ph = eval_phase_fn(fog_u.vol_flags.y, fog_u.sun_phase_a, fog_u.sun_phase_b, dot(ray_dir, frame.sun.xyz));
                acc_inscatter += frame.radiance.rgb * (fog_u.sun_phase_a.x * ph * weight * beam);
            }
            float dissolve = clamp(fog_f * fog_f * fog_u.layer1_albedo.w, 0.0, 1.0);
            vec3 horizon = mix(frame.ground.rgb, frame.sky.rgb, clamp(ray_dir.y * 0.5 + 0.5, 0.0, 1.0));
            vec3 base = mix(fog_u.inscatter_params.rgb, horizon, dissolve);
            acc_inscatter = base * fog_f + acc_inscatter * (fog_f / max(physical_opacity, 1e-7));
            acc_trans = trans;
        }
    }

    // Only voxelized volumes lose their near interval. The ray may cross a
    // local volume on both sides of the handoff, even on a sky pixel.
    if ((vmask & STAGE_LOCAL_FOG) != 0u && fog_u.lfv_dims.w > 0u) {
        uvec2 tile = min(uvec2(pixel) >> uvec2(fog_u.lfv_dims.z), fog_u.lfv_dims.xy - uvec2(1u));
        uint hdr = lfv_tiles[tile.y * fog_u.lfv_dims.x + tile.x];
        tile_lfv_count = min(hdr & 0xFFFFu, fog_u.lfv_dims.w);
        float mu = dot(ray_dir, frame.sun.xyz);
        for (uint k = 0u; k < tile_lfv_count; k += 1u) {
            uint word = lfv_tiles[(hdr >> 16u) + (k >> 1u)];
            uint idx = ((k & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
            GpuFogVolume vol = lfv_instances[idx];
            float a = (vol.meta.y != 0u) ? handoff : 0.0;
            if (ray_dist <= a) { continue; }
            float t;
            float tau = eval_lfv_optical_depth(vol, eye, ray_dir, a, ray_dist, t);
            if (tau > 1e-5) {
                float tv = exp(-tau);
                float ph = hg_phase(mu, vol.albedo_phase.w) * fog_sun(eye + ray_dir * t, rate * t);
                vec3 lit = (frame.radiance.rgb * ph + frame.sky.rgb * 0.55) * vol.albedo_phase.rgb + vol.emissive_scale.rgb;
                acc_inscatter = acc_inscatter * tv + lit * (1.0 - tv);
                acc_trans *= tv;
            }
        }
    }
    if ((vmask & STAGE_FROXEL_FOG) != 0u) {
        vec4 fx = sample_froxel_volume(screen_uv, min(axial_depth, fog_u.sun_phase_b.z));
        acc_inscatter = fx.rgb + acc_inscatter * fx.a;
        acc_trans *= fx.a;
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

const int STATIC_SHADOW_LAYER = 4;

// Coordinates are in texels, with sample centres at half integers. The
// reversed-Z receiver plane must be evaluated at the *actual* sample, even
// when the footprint is clipped by the edge of a map.
struct ShadowPlane {
    vec2 center;
    vec2 slope;
    float reference;
    int layer;
};

float shadow_compare(ShadowPlane plane, vec2 offset) {
    vec2 tap = clamp(plane.center + offset, vec2(0.5), vec2(frame.shadow_tuning.w - 0.5));
    float ref_z = plane.reference + dot(plane.slope, tap - plane.center);
    vec4 lookup = vec4(tap * frame.radiance.w, float(plane.layer), clamp(ref_z, 0.0, 1.0));
    return texture(sampler2DArrayShadow(shadow_array, shadow_sampler), lookup);
}

// Return (depth sum, count) for a blocker, not a comparison result. Raw
// fetches alias the comparison views and require neither blits nor mips.
vec2 shadow_blocker(ShadowPlane plane, vec2 offset) {
    ivec2 xy = ivec2(clamp(plane.center + offset, vec2(0.0), vec2(frame.shadow_tuning.w - 1.0)));
    ivec3 cell = ivec3(xy, plane.layer);
    float z = texelFetch(shadow_blockers, cell, 0).r;
    float ref_z = plane.reference + dot(plane.slope, vec2(xy) + vec2(0.5) - plane.center);
    return (z > max(0.0, ref_z)) ? vec2(z, 1.0) : vec2(0.0);
}

// Four symmetric taps per equal-area disk annulus. Rotating successive
// rings avoids lining all taps up on a horizontal or vertical shadow edge.
float shadow_ring(ShadowPlane plane, vec2 r) {
    vec2 t = vec2(-r.y, r.x);
    return shadow_compare(plane, r) + shadow_compare(plane, -r)
         + shadow_compare(plane, t) + shadow_compare(plane, -t);
}

float shadow_disk(ShadowPlane plane, float receiver_z, float texel_z, float texel) {
    // In an orthographic light volume texel_z = world texel / depth span.
    // Search up to the nearest possible caster, including the lit side of
    // a penumbra where the centre alone cannot see the blocker.
    float scale = frame.shadow_tuning.x / texel_z;
    float limit = min(frame.shadow_tuning.y / texel, (1.0 - receiver_z) * scale);
    if (limit <= 0.0) {
        return shadow_compare(plane, vec2(0.0));
    }
    vec2 blockers = shadow_blocker(plane, vec2(0.0));
    // One close pair and one wide pair, orthogonal in light space. Each
    // reaches across both axis-aligned edges. Keep the centre for contact.
    vec2 inner = vec2(0.707107, 0.707107) * min(2.0, limit * 0.5);
    vec2 outer = vec2(-0.65, 0.65) * limit;
    blockers += shadow_blocker(plane, inner) + shadow_blocker(plane, -inner)
              + shadow_blocker(plane, outer) + shadow_blocker(plane, -outer);
    // Radius in world space = blocker separation along the ray * tan(a).
    // Shrinking to contact converges to a single bilinear comparison.
    float radius = min(limit, (blockers.x / max(blockers.y, 1.0) - receiver_z) * scale);
    if (radius <= 0.0) {
        return shadow_compare(plane, vec2(0.0));
    }
    // Rotate the same eight taps in light space for large footprints.
    // Sharing the comparison instructions keeps contact shadows cheap.
    vec2 v = vec2(radius, 0.0);
    if (radius > 4.0) {
        float angle = 1.5707963 * fract(52.982 * fract(dot(floor(plane.center),vec2(0.06711,0.005837))));
        v = vec2(cos(angle),sin(angle))*radius;
    }
    vec2 w = vec2(-v.y,v.x);
    return (shadow_ring(plane, 0.483*v + 0.129*w)
          + shadow_ring(plane, 0.433*v + 0.750*w)) * 0.125;
}

float shadow_layer(vec3 p, vec3 n, float cam_dist, uint c, bool pinned, bool thin) {
    mat4 vp = frame.movable_vp[c];
    float texel = frame.movable_texel[c];
    float bias = frame.movable_depth_bias[c];
    int layer = int(c);
    if (pinned) {
        layer += STATIC_SHADOW_LAYER;
        vp = frame.cascade_vp[c];
        texel = frame.cascade_texel[c];
        bias = frame.cascade_depth_bias[c];
    }
    vec3 ndc = (vp * vec4(p, 1.0)).xyz;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    float size = frame.shadow_tuning.w;
    vec2 center = (ndc.xy * vec2(0.5, -0.5) + vec2(0.5)) * size;
    // Orthogonal VP rows have lengths 1/r, 1/r and 1/depth_span. Project
    // the geometric normal into *this* grid (a static hit can have an older
    // sun direction). Raster Y is inverted. Positive depth faces the sun.
    vec3 projected = (vp * vec4(n, 0.0)).xyz;
    vec3 row_z = vec3(vp[0].z, vp[1].z, vp[2].z);
    float inv_span = length(row_z);
    float texel_z = texel * inv_span;
    vec2 normal_xy = projected.xy * (0.5 * size * texel) * vec2(1.0, -1.0);
    float normal_z = projected.z / inv_span;
    float offset = max(max(0.0002, frame.sky.w * cam_dist * frame.shadow_tuning.z) / texel, frame.ground.w);
    vec2 shift = normal_xy * offset;
    vec2 slope = vec2(0.0);
    if (!thin && abs(normal_z) > 1e-6) {
        slope = -normal_xy * (texel_z / normal_z);
    }
    // Bias is applied once, not multiplied by kernel width. The hardware
    // compares four neighbours at each tap; cover their residual plane rise
    // after accounting for the relief already supplied by the normal shift.
    float residual = dot(slope, shift) + abs(slope.x) + abs(slope.y);
    float reference = ndc.z + max(bias + 0.25 * texel_z, residual + 1e-6);
    ShadowPlane plane = ShadowPlane(center + shift, slope, reference, layer);
    return shadow_disk(plane, ndc.z, texel_z, texel);
}

float sample_cascade(vec3 p, vec3 n, float cam_dist, uint c, bool thin) {
    bool cached = (frame.flags.x & STAGE_SHADOW_CACHE) != 0u;
    float vis = 1.0;
    if (cached) {
        vis = shadow_layer(p, n, cam_dist, c, true, thin);
    }
    if (vis > 0.0 && (!cached || ((frame.flags.w >> 8u) & (1u << c)) != 0u)) {
        vis = min(vis, shadow_layer(p, n, cam_dist, c, false, thin));
    }
    return vis;
}

vec2 evaluate_csm(vec3 world_p, vec3 n, vec3 ng, bool thin, float view_depth, float cam_dist) {
    uint count = frame.flags.y;
    if ((frame.flags.x & STAGE_CSM) == 0u || count == 0u) {
        return vec2(1.0, 0.0);
    }
    uint idx = select_cascade(view_depth, count);
    if (idx >= count) {
        return vec2(1.0, float(count));
    }
    // Thin foliage transmits from either side and is not a continuous plane.
    vec3 normal = (!thin && dot(ng, ng) > 1e-20) ? normalize(ng) : n;
    float vis = sample_cascade(world_p, normal, cam_dist, idx, thin);
    float fade_start = frame.cascade_fade_plane[idx];
    float fade_inv = frame.cascade_fade_inv[idx];
    if (fade_inv > 0.0 && view_depth > fade_start) {
        float t = smoothstep(0.0, 1.0, (view_depth - fade_start) * fade_inv);
        if (idx + 1u < count) {
            float next_vis = sample_cascade(world_p, normal, cam_dist, idx + 1u, thin);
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

#include "baked_light.glsl"
struct Surface {
    vec3 object_p;
    vec3 p;
    vec3 n;
    vec3 ng;
    bool oriented;
    vec4 base;
    vec4 glow;
    vec2 pixel;
    float ao;
    bool blend;
#ifdef BLENDED
    float opacity;
#endif
#ifdef VELA_BAKED
    Baked baked;
#endif
};

#include "surface_detail.glsl"

#include "sky.glsl"
#include "transmission_shadows.glsl"
// All lighting of one surface point: sun with cascaded and contact shadows,
// clustered local lights, ambient with occlusion, and the debug views.
struct Lighting {
    vec3 direct;
    vec3 indirect;
    vec2 csm;
    uint light_count;
#ifdef BLENDED
    float alpha; // what the surface keeps from the eye: its opacity and what it reflects
#endif
};

Lighting shade(Surface i, vec4 reflection) {
    float metal = clamp(i.base.w, 0.0, 1.0);
    float rough = clamp(abs(i.glow.w), 0.08, 1.0);
    vec3 to_eye = frame.eye.xyz - i.p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1e-5));
    vec3 n = normalize(i.n);
    vec3 ng = i.ng;
    if (!i.oriented) {
        ng = (dot(i.ng, v) < 0.0) ? -i.ng : i.ng;
        bool flip_n = (dot(ng, ng) > 1e-20) ? (dot(n, ng) < 0.0) : (dot(n, v) < 0.0);
        n = flip_n ? -n : n;
    }
    vec3 l_sun = frame.sun.xyz;
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(i.p, 1.0)), 0.001);

    vec3 base = clamp(i.base.rgb, vec3(0.0), vec3(1.0));
    vec3 f0 = mix(vec3(0.04), base, metal);
    vec3 albedo = clamp(surface_color(i, n, rough, cam_dist, base * (1.0 - metal)), vec3(0.0), vec3(1.0));
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);

    vec2 screen_uv = i.pixel * frame.viewport.zw;
    bool has_sun = max(frame.radiance.r, max(frame.radiance.g, frame.radiance.b)) > 1e-6;
    bool sun_debug = frame.flags.z == DEBUG_CASCADES
        || frame.flags.z == DEBUG_CACHE_STATUS
        || frame.flags.z == DEBUG_CONTACT_SHADOWS;
    vec2 csm = vec2(1.0, 0.0);
    float sun_vis = 1.0;
    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    if (has_sun || sun_debug) {
        if (dot(n, l_sun) > 0.0 || i.base.w == FOLIAGE || frame.flags.z == DEBUG_CASCADES || frame.flags.z == DEBUG_CACHE_STATUS) {
            csm = evaluate_csm(i.p, n, ng, i.base.w == FOLIAGE, view_depth, cam_dist);
        }
        sun_vis = csm.x;
        if (!i.blend && (frame.flags.x & STAGE_CONTACT_SHADOWS) != 0u) {
            // Full-resolution contact visibility maps one-to-one to framebuffer
            // pixels. Do not filter across neighboring silhouettes.
            float contact = texelFetch(contact_tex, ivec2(i.pixel), 0).r;
            sun_vis = min(sun_vis, contact);
        }
        if (has_sun) {
            sun_vis *= sun_transmission(i.p);
            // Orthogonal Stage 3 direct split: sun + clustered local lights.
            BrdfSplit sun_brdf = eval_pbr_split(energy, f0, rough, n, v, l_sun);
            if (i.base.w == FOLIAGE) {
                sun_brdf.diffuse += transmitted_sun(albedo, n, v);
            }
#ifdef VELA_BAKED
            if ((i.baked.replaces & BAKED_SUN) != 0u) { sun_brdf.diffuse = vec3(0.0); }
#endif
            vec3 sunlight = frame.radiance.rgb * sun_vis;
#ifdef VELA_COLORED_SHADOWS
            sunlight *= lens_shadow(i.p);
#endif
            direct_diff = sun_brdf.diffuse * sunlight;
            direct_spec = sun_brdf.specular * sunlight;
        }
    }

    uint cell_light_count = eval_clustered_local_lights(
        i.pixel, view_depth, energy, f0, rough, i.p, n, v, direct_diff, direct_spec
    );

    // Orthogonal Stage 4 indirect split: Bent Normal hemisphere + multi-bounce GTAO.
    float gtao_vis = 1.0;
    vec3 indirect_n = n;
    if (!i.blend && (frame.flags.x & STAGE_GTAO) != 0u) {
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
    // The bent normal guides diffuse access to the sky; the reflecting
    // hemisphere is still defined by the surface, even with GTAO enabled.
    vec3 refl = reflect(-v, n);
    float sky_weight = specular_sky_weight(n.y, refl.y, rough);
    vec3 env_spec = mix(frame.ground.rgb, frame.sky.rgb, sky_weight);
#ifdef VELA_IBL
    if (probe.params.y != 0.0 || probe.params.x != 0.0) {
        vec3 d = probe_direction(indirect_n);
        vec3 diffuse = probe.sh[0].rgb + probe.sh[1].rgb*d.x + probe.sh[2].rgb*d.y + probe.sh[3].rgb*d.z
            + probe.sh[4].rgb*d.x*d.y + probe.sh[5].rgb*d.y*d.z + probe.sh[6].rgb*d.z*d.x
            + probe.sh[7].rgb*(d.x*d.x-d.y*d.y) + probe.sh[8].rgb*(3.0*d.z*d.z-1.0);
        hemi = max(diffuse, vec3(0.0)) * probe.params.z;
        env_spec = textureLod(samplerCube(environment_cube, linear_sampler), probe_direction(refl),
                              rough * probe.params.w).rgb * probe.params.z;
    }
#endif
#ifdef VELA_BAKED
    env_spec *= baked_reflection(i.baked, hemi);
    if ((i.baked.replaces & BAKED_SKY) != 0u) { hemi = vec3(0.0); }
    vec3 baked = baked_diffuse(i.baked, albedo, gtao_vis, i.ao);
#endif
#if defined(VELA_SSR) && (defined(ENTRY_vis_resolve_fs) || defined(ENTRY_blend_fs))
    env_spec = mix(env_spec,reflection.rgb,reflection.a);
#endif
    gtao_vis *= i.ao;
    vec3 diff_ao = ao_multibounce(gtao_vis, albedo);
    float spec_ao = specular_ao(nv, gtao_vis, rough);
    vec3 indirect_diff = hemi * energy.diffuse * diff_ao;
#ifdef VELA_BAKED
    indirect_diff += baked * energy.diffuse;
#endif
    vec3 indirect_spec = env_spec * energy.specular * spec_ao;
#ifdef BLENDED
    // What a dielectric mirrors stays whole. The reflection of a metal is its colour and goes
    // with the opacity, or a metal could not be faded at all.
    float kept = 1.0 - metal;
    float mirrored = kept * dot(energy.specular, vec3(1.0 / 3.0));
    float alpha = max(mix(mirrored, 1.0, i.opacity), 1e-4);
    float shine = mix(i.opacity, 1.0, kept) / alpha;
    // Blending multiplies by alpha again. Fog in between is linear, so it stays right.
    direct_diff *= i.opacity / alpha;
    indirect_diff *= i.opacity / alpha;
    direct_spec *= shine;
    indirect_spec *= shine;
#endif

    return Lighting(direct_diff+direct_spec,indirect_diff+indirect_spec,vec2(sun_vis,csm.y),cell_light_count
#ifdef BLENDED
        , alpha
#endif
    );
}

// Apply view-dependent fog and debug modes once, never on the secondary ray.
// Sky and geometry share the atmosphere evaluation. For sky pixels p holds
// the unit ray instead of a world position; there is no surface to shade.
vec4 finish_surface(vec3 p, vec3 glow, vec2 pixel, Lighting lit, bool sky) {
    vec3 direct_total = lit.direct;
    vec3 indirect_total = lit.indirect;
    uint cell_light_count = lit.light_count;
    float sun_vis = lit.csm.x;
    uint cascade_idx = uint(lit.csm.y);
    vec3 hdr = glow + indirect_total + direct_total;
    vec2 screen_uv = pixel * frame.viewport.zw;
    vec3 to_eye = frame.eye.xyz - p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1e-5));
    float view_depth = max(dot(frame.view_z_row, vec4(p, 1.0)), 0.001);
    uint tile_lfv_count = 0u;
    vec4 vol_result = vec4(0.0, 0.0, 0.0, 1.0);
    if (fog_u.vol_flags.x != 0u) {
        vec3 ray_dir = sky ? p : -v;
        float start = frame.environment.z;
        float end = fog_u.distance_params.z;
        float dist = frame.parallel.w > 0.0 ? view_depth : cam_dist;
        bool fade = start > 0.0 && end > start && dist > start;
        float fog_dist = sky ? end : (fade ? min(dist, end) : dist);
        vol_result = evaluate_volumetric_stack(pixel, screen_uv, ray_dir, fog_dist, tile_lfv_count);
#ifdef VELA_AERIAL
        if ((fog_u.vol_flags.x & STAGE_HEIGHT_FOG) != 0u && fog_u.layer0_albedo.w == 3.0) {
            // Retain T of surface luminance but only T² of its chroma.
            float luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
            hdr = mix(vec3(luma), hdr, vol_result.a);
        }
#endif
        if (sky || fade) {
            hdr = mix(hdr, sky_radiance(ray_dir), sky ? 1.0 : smoothstep(start, end, dist));
        }
        hdr = hdr * vol_result.a + vol_result.rgb;
    } else if (frame.environment.x > 0.0) {
        float optical_depth = cam_dist * frame.environment.x;
        hdr = mix(frame.sky.rgb, hdr, exp(-optical_depth * optical_depth));
    }
    uint debug_mode = frame.flags.z;
    if (sky) {
        if (debug_mode == DEBUG_FOG_TRANSMITTANCE) {
            hdr = vec3(vol_result.a);
        } else if (debug_mode == DEBUG_VOLUMETRIC_INSCATTER) {
            hdr = vol_result.rgb;
        } else if (debug_mode == DEBUG_LOCAL_FOG_TILES) {
            hdr = tile_lfv_count > 0u ? heatmap_color(float(tile_lfv_count) / 8.0) : vec3(0.05);
        }
        return vec4(hdr, 1.0);
    }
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

#if defined(ENTRY_fragment) || defined(ENTRY_blend_fs)
#if defined(ENTRY_blend_fs) && defined(VELA_SSR)
layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;
layout(set = 2, binding = 13) uniform texture2D hdr_snapshot;
#include "reflections.glsl"
#endif
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) in vec3 v_object_p;
layout(location = 5) flat in uint v_lod;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 ng = cross(dFdx(v_p), dFdy(v_p));
    Surface surface = Surface(v_object_p, v_p, v_n, ng, false, v_base, v_glow, gl_FragCoord.xy, 1.0, false
#ifdef BLENDED
        , 1.0
#endif
    );
    float alpha = 1.0;
#ifdef VELA_MATERIALS
    surface.n = normalize(surface.n);
    vec3 map_v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    Factors m = read_maps(surface.n, v_p, map_v);
#ifndef VELA_BLEND
    if (m.blend) { discard; }
#else
    if (m.blend && (frame.flags.x & STAGE_HDR) == 0u && m.color.a < 0.5) { discard; }
#endif
    surface.base.rgb *= m.color.rgb;
    if (surface.base.w >= 0.0) { surface.base.w *= m.orm.b; }
    surface.glow *= vec4(m.emission, m.orm.g);
    surface.ao = m.orm.r;
    surface.blend = m.blend;
    alpha = m.color.a;
#ifdef BLENDED
    // Without the HDR stage nothing blends.
    if ((frame.flags.x & STAGE_HDR) != 0u) { surface.opacity = m.opacity; }
#endif
#endif
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
    if (frame.flags.z == DEBUG_GEOMETRY_CLUSTERS) {
        o_color = cluster_debug(uint(v_base.x), normalize(v_n));
        return;
    }
    vec4 reflection = vec4(0.0);
#if defined(ENTRY_blend_fs) && defined(VELA_SSR)
    if (frame.ssr.w > 0.0) {
        surface.n = normalize(surface.n);
        vec4 hit = trace_reflection(surface);
        if (hit.w > 0.0) {
            reflection = vec4(texelFetch(hdr_snapshot, ivec2(hit.xy), 0).rgb, hit.w);
        }
    }
#endif
    Lighting lit = shade(surface, reflection);
    vec3 glow = surface.glow.rgb;
#ifdef BLENDED
    glow *= surface.opacity / lit.alpha;
    alpha = m.cover * lit.alpha;
#endif
    vec4 color = finish_surface(surface.p, glow, surface.pixel, lit, false);
    o_color = vec4(min(color.rgb, vec3(65504.0)), alpha);
}
#endif

#ifdef ENTRY_vis_resolve_fs
#ifdef VELA_MATERIALS
layout(set = 2, binding = 12) uniform utexture2D surface_tex;
#endif
layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;

layout(location = 0) out vec4 o_color;

#include "visibility_surface.glsl"
#ifdef VELA_SSR
#include "reflections.glsl"
#endif

// Bit 16 in flags.w requests raw radiance before exposure and display mapping.
vec3 resolve_color(vec3 radiance) {
    // An unattenuated solar disk can exceed FP16. Do not poison neighboring
    // temporal or bloom samples with an infinite render-target value.
    if ((frame.flags.w & 65536u) != 0u) { return min(radiance,vec3(65504.0)); }
    return tonemap(radiance * frame.eye.w);
}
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
    bool sky = vis.x == 0u;
    vec3 p;
    vec3 glow = vec3(0.0);
    Lighting lit = Lighting(vec3(0.0), vec3(0.0), vec2(0.0), 0u);
    if (sky) {
        if (fog_u.vol_flags.x == 0u) {
            discard;
        }
        vec2 sky_ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
        vec4 sh = frame.inv_clip_rel * vec4(sky_ndc.x, sky_ndc.y, 0.0, 1.0);
        float sw = (abs(sh.w) < 1e-18) ? ((sh.w < 0.0) ? -1e-18 : 1e-18) : sh.w;
        p = frame.parallel.w > 0.0 ? -frame.parallel.xyz : normalize(sh.xyz / sw);
    } else {
        if (debug_mode == DEBUG_GEOMETRY_CLUSTERS) {
            o_color = cluster_debug(vis.x & 0x7FFFFFFFu, unpack_oct_normal(vis.y));
            return;
        }
        Surface receiver = visible_surface(px,gl_FragCoord.xy,vis);
        p = receiver.p;
        glow = receiver.glow.rgb;
#ifdef VELA_SSR
        lit = shade_reflection(receiver);
#else
        lit = shade(receiver,vec4(0.0));
#endif
    }
    vec4 color = finish_surface(p, glow, gl_FragCoord.xy, lit, sky);
    o_color = vec4(resolve_color(color.rgb), 1.0);
#ifdef VELA_MIP_BLUR
    float z = sky ? 0.0 : dot(frame.view_z_row, vec4(p, 1.0));
    float t = smoothstep(0.0, 1.0, (z - frame.mip_blur.x) * frame.mip_blur.y);
    o_color.a = frame.mip_blur.w + t * frame.mip_blur.z;
#endif
}
#endif
