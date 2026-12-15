// Unified Forward+ HDR / LDR Lit Shader (Stages 1-6):
// - Stage 1: 4-cascade CSM + tangential distance-scaled normal offset + 4-tap bilinear tent PCF
// - Stage 2: Cache hit/miss overlay support
// - Stage 3: Orthogonal direct/indirect radiance split (linear HDR or inline ACES fallback)
// - Stage 4: Screen-space GTAO multi-bounce + specular occlusion + world Bent Normal hemisphere
// - Stage 5: Screen-space contact shadows combined exclusively with sun direct term
// - Stage 6: Forward+ 3D logarithmic froxel clustered point & spot lights

import package::common::{
    instance_row,
    lod_code,
    lod_visible,
    ao_multibounce,
    env_brdf_approx,
    eval_pbr_split,
    specular_ao,
    tonemap,
    unpack_oct_normal,
};

const STAGE_CSM: u32 = 1u;
const STAGE_SHADOW_CACHE: u32 = 2u;
const STAGE_HDR: u32 = 4u;
const STAGE_GTAO: u32 = 8u;
const STAGE_BENT_NORMAL: u32 = 16u;
const STAGE_CONTACT_SHADOWS: u32 = 32u;
const STAGE_CLUSTERED_LIGHTS: u32 = 64u;

const DEBUG_LIT: u32 = 0u;
const DEBUG_CASCADES: u32 = 1u;
const DEBUG_CACHE_STATUS: u32 = 2u;
const DEBUG_DIRECT_ONLY: u32 = 3u;
const DEBUG_INDIRECT_ONLY: u32 = 4u;
const DEBUG_GTAO: u32 = 5u;
const DEBUG_BENT_NORMALS: u32 = 6u;
const DEBUG_CONTACT_SHADOWS: u32 = 7u;
const DEBUG_LIGHT_CLUSTERS: u32 = 8u;
const DEBUG_GEOMETRY_CLUSTERS: u32 = 9u;

struct LitFrame {
    clip: mat4x4f,
    inv_clip_rel: mat4x4f,
    cascade_vp: array<mat4x4f, 4>,
    cascade_end: vec4f,
    cascade_fade_plane: vec4f,
    cascade_fade_inv: vec4f,
    cascade_texel: vec4f,
    cascade_depth_bias: vec4f,
    view_z_row: vec4f,
    eye: vec4f,           // xyz = eye, w = exposure
    parallel: vec4f,      // xyz = parallel view dir, w = is_ortho
    sun: vec4f,           // xyz = sun dir, w = source_radius
    radiance: vec4f,      // xyz = sun radiance, w = inv_shadow_size
    sky: vec4f,           // xyz = sky ambient, w = normal_bias
    ground: vec4f,        // xyz = ground ambient, w = texel_normal_bias
    shadow_tuning: vec4f, // receiver_depth_bias, pcf_radius, inv_focal_x, shadow_size_f
    viewport: vec4f,      // width, height, inv_w, inv_h
    z_params: vec4f,      // b, o, s, 0
    grid_dims: vec4u,     // tiles_x, tiles_y, z_slices, pixel_shift
    flags: vec4u,         // stage_mask, cascade_count, debug_view, cache_hit_mask
    environment: vec4f, // fog density, surface grain, reserved, reserved
}

struct GpuLocalLight {
    world_pos_radius: vec4f,
    color_falloff: vec4f,
    spot_dir_cos: vec4f,
    view_pos_inv_cos: vec4f,
}

@group(0) @binding(0) var<uniform> frame: LitFrame;
@group(0) @binding(1) var shadow_array: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var gtao_tex: texture_2d<f32>;
@group(0) @binding(4) var contact_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var<storage, read> lights: array<GpuLocalLight>;
@group(0) @binding(7) var<storage, read> cell_headers: array<vec2u>;
@group(0) @binding(8) var<storage, read> cell_indices: array<u32>;
@group(0) @binding(9) var static_shadow_array: texture_depth_2d_array;

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}
@group(1) @binding(0) var<storage, read> instances: array<Instance>;

@group(2) @binding(0) var<storage, read> v_pool_verts: array<f32>;
@group(2) @binding(1) var<storage, read> v_cluster_verts: array<u32>;
@group(2) @binding(2) var<storage, read> v_vis_clusters: array<vec4u>;

@group(2) @binding(10) var vis_tex: texture_2d<u32>;
@group(2) @binding(11) var vis_depth_tex: texture_2d<f32>;

struct Input {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) row: u32,
}

struct LitVsOut {
    @invariant @builtin(position) clip: vec4f,
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) @interpolate(flat) base: vec4f,
    @location(3) @interpolate(flat) glow: vec4f,
    @location(4) object_p: vec3f,
    @location(5) @interpolate(flat) lod: u32,
}

struct LitFsIn {
    @builtin(position) clip: vec4f,
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) @interpolate(flat) base: vec4f,
    @location(3) @interpolate(flat) glow: vec4f,
    @location(4) object_p: vec3f,
    @location(5) @interpolate(flat) lod: u32,
}

// Pool offsets are stable across culling passes, unlike compacted draw slots.
fn cluster_debug(key: u32, n: vec3f) -> vec4f {
    let light = 0.38 + 0.62 * max(dot(n, frame.sun.xyz), 0.0);
    var h = key * 0x9E3779B9u;
    h = (h ^ (h >> 16u)) * 0x85EBCA6Bu;
    let rgb = vec3f(vec3u(h, h >> 8u, h >> 16u) & vec3u(255u)) / 255.0;
    return vec4f(light * select(0.08 + rgb * 0.92, vec3f(0.14), key == 1u), 1.0);
}

@vertex fn vertex(i: Input) -> LitVsOut {
    let inst = instances[instance_row(i.row)];
    let p4 = vec4f(i.p, 1.0);
    let world = vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    let x = cross(inst.b.xyz, inst.c.xyz);
    let y = cross(inst.c.xyz, inst.a.xyz);
    let z = cross(inst.a.xyz, inst.b.xyz);
    let n = normalize(vec3f(dot(x, i.n), dot(y, i.n), dot(z, i.n))) * sign(dot(x, inst.a.xyz));
    let base = select(inst.base, vec4f(1.0, 0.0, 0.0, 0.0), frame.flags.z == DEBUG_GEOMETRY_CLUSTERS);
    return LitVsOut(frame.clip * vec4f(world, 1.0), world, n, base, inst.glow, p4.xyz, lod_code(i.row, 0u));
}

@vertex fn vertex_virtual(@builtin(vertex_index) vid: u32) -> LitVsOut {
    let vis = v_vis_clusters[vid >> 9u];
    let local_v = vid & 511u;
    var vp: vec3f;
    var vn: vec3f;
    if (vis.y & 0x80000000u) != 0u {
        let qoff = vis.y & 0x7FFFFFFFu;
        let ox = bitcast<f32>(v_cluster_verts[qoff]);
        let oy = bitcast<f32>(v_cluster_verts[qoff + 1u]);
        let oz = bitcast<f32>(v_cluster_verts[qoff + 2u]);
        let q = bitcast<f32>(v_cluster_verts[qoff + 3u]);
        let pv = qoff + 4u + local_v * 3u;
        let w0 = v_cluster_verts[pv];
        let w1 = v_cluster_verts[pv + 1u];
        let w2 = v_cluster_verts[pv + 2u];
        let dx = f32(w0 & 0x1FFFFFu);
        let dy = f32((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        let dz = f32((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3f(dx, dy, dz), vec3f(q), vec3f(ox, oy, oz));
        let oct = unpack2x16snorm(w2);
        let nz = 1.0 - abs(oct.x) - abs(oct.y);
        let t = max(-nz, 0.0);
        vn = normalize(vec3f(
            oct.x + select(t, -t, oct.x >= 0.0),
            oct.y + select(t, -t, oct.y >= 0.0),
            nz,
        ));
    } else {
        let gv = v_cluster_verts[vis.y + local_v] * 6u;
        vp = vec3f(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
        vn = vec3f(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
    }
    let inst = instances[instance_row(vis.x)];
    let p4 = vec4f(vp, 1.0);
    let world = vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    let x = cross(inst.b.xyz, inst.c.xyz);
    let y = cross(inst.c.xyz, inst.a.xyz);
    let z = cross(inst.a.xyz, inst.b.xyz);
    let n = normalize(vec3f(dot(x, vn), dot(y, vn), dot(z, vn))) * sign(dot(x, inst.a.xyz));
    let base = select(inst.base, vec4f(f32((vis.y & 0x3FFFFFFFu) + 2u), 0.0, 0.0, 0.0), frame.flags.z == DEBUG_GEOMETRY_CLUSTERS);
    return LitVsOut(frame.clip * vec4f(world, 1.0), world, n, base, inst.glow, p4.xyz, lod_code(vis.x, vis.w));
}

fn select_cascade(view_depth: f32, count: u32) -> u32 {
    let gt = vec4f(
        select(0.0, 1.0, view_depth >= frame.cascade_end.x),
        select(0.0, 1.0, view_depth >= frame.cascade_end.y),
        select(0.0, 1.0, view_depth >= frame.cascade_end.z),
        select(0.0, 1.0, view_depth >= frame.cascade_end.w),
    );
    let idx = u32(gt.x + gt.y + gt.z + gt.w);
    return min(idx, count);
}

fn tent4_active(base: vec2f, off0: vec2f, off1: vec2f, w0: vec2f, w1: vec2f, layer: i32, ref_z: f32) -> f32 {
    let s00 = textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off0.x, off0.y), layer, ref_z);
    let s10 = textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off1.x, off0.y), layer, ref_z);
    let s01 = textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off0.x, off1.y), layer, ref_z);
    let s11 = textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off1.x, off1.y), layer, ref_z);
    return ((w0.x * s00 + w1.x * s10) * w0.y + (w0.x * s01 + w1.x * s11) * w1.y) * 0.0625;
}

fn tent4_static(base: vec2f, off0: vec2f, off1: vec2f, w0: vec2f, w1: vec2f, layer: i32, ref_z: f32) -> f32 {
    let s00 = textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off0.x, off0.y), layer, ref_z);
    let s10 = textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off1.x, off0.y), layer, ref_z);
    let s01 = textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off0.x, off1.y), layer, ref_z);
    let s11 = textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off1.x, off1.y), layer, ref_z);
    return ((w0.x * s00 + w1.x * s10) * w0.y + (w0.x * s01 + w1.x * s11) * w1.y) * 0.0625;
}

fn tent9_active(
    base: vec2f,
    off0: vec2f,
    off1: vec2f,
    off2: vec2f,
    w0: vec2f,
    w1: vec2f,
    w2: vec2f,
    layer: i32,
    ref_z: f32,
) -> f32 {
    let r0 = w0.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off0.x, off0.y), layer, ref_z)
        + w1.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off1.x, off0.y), layer, ref_z)
        + w2.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off2.x, off0.y), layer, ref_z);
    let r1 = w0.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off0.x, off1.y), layer, ref_z)
        + w1.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off1.x, off1.y), layer, ref_z)
        + w2.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off2.x, off1.y), layer, ref_z);
    let r2 = w0.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off0.x, off2.y), layer, ref_z)
        + w1.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off1.x, off2.y), layer, ref_z)
        + w2.x * textureSampleCompareLevel(shadow_array, shadow_sampler, base + vec2f(off2.x, off2.y), layer, ref_z);
    return (w0.y * r0 + w1.y * r1 + w2.y * r2) * (1.0 / 81.0);
}

fn tent9_static(
    base: vec2f,
    off0: vec2f,
    off1: vec2f,
    off2: vec2f,
    w0: vec2f,
    w1: vec2f,
    w2: vec2f,
    layer: i32,
    ref_z: f32,
) -> f32 {
    let r0 = w0.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off0.x, off0.y), layer, ref_z)
        + w1.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off1.x, off0.y), layer, ref_z)
        + w2.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off2.x, off0.y), layer, ref_z);
    let r1 = w0.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off0.x, off1.y), layer, ref_z)
        + w1.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off1.x, off1.y), layer, ref_z)
        + w2.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off2.x, off1.y), layer, ref_z);
    let r2 = w0.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off0.x, off2.y), layer, ref_z)
        + w1.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off1.x, off2.y), layer, ref_z)
        + w2.x * textureSampleCompareLevel(static_shadow_array, shadow_sampler, base + vec2f(off2.x, off2.y), layer, ref_z);
    return (w0.y * r0 + w1.y * r1 + w2.y * r2) * (1.0 / 81.0);
}

// Exact hardware-bilinear separable Castaño tent PCF: 4-tap 3x3 (spread <= 1.15)
// or 9-tap 5x5 (spread > 1.15) with strictly 1-texel-unit offsets for C0 monotonicity.
fn sample_cascade_tent4(world_p: vec3f, n: vec3f, nl: f32, cam_dist: f32, cascade: u32) -> f32 {
    let texel_world = frame.cascade_texel[cascade];
    let dist_bias = max(0.0002, frame.sky.w * cam_dist * frame.shadow_tuning.z);
    let offset_len = max(dist_bias, texel_world * frame.ground.w);

    // Shift purely perpendicular to the sun ray so surface XY clears shadow texel steps
    // without introducing light-space depth detachment (Peter-Panning).
    let l = frame.sun.xyz;
    let perp = n - l * dot(n, l);
    let perp_len = length(perp);
    let n_perp = select(n, perp / max(perp_len, 1e-5), perp_len > 1e-4);
    let slope_scale = sqrt(max(1.0 - nl * nl, 0.0));
    let biased_p = world_p + n_perp * (offset_len * max(slope_scale, 0.25)) + l * (texel_world * 0.25);

    let q = frame.cascade_vp[cascade] * vec4f(biased_p, 1.0);
    let ndc = q.xyz / q.w;
    if any(abs(ndc.xy) > vec2f(1.0)) || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }

    let uv = ndc.xy * vec2f(0.5, -0.5) + vec2f(0.5);
    let ref_z = min(ndc.z + frame.cascade_depth_bias[cascade], 1.0);

    let size = frame.shadow_tuning.w;
    let inv_size = frame.radiance.w;
    let tc = uv * size - vec2f(0.5);
    let f = fract(tc);
    let base_center = (floor(tc) + vec2f(0.5)) * inv_size;

    let spread = frame.shadow_tuning.y * max(frame.sun.w, 0.25);
    let layer = i32(cascade);
    let use_cache = (frame.flags.x & STAGE_SHADOW_CACHE) != 0u;
    let has_movable = ((frame.flags.w >> 8u) & (1u << cascade)) != 0u;

    if spread <= 1.15 {
        let w0 = vec2f(3.0) - 2.0 * f;
        let w1 = vec2f(1.0) + 2.0 * f;
        let off0 = (-(vec2f(1.0) - f) / w0) * inv_size;
        let off1 = (vec2f(1.0) + f / w1) * inv_size;
        if use_cache {
            let vis_static = tent4_static(base_center, off0, off1, w0, w1, layer, ref_z);
            if vis_static > 0.001 && has_movable {
                return min(vis_static, tent4_active(base_center, off0, off1, w0, w1, layer, ref_z));
            }
            return vis_static;
        }
        return tent4_active(base_center, off0, off1, w0, w1, layer, ref_z);
    }

    let w0 = vec2f(3.0) - 2.0 * f;
    let w1 = vec2f(5.0);
    let w2 = vec2f(1.0) + 2.0 * f;
    let off0 = (vec2f(-1.0) - (vec2f(1.0) - f) / w0) * inv_size;
    let off1 = ((vec2f(2.0) + f) * 0.2) * inv_size;
    let off2 = (vec2f(2.0) + f / w2) * inv_size;
    if use_cache {
        let vis_static = tent9_static(base_center, off0, off1, off2, w0, w1, w2, layer, ref_z);
        if vis_static > 0.001 && has_movable {
            return min(vis_static, tent9_active(base_center, off0, off1, off2, w0, w1, w2, layer, ref_z));
        }
        return vis_static;
    }
    return tent9_active(base_center, off0, off1, off2, w0, w1, w2, layer, ref_z);
}

fn evaluate_csm(world_p: vec3f, n: vec3f, nl: f32, view_depth: f32, cam_dist: f32) -> vec2f {
    let count = frame.flags.y;
    if (frame.flags.x & STAGE_CSM) == 0u || count == 0u {
        return vec2f(1.0, 0.0);
    }
    let idx = select_cascade(view_depth, count);
    if idx >= count {
        return vec2f(1.0, f32(count));
    }

    var vis = sample_cascade_tent4(world_p, n, nl, cam_dist, idx);
    let fade_start = frame.cascade_fade_plane[idx];
    let fade_inv = frame.cascade_fade_inv[idx];
    if fade_inv > 0.0 && view_depth > fade_start {
        let t = smoothstep(0.0, 1.0, (view_depth - fade_start) * fade_inv);
        if idx + 1u < count {
            let next_vis = sample_cascade_tent4(world_p, n, nl, cam_dist, idx + 1u);
            vis = mix(vis, next_vis, t);
        } else {
            vis = mix(vis, 1.0, t);
        }
    }
    return vec2f(vis, f32(idx));
}

fn cascade_color(idx: u32) -> vec3f {
    if idx == 0u { return vec3f(0.15, 0.85, 0.35); }
    if idx == 1u { return vec3f(0.95, 0.82, 0.12); }
    if idx == 2u { return vec3f(0.95, 0.42, 0.10); }
    if idx == 3u { return vec3f(0.85, 0.14, 0.55); }
    return vec3f(0.35, 0.40, 0.50);
}

fn heatmap_color(norm: f32) -> vec3f {
    let t = clamp(norm, 0.0, 1.0);
    let r = clamp(1.5 - abs(4.0 * t - 3.0), 0.0, 1.0);
    let g = clamp(1.5 - abs(4.0 * t - 2.0), 0.0, 1.0);
    let b = clamp(1.5 - abs(4.0 * t - 1.0), 0.0, 1.0);
    return vec3f(r, g, b);
}

// One visible point, whatever produced it: a rasterized mesh or cluster today,
// a visibility-buffer resolve later. `ng` is the unnormalized geometric normal
// (zero when unknown) and `pixel` the framebuffer position of the point.
fn grain_hash(p: vec3f) -> f32 {
    let a = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    let b = a + dot(a, a.yzx + vec3f(33.33));
    return fract((b.x + b.y) * b.z);
}

fn grain_noise(p: vec3f) -> f32 {
    let cell = floor(p);
    let u = smoothstep(vec3f(0.0), vec3f(1.0), fract(p));
    let dx = vec3f(1.0, 0.0, 0.0);
    let dy = dx.zxy;
    let dz = dx.yzx;
    let l = mix(vec4f(grain_hash(cell), grain_hash(cell+dy), grain_hash(cell+dz), grain_hash(cell+dy+dz)),
                vec4f(grain_hash(cell+dx), grain_hash(cell+dx+dy), grain_hash(cell+dx+dz), grain_hash(cell+dx+dy+dz)), u.x);
    let m = mix(l.xz, l.yw, u.y);
    return mix(m.x, m.y, u.z);
}

struct Surface {
    object_p: vec3f,
    p: vec3f,
    n: vec3f,
    ng: vec3f,
    base: vec4f,
    glow: vec4f,
    pixel: vec2f,
}

@fragment fn fragment(i: LitFsIn) -> @location(0) vec4f {
    let ng = cross(dpdx(i.p), dpdy(i.p));
    if !lod_visible(i.clip.xy, i.lod) { discard; }
    if frame.flags.z == DEBUG_GEOMETRY_CLUSTERS {
        return cluster_debug(u32(i.base.x), normalize(i.n));
    }
    return shade(Surface(i.object_p, i.p, i.n, ng, i.base, i.glow, i.clip.xy));
}

// All lighting of one surface point: sun with cascaded and contact shadows,
// clustered local lights, ambient with occlusion, and the debug views.
fn shade(i: Surface) -> vec4f {
    let metal = clamp(i.base.w, 0.0, 1.0);
    let rough = clamp(abs(i.glow.w), 0.08, 1.0);
    let to_eye = frame.eye.xyz - i.p;
    let cam_dist = length(to_eye);
    let v = select(to_eye / max(cam_dist, 1e-5), frame.parallel.xyz, frame.parallel.w > 0.0);
    let front = normalize(i.n);
    let raw_ng = i.ng;
    let ng = select(raw_ng, -raw_ng, dot(raw_ng, v) < 0.0);
    let flip_n = select(dot(front, v) < 0.0, dot(front, ng) < 0.0, dot(ng, ng) > 1e-20);
    let n = select(front, -front, flip_n);
    let l_sun = frame.sun.xyz;
    let nl = max(dot(n, l_sun), 0.0);
    let nv = max(dot(n, v), 0.001);
    let view_depth = max(dot(frame.view_z_row, vec4f(i.p, 1.0)), 0.001);

    let f0 = mix(vec3f(0.04), i.base.rgb, metal);
    var albedo = i.base.rgb * (1.0 - metal);
    if frame.environment.y > 0.0 && cam_dist < 28.0 {
        let weight = saturate(frame.environment.y) * smoothstep(0.55,0.9,rough) * (1.0-smoothstep(12.0,28.0,cam_dist));
        let p = i.object_p * vec3f(1.0, 0.15 + 0.85*abs(n.y), 1.0);
        let coarse = grain_noise(p*4.0);
        let ridges = grain_noise(p*27.0 + vec3f(coarse));
        let fine = grain_noise(p*114.0);
        let grain = clamp(0.93 + (coarse-0.5)*0.92 + (ridges-0.5)*1.32 + (fine-0.5)*1.1, 0.13, 1.95);
        albedo *= mix(1.0,grain,weight);
    }

    let csm = evaluate_csm(i.p, n, nl, view_depth, cam_dist);
    var sun_vis = csm.x;
    let cascade_idx = u32(csm.y);

    let screen_uv = i.pixel * frame.viewport.zw;
    if (frame.flags.x & STAGE_CONTACT_SHADOWS) != 0u {
        let contact = textureSampleLevel(contact_tex, linear_sampler, screen_uv, 0.0).r;
        sun_vis = min(sun_vis, contact);
    }

    // Orthogonal Stage 3 direct split: sun + clustered local lights.
    let sun_brdf = eval_pbr_split(albedo, f0, rough, n, v, l_sun);
    var direct_diff = sun_brdf.diffuse * frame.radiance.rgb * sun_vis;
    var direct_spec = sun_brdf.specular * frame.radiance.rgb * sun_vis;

    var cell_light_count = 0u;
    if (frame.flags.x & STAGE_CLUSTERED_LIGHTS) != 0u && frame.grid_dims.x > 0u {
        let px = vec2u(i.pixel);
        let tile_xy = min(px >> vec2u(frame.grid_dims.w), frame.grid_dims.xy - vec2u(1u));
        let z_arg = max(view_depth * frame.z_params.x + frame.z_params.y, 1.0);
        let z_slice = min(u32(max(log2(z_arg) * frame.z_params.z, 0.0)), frame.grid_dims.z - 1u);
        let cell_idx = (z_slice * frame.grid_dims.y + tile_xy.y) * frame.grid_dims.x + tile_xy.x;
        let header = cell_headers[cell_idx];
        cell_light_count = header.x;
        let start = header.y;

        for (var k = 0u; k < cell_light_count; k = k + 1u) {
            let light = lights[cell_indices[start + k]];
            let to_light = light.world_pos_radius.xyz - i.p;
            let dist_sq = dot(to_light, to_light);
            let rad = light.world_pos_radius.w;
            let inv_r2 = 1.0 / max(rad * rad, 1e-6);
            let ratio_sq = dist_sq * inv_r2;
            if ratio_sq >= 1.0 || dist_sq <= 1e-8 {
                continue;
            }
            let l_dir = to_light * inverseSqrt(dist_sq);
            let falloff_exp = light.color_falloff.w;
            var atten = 0.0;
            if falloff_exp <= 0.0 {
                let win = clamp(1.0 - ratio_sq * ratio_sq, 0.0, 1.0);
                atten = (win * win) / (dist_sq + 1.0);
            } else {
                atten = pow(clamp(1.0 - ratio_sq, 0.0, 1.0), falloff_exp);
            }
            if light.spot_dir_cos.w > -1.5 {
                let cone = clamp((dot(l_dir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.view_pos_inv_cos.w, 0.0, 1.0);
                atten = atten * cone * cone;
            }
            if atten > 1e-5 {
                let lb = eval_pbr_split(albedo, f0, rough, n, v, l_dir);
                let l_rad = light.color_falloff.rgb * atten;
                direct_diff = direct_diff + lb.diffuse * l_rad;
                direct_spec = direct_spec + lb.specular * l_rad;
            }
        }
    }

    // Orthogonal Stage 4 indirect split: Bent Normal hemisphere + multi-bounce GTAO.
    var gtao_vis = 1.0;
    var indirect_n = n;
    if (frame.flags.x & STAGE_GTAO) != 0u {
        let ao_sample = textureSampleLevel(gtao_tex, linear_sampler, screen_uv, 0.0);
        gtao_vis = ao_sample.a;
        if (frame.flags.x & STAGE_BENT_NORMAL) != 0u {
            let decoded = ao_sample.rgb * 2.0 - vec3f(1.0);
            if dot(decoded, decoded) > 1e-4 {
                indirect_n = normalize(decoded);
            }
        }
    }

    let hemi = mix(frame.ground.rgb, frame.sky.rgb, indirect_n.y * 0.5 + 0.5);
    let refl = reflect(-v, indirect_n);
    let env_spec = mix(frame.ground.rgb, frame.sky.rgb, refl.y * 0.5 + 0.5);
    let env_brdf = env_brdf_approx(nv, rough);
    let diff_ao = ao_multibounce(gtao_vis, albedo);
    let spec_ao = specular_ao(nv, gtao_vis, rough);
    let indirect_diff = hemi * albedo * (vec3f(1.0) - f0) * diff_ao;
    let indirect_spec = env_spec * (f0 * env_brdf.x + vec3f(env_brdf.y)) * spec_ao;

    let direct_total = direct_diff + direct_spec;
    let indirect_total = indirect_diff + indirect_spec;
    var hdr = i.glow.rgb + indirect_total + direct_total;

    if frame.environment.x > 0.0 {
        let optical_depth = cam_dist * frame.environment.x;
        hdr = mix(frame.sky.rgb, hdr, exp(-optical_depth * optical_depth));
    }
    let debug_mode = frame.flags.z;
    if debug_mode == DEBUG_CASCADES {
        let tint = cascade_color(cascade_idx);
        hdr = mix(hdr * 0.45, tint * (0.35 + 0.65 * sun_vis), 0.65);
    } else if debug_mode == DEBUG_CACHE_STATUS {
        let is_hit = cascade_idx < 4u && ((frame.flags.w & (1u << cascade_idx)) != 0u);
        let tint = select(vec3f(0.95, 0.18, 0.12), vec3f(0.12, 0.88, 0.36), is_hit);
        hdr = mix(hdr * 0.40, tint * (0.40 + 0.60 * sun_vis), 0.65);
    } else if debug_mode == DEBUG_DIRECT_ONLY {
        hdr = direct_total;
    } else if debug_mode == DEBUG_INDIRECT_ONLY {
        hdr = indirect_total;
    } else if debug_mode == DEBUG_LIGHT_CLUSTERS {
        let heat = heatmap_color(f32(cell_light_count) / 24.0);
        hdr = select(hdr * 0.25, mix(hdr * 0.3, heat * 1.4, 0.72), cell_light_count > 0u);
    }

    if (frame.flags.x & STAGE_HDR) == 0u {
        return vec4f(tonemap(hdr * frame.eye.w), 1.0);
    }
    return vec4f(hdr, 1.0);
}

@vertex fn vis_resolve_vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32((vid >> 1u) & 1u) * 4 - 1);
    return vec4f(x, y, 0.0, 1.0);
}

// Single-pass Visibility Buffer resolve calling `shade(Surface)` with fused ACES tonemap.
@fragment fn vis_resolve_fs(@builtin(position) clip_pos: vec4f) -> @location(0) vec4f {
    let debug_mode = frame.flags.z;
    let screen_uv = clip_pos.xy * frame.viewport.zw;
    if debug_mode == DEBUG_GTAO {
        let ao = textureSampleLevel(gtao_tex, linear_sampler, screen_uv, 0.0).a;
        return vec4f(vec3f(ao), 1.0);
    }
    if debug_mode == DEBUG_BENT_NORMALS {
        let bn = textureSampleLevel(gtao_tex, linear_sampler, screen_uv, 0.0).rgb;
        return vec4f(bn, 1.0);
    }
    if debug_mode == DEBUG_CONTACT_SHADOWS {
        let cs = textureSampleLevel(contact_tex, linear_sampler, screen_uv, 0.0).r;
        return vec4f(vec3f(cs), 1.0);
    }

    let px = vec2i(clip_pos.xy);
    let vis = textureLoad(vis_tex, px, 0);
    if vis.x == 0u {
        discard;
    }
    if debug_mode == DEBUG_GEOMETRY_CLUSTERS {
        return cluster_debug(vis.x & 0x7FFFFFFFu, unpack_oct_normal(vis.y));
    }
    let row = (vis.x & 0x7FFFFFFFu) - 1u;
    let inst = instances[row];
    let n = unpack_oct_normal(vis.y);
    let z_ndc = textureLoad(vis_depth_tex, px, 0).r;
    let ndc = vec2f(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    let h = frame.inv_clip_rel * vec4f(ndc.x, ndc.y, z_ndc, 1.0);
    let world_p = frame.eye.xyz + h.xyz * (1.0 / h.w);

    // `n` was already oriented against `ng = cross(dpdx(p), dpdy(p))` in `prepass_fs`,
    // so passing `ng = n` preserves smooth grazing silhouette normals without double-flipping.
    let rel = world_p - vec3f(inst.a.w, inst.b.w, inst.c.w);
    let x = cross(inst.b.xyz, inst.c.xyz);
    let y = cross(inst.c.xyz, inst.a.xyz);
    let z = cross(inst.a.xyz, inst.b.xyz);
    let object_p = (rel.x*x + rel.y*y + rel.z*z) / dot(inst.a.xyz,x);
    let hdr = shade(Surface(object_p, world_p, n, n, inst.base, inst.glow, clip_pos.xy));
    return vec4f(tonemap(hdr.rgb * frame.eye.w), 1.0);
}
