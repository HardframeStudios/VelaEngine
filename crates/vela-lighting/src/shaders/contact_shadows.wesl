// Stage 5 — Early-out screen-space Reverse-Z depth-window contact shadows.
// Immediately exits on sky pixels or surfaces facing away from the sun (nl <= 0),
// skipping ~40-50% of screen pixels with zero ray steps.

import package::common::{
    reconstruct_view_pos,
    spatial_noise,
    view_depth_from_ndc,
};

struct ContactUniform {
    view_proj: mat4x4f,
    proj: mat4x4f,
    inv_view: mat4x4f,
    proj_params: vec4f, // inv_fx, inv_fy, near, far
    viewport: vec4f,    // width, height, inv_w, inv_h
    sun_dir: vec4f,     // xyz = sun direction, w = is_ortho
    params: vec4f,      // ray_length, world_space_flag, tolerance_scale, frame_mod8
    intensities: vec4f, // casting_intensity, non_casting_intensity, num_steps_f, 0
}

@group(0) @binding(0) var<uniform> u: ContactUniform;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var contact_out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn contact_shadows_cs(@builtin(global_invocation_id) gid: vec3u) {
    let size = vec2u(u32(u.viewport.x), u32(u.viewport.y));
    if gid.x >= size.x || gid.y >= size.y {
        return;
    }

    let px = vec2i(gid.xy);
    let start_depth = textureLoad(depth_tex, px, 0).r;
    if start_depth <= 0.0 {
        textureStore(contact_out, px, vec4f(1.0));
        return;
    }

    let n_sample = textureLoad(normal_tex, px, 0);
    let n_world = normalize(n_sample.xyz * 2.0 - vec3f(1.0));
    let sun = u.sun_dir.xyz;
    // Fast early-out: surfaces facing away from the sun are already in self-shadow.
    if dot(n_world, sun) <= 0.005 {
        textureStore(contact_out, px, vec4f(1.0));
        return;
    }

    let is_ortho = u.sun_dir.w > 0.5;
    let uv = (vec2f(px) + vec2f(0.5)) * u.viewport.zw;
    let view_depth = view_depth_from_ndc(start_depth, u.proj_params.z, u.proj_params.w, is_ortho);
    let view_pos = reconstruct_view_pos(uv, view_depth, u.proj_params.xy, is_ortho);
    let world_pos = (u.inv_view * vec4f(view_pos, 1.0)).xyz;

    let screen_ray_scale = select(view_depth * max(u.proj_params.x, u.proj_params.y), 1.0, is_ortho);
    let ray_len = u.params.x * select(screen_ray_scale, 1.0, u.params.y > 0.5);
    if ray_len <= 1e-4 {
        textureStore(contact_out, px, vec4f(1.0));
        return;
    }

    let start_clip = u.view_proj * vec4f(world_pos, 1.0);
    let end_clip = start_clip + u.view_proj * vec4f(sun * ray_len, 0.0);
    // In Vela right-handed view space, -Z points away from camera, so moving -ray_len
    // calibrates the exact Reverse-Z depth span corresponding to `ray_len` at this pixel.
    let depth_clip = start_clip + u.proj * vec4f(0.0, 0.0, -ray_len, 0.0);

    let ray_start = start_clip.xyz / max(abs(start_clip.w), 1e-6);
    let ray_end = end_clip.xyz / max(abs(end_clip.w), 1e-6);
    let ray_depth_ndc = depth_clip.z / max(abs(depth_clip.w), 1e-6);
    let ray_delta = ray_end - ray_start;

    let steps = max(u32(u.intensities.z), 1u);
    let step_t = 1.0 / f32(steps);
    let tolerance = max(abs(ray_depth_ndc - ray_start.z) * step_t * u.params.z, 1e-6);
    let dither = spatial_noise(vec2f(px) + vec2f(0.5), u.params.w);

    let first_t = (dither - 0.5) * step_t + step_t;
    let start_uv = vec2f(ray_start.x * 0.5 + 0.5, 0.5 - ray_start.y * 0.5);
    let delta_uv = vec2f(ray_delta.x * 0.5, -ray_delta.y * 0.5);

    var cur_uv = start_uv + delta_uv * first_t;
    var cur_z = ray_start.z + ray_delta.z * first_t + tolerance;
    let step_uv = delta_uv * step_t;
    let step_z = ray_delta.z * step_t;
    let max_coord = vec2i(size) - vec2i(1);

    var visibility = 1.0;
    for (var i = 0u; i < steps; i = i + 1u) {
        if any(cur_uv <= vec2f(0.0)) || any(cur_uv >= vec2f(1.0)) {
            break;
        }
        let sample_px = clamp(vec2i(cur_uv * u.viewport.xy), vec2i(0), max_coord);
        let sample_z = textureLoad(depth_tex, sample_px, 0).r;
        if sample_z > 0.0 && sample_z != start_depth && abs(cur_z - sample_z) < tolerance {
            let hit_meta = textureLoad(normal_tex, sample_px, 0);
            let occ = select(u.intensities.y, u.intensities.x, hit_meta.w >= 0.5);
            visibility = clamp(1.0 - occ, 0.0, 1.0);
            break;
        }
        cur_uv = cur_uv + step_uv;
        cur_z = cur_z + step_z;
    }

    textureStore(contact_out, px, vec4f(visibility, visibility, visibility, 1.0));
}
