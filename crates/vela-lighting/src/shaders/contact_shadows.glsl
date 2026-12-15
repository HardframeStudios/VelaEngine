#version 450
// Stage 5 — Early-out screen-space Reverse-Z depth-window contact shadows.
// Reads the Rg32Uint Visibility Buffer directly (zero Rgba8/Rgb10a2 normal pass)
// and exits entire 8x8 workgroup tiles immediately when all pixels are sky or
// facing away from the sun (nl <= 0.005).

#include "common.glsl"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(std140, set = 0, binding = 0) uniform ContactUniform {
    mat4 view_proj;
    mat4 proj;
    mat4 inv_view;
    vec4 proj_params; // inv_fx, inv_fy, near, far
    vec4 viewport;    // width, height, inv_w, inv_h
    vec4 sun_dir;     // xyz = sun direction, w = is_ortho
    vec4 params;      // ray_length, world_space_flag, tolerance_scale, frame_mod8
    vec4 intensities; // casting_intensity, non_casting_intensity, num_steps_f, 0
} u;

layout(set = 0, binding = 1) uniform texture2D depth_tex;
layout(set = 0, binding = 2) uniform utexture2D vis_tex;
layout(rgba8, set = 0, binding = 3) uniform writeonly image2D contact_out;

shared uint wg_active;

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    uint lid = gl_LocalInvocationIndex;

    if (lid == 0u) {
        wg_active = 0u;
    }
    barrier();

    uvec2 size = uvec2(uint(u.viewport.x), uint(u.viewport.y));
    bool in_bounds = gid.x < size.x && gid.y < size.y;
    ivec2 px = ivec2(gid.xy);
    vec3 sun = u.sun_dir.xyz;

    bool is_active = false;
    float start_depth = 0.0;
    if (in_bounds) {
        uvec4 vis = texelFetch(vis_tex, px, 0);
        if (vis.x != 0u) {
            vec3 n_world = unpack_oct_normal(vis.y);
            if (dot(n_world, sun) > 0.005) {
                start_depth = texelFetch(depth_tex, px, 0).r;
                if (start_depth > 0.0) {
                    is_active = true;
                    atomicOr(wg_active, 1u);
                }
            }
        }
        if (!is_active) {
            imageStore(contact_out, px, vec4(1.0));
        }
    }
    barrier();

    if (wg_active == 0u || !is_active) {
        return;
    }

    bool is_ortho = u.sun_dir.w > 0.5;
    vec2 uv = (vec2(px) + vec2(0.5)) * u.viewport.zw;
    float view_depth = view_depth_from_ndc(start_depth, u.proj_params.z, u.proj_params.w, is_ortho);
    vec3 view_pos = reconstruct_view_pos(uv, view_depth, u.proj_params.xy, is_ortho);
    vec3 world_pos = (u.inv_view * vec4(view_pos, 1.0)).xyz;

    float screen_ray_scale = is_ortho ? 1.0 : (view_depth * max(u.proj_params.x, u.proj_params.y));
    float ray_len = u.params.x * ((u.params.y > 0.5) ? 1.0 : screen_ray_scale);
    if (ray_len <= 1e-4) {
        imageStore(contact_out, px, vec4(1.0));
        return;
    }

    vec4 start_clip = u.view_proj * vec4(world_pos, 1.0);
    vec4 end_clip = start_clip + u.view_proj * vec4(sun * ray_len, 0.0);
    vec4 depth_clip = start_clip + u.proj * vec4(0.0, 0.0, -ray_len, 0.0);

    // A fixed world length can project through the eye at close range.
    if (!is_ortho && end_clip.w <= u.proj_params.z) {
        imageStore(contact_out, px, vec4(1.0));
        return;
    }
    vec3 ray_start = start_clip.xyz / max(abs(start_clip.w), 1e-6);
    vec3 ray_end = end_clip.xyz / max(abs(end_clip.w), 1e-6);
    float ray_depth_ndc = depth_clip.z / max(abs(depth_clip.w), 1e-6);
    vec3 ray_delta = ray_end - ray_start;

    uint steps = max(uint(u.intensities.z), 1u);
    float step_t = 1.0 / float(steps);
    float tolerance = max(abs(ray_depth_ndc - ray_start.z) * step_t * u.params.z, 1e-6);
    float dither = spatial_noise(vec2(px) + vec2(0.5), u.params.w);

    float first_t = (dither - 0.5) * step_t + step_t;
    vec2 start_uv = vec2(ray_start.x * 0.5 + 0.5, 0.5 - ray_start.y * 0.5);
    vec2 delta_uv = vec2(ray_delta.x * 0.5, -ray_delta.y * 0.5);

    // A subpixel contact ray cannot resolve an independent blocker. Fade
    // rather than snapping it off as the surface recedes into the CSM.
    vec2 span = delta_uv * u.viewport.xy;
    float weight = smoothstep(1.0, 16.0, dot(span, span));
    if (weight == 0.0) {
        imageStore(contact_out, px, vec4(1.0));
        return;
    }

    vec2 cur_uv = start_uv + delta_uv * first_t;
    float cur_z = ray_start.z + ray_delta.z * first_t + tolerance;
    vec2 step_uv = delta_uv * step_t;
    float step_z = ray_delta.z * step_t;
    ivec2 max_coord = ivec2(size) - ivec2(1);

    float visibility = 1.0;
    for (uint i = 0u; i < steps; i = i + 1u) {
        if (any(lessThanEqual(cur_uv, vec2(0.0))) || any(greaterThanEqual(cur_uv, vec2(1.0)))) {
            break;
        }
        ivec2 sample_px = clamp(ivec2(cur_uv * u.viewport.xy), ivec2(0), max_coord);
        float sample_z = texelFetch(depth_tex, sample_px, 0).r;
        if (sample_z > 0.0 && sample_z != start_depth && abs(cur_z - sample_z) < tolerance) {
            uint hit_meta = texelFetch(vis_tex, sample_px, 0).x;
            float occ = ((hit_meta & 0x80000000u) != 0u) ? u.intensities.x : u.intensities.y;
            visibility = 1.0 - weight * clamp(occ, 0.0, 1.0);
            break;
        }
        cur_uv = cur_uv + step_uv;
        cur_z = cur_z + step_z;
    }

    imageStore(contact_out, px, vec4(visibility, visibility, visibility, 1.0));
}
