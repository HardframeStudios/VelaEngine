#version 450
#ifdef ENTRY_macro_fs_fog
#define ENTRY_macro_fs
#define CLOUD_FOG
#endif
#ifdef ENTRY_macro_motion_fs_fog
#define ENTRY_macro_motion_fs
#define CLOUD_FOG
#endif
#ifdef ENTRY_micro_fs_fog
#define ENTRY_micro_fs
#define CLOUD_FOG
#endif
#ifdef ENTRY_micro_motion_fs_fog
#define ENTRY_micro_motion_fs
#define CLOUD_FOG
#endif
#ifdef ENTRY_orbital_fs_fog
#define ENTRY_orbital_fs
#define CLOUD_FOG
#endif

// QAVR v3 Render Stage:
// 1. Exact Mara-McGuire Ray-Sphere Macro Quads (`TriangleStrip`, exact round silhouette + gl_FragDepth)
// 2. Zero-Indirection RGB555 + 17-bit rounded IEEE Reverse-Z Micro-Splat Fullscreen Resolve
// 3. Additive Analytical GTO / Volumetric Orbital Glow Quads (Early-Z `GreaterEqual`, depth write off)

#include "cloud_common.glsl"

// set = 0, binding = 0: `frame` (CloudFrame uniform declared in cloud_common.glsl)
layout(std430, set = 0, binding = 1) readonly buffer MacroSpheresBuf {
    Sphere macro_spheres[];
};
layout(std430, set = 0, binding = 2) readonly buffer MicroVisBuf {
    uint micro_vis[];
};
layout(std430, set = 0, binding = 3) readonly buffer OrbitalSpheresBuf {
    Sphere orbital_spheres[];
};

#ifdef CLOUD_FOG
vec3 shade_sphere_fog(
    Sphere s,
    vec3 n_view,
    vec3 v_view,
    float world_y,
    float eye_y,
    float ray_dir_y,
    float cam_dist
) {
    vec4 ar = unpackUnorm4x8(s.albedo_roughness);
    vec2 erg = unpackHalf2x16(s.emission_rg);
    vec2 ebm = unpackHalf2x16(s.emission_b_metallic);
    vec3 lit_rad = frame.radiance.rgb;
    if (dot(n_view, frame.sun_view.xyz) > 0.0) {
        lit_rad *= cloud_sun_transmission(world_y);
    }
    vec3 lin = shade_pbr_linear(
        frame.sun_view.xyz,
        lit_rad,
        frame.sky.rgb,
        frame.ground.rgb,
        frame.inv_view,
        ar.rgb,
        max(ar.w, 0.08),
        vec3(erg.x, erg.y, ebm.x),
        clamp(ebm.y, 0.0, 1.0),
        n_view,
        v_view
    );
    vec4 fog = cloud_eval_fog_ray(eye_y, ray_dir_y, cam_dist);
    return cloud_output(lin * fog.a + fog.rgb);
}
#else
vec3 shade_sphere(Sphere s, vec3 n_view, vec3 v_view) {
    vec4 ar = unpackUnorm4x8(s.albedo_roughness);
    vec2 erg = unpackHalf2x16(s.emission_rg);
    vec2 ebm = unpackHalf2x16(s.emission_b_metallic);
    return shade_pbr(
        frame.sun_view.xyz,
        frame.radiance.rgb,
        frame.sky.rgb,
        frame.ground.rgb,
        frame.inv_view,
        ar.rgb,
        max(ar.w, 0.08),
        vec3(erg.x, erg.y, ebm.x),
        clamp(ebm.y, 0.0, 1.0),
        n_view,
        v_view
    );
}
#endif

#ifdef ENTRY_macro_vs
layout(location = 0) flat out vec3 v_c_view;
layout(location = 1) flat out float v_radius;
layout(location = 2) flat out uint v_macro_idx;

void main() {
    uint vid = uint(gl_VertexIndex);
    uint iid = uint(gl_InstanceIndex);
    if (iid >= frame.config.w) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        v_c_view = vec3(0.0);
        v_radius = 0.0;
        v_macro_idx = 0u;
        return;
    }
    Sphere s = macro_spheres[iid];
    vec3 c_view = (frame.view * vec4(s.center_radius.xyz, 1.0)).xyz;
    float r = s.center_radius.w;
    float cz = -c_view.z;
    float near_z = frame.viewport.z;
    bool is_ortho = frame.tuning.w > 0.5;
    vec2 bx = ordered(is_ortho
        ? (vec2(c_view.x - r, c_view.x + r) * frame.proj_params.x)
        : (axis_bounds(c_view.x, cz, r, near_z) * frame.proj_params.x));
    vec2 by = ordered(is_ortho
        ? (vec2(c_view.y - r, c_view.y + r) * frame.proj_params.y)
        : (axis_bounds(c_view.y, cz, r, near_z) * frame.proj_params.y));
    vec2 shift = cloud_ndc_shift();
    float pad_x = 1.0 / frame.viewport.x;
    float pad_y = 1.0 / frame.viewport.y;
    float x = ((vid & 1u) != 0u) ? (bx.y + shift.x + pad_x) : (bx.x + shift.x - pad_x);
    float y = ((vid & 2u) != 0u) ? (by.y + shift.y + pad_y) : (by.x + shift.y - pad_y);
    float front_z = max(cz - r, near_z);
    float rev_z = is_ortho
        ? (frame.proj_params.z * (-front_z) + frame.proj_params.w)
        : (-frame.proj_params.z + frame.proj_params.w / front_z);
    gl_Position = vec4(x, y, clamp(rev_z, 0.0, 1.0), 1.0);
    v_c_view = c_view;
    v_radius = r;
    v_macro_idx = iid;
}
#endif

#if defined(ENTRY_macro_fs) || defined(ENTRY_macro_motion_fs)
layout(location = 0) flat in vec3 v_c_view;
layout(location = 1) flat in float v_radius;
layout(location = 2) flat in uint v_macro_idx;

layout(location = 0) out vec4 o_color;

#ifdef ENTRY_macro_motion_fs
// Depth-winning cloud pixels must not inherit mesh motion from behind.
layout(location = 1) out uvec2 o_visibility;
#endif
void main() {
    vec2 shift = cloud_ndc_shift();
    float ndc_x = (gl_FragCoord.x / frame.viewport.x) * 2.0 - 1.0 - shift.x;
    float ndc_y = 1.0 - (gl_FragCoord.y / frame.viewport.y) * 2.0 - shift.y;
    bool is_ortho = frame.tuning.w > 0.5;
    float near_z = frame.viewport.z;
    vec3 n_view = vec3(0.0);
    vec3 v_view = vec3(0.0);
    float rev_z = 0.0;
#ifdef CLOUD_FOG
    float cam_dist = 0.0;
    float ray_dir_y = 0.0;
    float world_y = 0.0;
    float eye_y = frame.inv_view[3].y;
#endif

    if (is_ortho) {
        float ox = ndc_x / frame.proj_params.x;
        float oy = ndc_y / frame.proj_params.y;
        float dx = ox - v_c_view.x;
        float dy = oy - v_c_view.y;
        float discrim = v_radius * v_radius - (dx * dx + dy * dy);
        if (discrim < 0.0) {
            discard;
        }
        float dz = sqrt(discrim);
        float z0 = v_c_view.z + dz;
        float z1 = v_c_view.z - dz;
        float z_hit = z0;
        if (-z0 >= near_z) {
            rev_z = clamp(frame.proj_params.z * z0 + frame.proj_params.w, 0.0, 1.0);
            n_view = normalize(vec3(dx, dy, dz));
        } else if (-z1 >= near_z) {
            z_hit = z1;
            rev_z = clamp(frame.proj_params.z * z1 + frame.proj_params.w, 0.0, 1.0);
            n_view = normalize(vec3(-dx, -dy, dz));
        } else {
            discard;
        }
        v_view = vec3(0.0, 0.0, 1.0);
#ifdef CLOUD_FOG
        cam_dist = max(-z_hit, 0.0);
        ray_dir_y = -frame.inv_view[2].y;
        vec3 inv_y = vec3(frame.inv_view[0].y, frame.inv_view[1].y, frame.inv_view[2].y);
        world_y = dot(inv_y, vec3(ox, oy, z_hit)) + eye_y;
        eye_y = world_y - ray_dir_y * cam_dist;
#endif
    } else {
        vec3 d = normalize(vec3(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, -1.0));
        float b = dot(v_c_view, d);
        vec3 o_perp = v_c_view - b * d;
        float discrim = v_radius * v_radius - dot(o_perp, o_perp);
        if (discrim < 0.0) {
            discard;
        }
        float s = sqrt(discrim);
        float hit_t = b - s;
        vec3 p_view = hit_t * d;
        float z_dist = -p_view.z;
        bool inside = false;
        if (z_dist < near_z) {
            hit_t = b + s;
            p_view = hit_t * d;
            z_dist = -p_view.z;
            if (z_dist < near_z) {
                discard;
            }
            inside = true;
        }
        rev_z = clamp(-frame.proj_params.z + frame.proj_params.w / z_dist, 0.0, 1.0);
        vec3 n_raw = inside ? (v_c_view - p_view) : (p_view - v_c_view);
        n_view = (dot(n_raw, n_raw) > 1e-10) ? normalize(n_raw) : (-d);
        v_view = -d;
#ifdef CLOUD_FOG
        cam_dist = max(hit_t, 0.0);
        vec3 inv_y = vec3(frame.inv_view[0].y, frame.inv_view[1].y, frame.inv_view[2].y);
        ray_dir_y = dot(inv_y, d);
        world_y = eye_y + ray_dir_y * cam_dist;
#endif
    }

    Sphere sphere = macro_spheres[v_macro_idx];
#ifdef ENTRY_macro_motion_fs
    o_visibility = uvec2(sphere.orbital, 0u);
#endif
#ifdef CLOUD_FOG
    o_color = vec4(shade_sphere_fog(sphere, n_view, v_view, world_y, eye_y, ray_dir_y, cam_dist), 1.0);
#else
    o_color = vec4(shade_sphere(sphere, n_view, v_view), 1.0);
#endif
    gl_FragDepth = rev_z;
}
#endif

#ifdef ENTRY_micro_vs
void main() {
    uint vid = uint(gl_VertexIndex);
    float x = (vid == 1u) ? 3.0 : -1.0;
    float y = (vid == 2u) ? 3.0 : -1.0;
    gl_Position = vec4(x, y, 0.0, 1.0);
}
#endif

#if defined(ENTRY_micro_fs) || defined(ENTRY_micro_motion_fs)
layout(location = 0) out vec4 o_color;

#ifdef ENTRY_micro_motion_fs
// Depth-winning cloud pixels must not inherit mesh motion from behind.
layout(location = 1) out uvec2 o_visibility;
#endif
void main() {
    uint px = uint(gl_FragCoord.x);
    uint py = uint(gl_FragCoord.y);
    if (px >= frame.config.x || py >= frame.config.y) {
        discard;
    }
    uint pidx = py * frame.config.x + px;
    uint mv = micro_vis[pidx];
#ifdef ENTRY_micro_motion_fs
    // Instance + 1. Zero moves with the camera alone: never reuse visibility from behind the sphere.
    uint owner = uint(frame.sun_view.w);
    if (owner == 2u) {
        uint planes = frame.tile_u.z;
        if (planes == 0u) {
            owner = micro_vis[frame.config.x * frame.config.y + pidx] & 0x7FFFu;
        } else {
            uint plane = 0u;
            if (planes == 2u) {
                uint other = micro_vis[frame.config.x * frame.config.y + pidx];
                // At the same depth and rank the odd instance has the greater ID.
                if ((other >> 15u) >= (mv >> 15u)) {
                    mv = other;
                    plane = 1u;
                }
            }
            if (mv == 0u) {
                discard;
            }
            uint key = (mv >> 15u) - 1u;
            owner = (key % OWNERS_PER_WORD) * planes + plane + 1u;
            uint z17 = MIN_CLOUD_Z17 + key / OWNERS_PER_WORD;
            mv = (z17 << 15u) | (mv & 0x7FFFu);
        }
    }
    o_visibility = uvec2(owner > 0u ? 0x40000000u + owner : 0u, 0u);
#endif

    if (mv == 0u) {
        discard;
    }
    float rev_z = unpack_micro_depth(mv);
    vec3 rgb = unpack_rgb555(mv & 0x7FFFu);
#ifdef CLOUD_FOG
    if (cloud_linear_output()) {
        vec2 shift = cloud_ndc_shift();
        float ndc_x = (gl_FragCoord.x / frame.viewport.x) * 2.0 - 1.0 - shift.x;
        float ndc_y = 1.0 - (gl_FragCoord.y / frame.viewport.y) * 2.0 - shift.y;
        bool is_ortho = frame.tuning.w > 0.5;
        vec3 inv_y = vec3(frame.inv_view[0].y, frame.inv_view[1].y, frame.inv_view[2].y);
        float eye_y = frame.inv_view[3].y;
        float ray_dir_y;
        float cam_dist;
        if (is_ortho) {
            float z_view = (rev_z - frame.proj_params.w) / frame.proj_params.z;
            cam_dist = max(-z_view, 0.0);
            ray_dir_y = -frame.inv_view[2].y;
            float world_y = dot(inv_y, vec3(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, z_view)) + eye_y;
            eye_y = world_y - ray_dir_y * cam_dist;
        } else {
            float z_dist = frame.proj_params.w / max(rev_z + frame.proj_params.z, 1e-6);
            vec3 view_dir = vec3(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, -1.0);
            float inv_len = inversesqrt(dot(view_dir, view_dir));
            cam_dist = z_dist / inv_len;
            ray_dir_y = dot(inv_y, view_dir) * inv_len;
        }
        vec4 fog = cloud_eval_fog_ray(eye_y, ray_dir_y, cam_dist);
        rgb = cloud_output(rgb * fog.a + fog.rgb);
    }
#endif
    o_color = vec4(rgb, 1.0);
    gl_FragDepth = rev_z;
}
#endif

#ifdef ENTRY_orbital_vs
layout(location = 0) flat out vec3 v_c_view;
layout(location = 1) flat out float v_radius;
layout(location = 2) flat out uint v_macro_idx;

void main() {
    uint vid = uint(gl_VertexIndex);
    uint iid = uint(gl_InstanceIndex);
    if (iid >= frame.extra_u.x) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        v_c_view = vec3(0.0);
        v_radius = 0.0;
        v_macro_idx = 0u;
        return;
    }
    Sphere s = orbital_spheres[iid];
    vec3 c_view = (frame.view * vec4(s.center_radius.xyz, 1.0)).xyz;
    float r = s.center_radius.w;
    float cz = -c_view.z;
    float near_z = frame.viewport.z;
    vec2 bx = ordered(axis_bounds(c_view.x, cz, r, near_z) * frame.proj_params.x);
    vec2 by = ordered(axis_bounds(c_view.y, cz, r, near_z) * frame.proj_params.y);
    vec2 shift = cloud_ndc_shift();
    float pad_x = 1.0 / frame.viewport.x;
    float pad_y = 1.0 / frame.viewport.y;
    float x = ((vid & 1u) != 0u) ? (bx.y + shift.x + pad_x) : (bx.x + shift.x - pad_x);
    float y = ((vid & 2u) != 0u) ? (by.y + shift.y + pad_y) : (by.x + shift.y - pad_y);
    float front_z = max(cz - r, near_z);
    float rev_z = clamp(-frame.proj_params.z + frame.proj_params.w / front_z, 0.0, 1.0);
    gl_Position = vec4(x, y, rev_z, 1.0);
    v_c_view = c_view;
    v_radius = r;
    v_macro_idx = iid;
}
#endif

#ifdef ENTRY_orbital_fs
layout(location = 0) flat in vec3 v_c_view;
layout(location = 1) flat in float v_radius;
layout(location = 2) flat in uint v_macro_idx;

layout(location = 0) out vec4 o_color;

void main() {
    vec2 shift = cloud_ndc_shift();
    float ndc_x = (gl_FragCoord.x / frame.viewport.x) * 2.0 - 1.0 - shift.x;
    float ndc_y = 1.0 - (gl_FragCoord.y / frame.viewport.y) * 2.0 - shift.y;
    vec3 d = normalize(vec3(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, -1.0));
    Sphere s = orbital_spheres[v_macro_idx];
    vec3 glow = eval_orbital_glow(s.orbital, v_radius, v_c_view, d, frame.inv_view, frame.tuning.z);
    if (dot(glow, glow) <= 1e-7) {
        discard;
    }
#ifdef CLOUD_FOG
    float cam_dist = length(v_c_view);
    vec3 world_p = (frame.inv_view * vec4(v_c_view, 1.0)).xyz;
    glow *= cloud_eval_fog(world_p, cam_dist, false).a;
#endif
    o_color = vec4(cloud_output(glow), 1.0);
}
#endif
