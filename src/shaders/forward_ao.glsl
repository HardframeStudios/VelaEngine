#version 450

// Opt-in depth-only forward ambient occlusion & directional contact shadows.
// Reconstructs view-space positions via `inv_proj` (exact for orthographic,
// off-center orthographic, and perspective cameras) and edge-preserving normals
// from the two nearest depth neighbors per axis — zero G-buffer, zero color copy.

#ifdef ENTRY_vertex
layout(location = 0) out vec2 v_uv;

void main() {
    uint i = uint(gl_VertexIndex);
    vec2 uv = vec2(float((i << 1u) & 2u), float(i & 2u));
    v_uv = uv;
    gl_Position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
#endif

#ifdef ENTRY_fragment
layout(std140, set = 0, binding = 0) uniform ForwardAoUniform {
    mat4 proj;
    mat4 inv_proj;
    vec4 sun_dir_view; // xyz = view-space dir toward sun, w = contact ray length
    vec4 params;       // x = ao_radius, y = ao_strength, z = bias, w = contact_strength
    vec4 viewport;     // xy = width, height, zw = inv_w, inv_h
    uvec4 counts;      // x = ao_samples (4..16), y = contact_steps (0..16), z = is_ortho, w = pad
} u;

layout(set = 0, binding = 1) uniform texture2D depth_tex;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

float load_depth(ivec2 px) {
    ivec2 lim = max(ivec2(u.viewport.xy) - ivec2(1), ivec2(0));
    return texelFetch(depth_tex, clamp(px, ivec2(0), lim), 0).r;
}

vec3 view_pos_from_px(ivec2 px, float depth) {
    vec2 uv = (vec2(px) + vec2(0.5)) * u.viewport.zw;
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 v = u.inv_proj * vec4(ndc, depth, 1.0);
    return v.xyz / max(abs(v.w), 1e-7) * (v.w < 0.0 ? -1.0 : 1.0);
}

vec3 project_uv_depth(vec3 view_p) {
    vec4 c = u.proj * vec4(view_p, 1.0);
    float inv_w = 1.0 / max(abs(c.w), 1e-7);
    vec3 ndc = c.xyz * inv_w;
    return vec3(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

float hash_angle(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z) * 6.2831853;
}

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    float dc = load_depth(px);
    if (dc <= 0.0) {
        o_color = vec4(1.0);
        return;
    }

    vec3 pc = view_pos_from_px(px, dc);
    bool is_ortho = u.counts.z != 0u;
    vec3 view_dir = is_ortho ? vec3(0.0, 0.0, 1.0) : normalize(-pc);

    // Two-nearest-neighbor edge-preserving normal reconstruction (Turanszki / Wu).
    float dl = load_depth(px + ivec2(-1, 0));
    float dr = load_depth(px + ivec2(1, 0));
    float du = load_depth(px + ivec2(0, -1));
    float dd = load_depth(px + ivec2(0, 1));

    vec3 pl = view_pos_from_px(px + ivec2(-1, 0), dl);
    vec3 pr = view_pos_from_px(px + ivec2(1, 0), dr);
    vec3 pu = view_pos_from_px(px + ivec2(0, -1), du);
    vec3 pd = view_pos_from_px(px + ivec2(0, 1), dd);

    vec3 diff_l = pc - pl;
    vec3 diff_r = pr - pc;
    vec3 diff_u = pu - pc;
    vec3 diff_d = pc - pd;

    float dz_l = (dl > 0.0) ? abs(diff_l.z) : 1e30;
    float dz_r = (dr > 0.0) ? abs(diff_r.z) : 1e30;
    float dz_u = (du > 0.0) ? abs(diff_u.z) : 1e30;
    float dz_d = (dd > 0.0) ? abs(diff_d.z) : 1e30;

    vec3 dh = (dz_l < dz_r) ? diff_l : diff_r;
    vec3 dv = (dz_u < dz_d) ? diff_u : diff_d;
    vec3 n_raw = cross(dh, dv);
    float n_len2 = dot(n_raw, n_raw);
    vec3 normal = (n_len2 > 1e-18) ? (n_raw * inversesqrt(n_len2)) : view_dir;
    if (dot(normal, view_dir) < 0.0) {
        normal = -normal;
    }

    float ao = 1.0;
    float radius = max(u.params.x, 1e-4);
    float ao_strength = max(u.params.y, 0.0);
    float bias = max(u.params.z, 0.0);
    uint ao_samples = clamp(u.counts.x, 4u, 16u);

    if (ao_strength > 0.0) {
        // Screen pixel footprint of `radius` at `pc` (works for both ortho and perspective).
        vec3 px_ref = project_uv_depth(pc + vec3(radius, 0.0, 0.0));
        vec3 py_ref = project_uv_depth(pc + vec3(0.0, radius, 0.0));
        vec2 c_uv = (vec2(px) + vec2(0.5)) * u.viewport.zw;
        vec2 rad_px = vec2(
            abs(px_ref.x - c_uv.x) * u.viewport.x,
            abs(py_ref.y - c_uv.y) * u.viewport.y
        );
        rad_px = clamp(rad_px, vec2(1.5), u.viewport.xy * 0.25);

        float base_ang = hash_angle(vec2(px));
        float occ = 0.0;
        float inv_samples = 1.0 / float(ao_samples);
        for (uint i = 0u; i < ao_samples; i = i + 1u) {
            float frac = (float(i) + 0.5) * inv_samples;
            float ang = base_ang + float(i) * 2.3999632; // golden angle
            vec2 off = vec2(cos(ang), sin(ang)) * (rad_px * frac);
            ivec2 spx = px + ivec2(round(off));
            if (spx == px) {
                continue;
            }
            float sd = load_depth(spx);
            if (sd <= 0.0) {
                continue;
            }
            vec3 sp = view_pos_from_px(spx, sd);
            vec3 delta = sp - pc;
            float d2 = dot(delta, delta);
            if (d2 <= 1e-8) {
                continue;
            }
            float dist = sqrt(d2);
            if (dist >= radius) {
                continue;
            }
            float nd = dot(normal, delta / dist);
            float range_w = 1.0 - dist / radius;
            occ += max(nd - bias, 0.0) * range_w * range_w;
        }
        ao = clamp(1.0 - occ * inv_samples * ao_strength * 2.0, 0.0, 1.0);
    }

    float contact = 1.0;
    float ray_len = u.sun_dir_view.w;
    float contact_strength = clamp(u.params.w, 0.0, 1.0);
    uint c_steps = min(u.counts.y, 16u);
    if (ray_len > 0.0 && contact_strength > 0.0 && c_steps > 0u) {
        vec3 sun_v = normalize(u.sun_dir_view.xyz);
        if (dot(normal, sun_v) > 0.01) {
            float jitter = hash_angle(vec2(px) + vec2(19.0, 47.0)) * (1.0 / 6.2831853);
            float thickness = max(ray_len * 0.25, radius * 0.5);
            float step_bias = max(bias * radius * 0.25, ray_len * 0.03);
            float hit = 0.0;
            for (uint s = 0u; s < c_steps; s = s + 1u) {
                float t = (float(s) + 0.35 + 0.65 * jitter) / float(c_steps);
                vec3 ray_p = pc + sun_v * (ray_len * t);
                vec3 proj = project_uv_depth(ray_p);
                if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
                    break;
                }
                ivec2 spx = ivec2(proj.xy * u.viewport.xy);
                float sd = load_depth(spx);
                if (sd <= 0.0) {
                    continue;
                }
                vec3 sp = view_pos_from_px(spx, sd);
                // In right-handed view space (-Z forward), closer occluders have larger Z.
                float dz = sp.z - ray_p.z;
                if (dz > step_bias && dz < thickness) {
                    hit = 1.0;
                    break;
                }
            }
            contact = 1.0 - hit * contact_strength;
        }
    }

    float factor = ao * contact;
    o_color = vec4(vec3(factor), 1.0);
}
#endif
