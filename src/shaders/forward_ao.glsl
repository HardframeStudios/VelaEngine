#version 450

#ifdef ENTRY_vs
void main() {
    vec2 p = vec2(float((gl_VertexIndex & 1) << 2) - 1.0, float((gl_VertexIndex & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
#endif

#ifdef ENTRY_fs
layout(std140, set = 0, binding = 0) uniform ForwardAoUniform {
    mat4 inv_proj;
    // x = inv_width, y = inv_height, z = px_per_world_unit (ortho) or focal_px (perspective), w = is_ortho (1 or 0)
    vec4 proj_info;
    // x = radius, y = strength, z = normal_bias, w = contact_distance
    vec4 params;
    // x = width, y = height, z = directions, w = steps
    uvec4 counts;
} ao_u;

layout(set = 0, binding = 1) uniform texture2D depth_tex;
layout(location = 0) out vec4 o_color;

vec3 reconstruct_view_pos(ivec2 px, float depth) {
    vec2 uv = (vec2(px) + 0.5) * ao_u.proj_info.xy;
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    if (ao_u.proj_info.w > 0.5) {
        return vec3(
            ao_u.inv_proj[0][0] * ndc.x + ao_u.inv_proj[3][0],
            ao_u.inv_proj[1][1] * ndc.y + ao_u.inv_proj[3][1],
            ao_u.inv_proj[2][2] * depth + ao_u.inv_proj[3][2]
        );
    }
    vec4 clip = ao_u.inv_proj * vec4(ndc, depth, 1.0);
    return clip.xyz / max(clip.w, 1.0e-6);
}

float load_depth(ivec2 px, ivec2 max_px) {
    return texelFetch(depth_tex, clamp(px, ivec2(0), max_px), 0).r;
}

void main() {
    ivec2 max_px = ivec2(ao_u.counts.xy) - ivec2(1);
    ivec2 px = clamp(ivec2(gl_FragCoord.xy), ivec2(0), max_px);
    float d0 = load_depth(px, max_px);
    if (d0 <= 1.0e-6 || ao_u.params.y <= 0.0 || ao_u.params.x <= 0.0) {
        o_color = vec4(1.0);
        return;
    }

    vec3 p0 = reconstruct_view_pos(px, d0);

    // Reconstruct surface normal from the two nearest depth neighbors (discontinuity-preserving).
    float dL = load_depth(px + ivec2(-1, 0), max_px);
    float dR = load_depth(px + ivec2(1, 0), max_px);
    float dU = load_depth(px + ivec2(0, -1), max_px);
    float dD = load_depth(px + ivec2(0, 1), max_px);

    vec3 dx = (abs(dR - d0) <= abs(dL - d0))
        ? (reconstruct_view_pos(px + ivec2(1, 0), dR) - p0)
        : (p0 - reconstruct_view_pos(px + ivec2(-1, 0), dL));
    vec3 dy = (abs(dD - d0) <= abs(dU - d0))
        ? (p0 - reconstruct_view_pos(px + ivec2(0, 1), dD))
        : (reconstruct_view_pos(px + ivec2(0, -1), dU) - p0);

    vec3 n_raw = cross(dx, dy);
    float n_len2 = dot(n_raw, n_raw);
    vec3 n = (n_len2 > 1.0e-12) ? (n_raw * inversesqrt(n_len2)) : vec3(0.0, 0.0, 1.0);
    vec3 view_dir = (ao_u.proj_info.w > 0.5) ? vec3(0.0, 0.0, 1.0) : normalize(-p0);
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    float radius = ao_u.params.x;
    float bias = ao_u.params.z;
    float inv_contact = 1.0 / max(ao_u.params.w, 1.0e-4);

    float radius_px = (ao_u.proj_info.w > 0.5)
        ? (radius * ao_u.proj_info.z)
        : (radius * ao_u.proj_info.z / max(-p0.z, 0.1));
    radius_px = clamp(radius_px, 2.0, 48.0);

    float ign = fract(52.9829189 * fract(0.06711056 * float(px.x) + 0.00583715 * float(px.y)));
    float base_angle = ign * 6.2831853;

    uint dirs = clamp(ao_u.counts.z, 2u, 12u);
    uint steps = clamp(ao_u.counts.w, 1u, 4u);
    float step_angle = 6.2831853 / float(dirs);
    float inv_steps = 1.0 / float(steps);
    vec3 origin = p0 + n * bias;

    float occ = 0.0;
    for (uint di = 0u; di < dirs; di++) {
        float ang = base_angle + float(di) * step_angle;
        vec2 dir = vec2(cos(ang), sin(ang));
        float max_h = 0.0;
        for (uint si = 0u; si < steps; si++) {
            float frac = (float(si) + 0.5) * inv_steps;
            ivec2 spx = px + ivec2(round(dir * (radius_px * frac)));
            if (spx == px || spx.x < 0 || spx.y < 0 || spx.x > max_px.x || spx.y > max_px.y) {
                continue;
            }
            float sd = load_depth(spx, max_px);
            if (sd <= 1.0e-6) {
                continue;
            }
            vec3 sp = reconstruct_view_pos(spx, sd);
            vec3 delta = sp - origin;
            float dist2 = dot(delta, delta);
            if (dist2 <= 1.0e-10) {
                continue;
            }
            float dist = sqrt(dist2);
            float nd = dot(delta, n) / dist;
            if (nd > 0.02) {
                float t = clamp(dist * inv_contact, 0.0, 1.0);
                float atten = 1.0 - t * t;
                max_h = max(max_h, (nd - 0.02) * atten);
            }
        }
        occ += max_h;
    }

    float ao = clamp(1.0 - ao_u.params.y * (occ / float(dirs)), 0.0, 1.0);
    o_color = vec4(ao, ao, ao, 1.0);
}
#endif
