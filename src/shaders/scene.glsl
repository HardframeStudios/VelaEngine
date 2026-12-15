#version 450

#include "lighting.glsl"

layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 clip;
    mat4 shadow;
    vec4 eye;
    vec4 parallel;
    vec4 sun;
    vec4 radiance;
    vec4 sky;
    vec4 ground;
} frame;

layout(set = 0, binding = 1) uniform texture2D shadow_map;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;

// One record per mesh row: three affine rows, base color + metalness, emission + signed roughness.
struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

layout(std430, set = 0, binding = 3) readonly buffer InstancesBuf {
    Instance instances[];
};

vec3 world_pos(vec3 local_p, Instance inst) {
    vec4 p = vec4(local_p, 1.0);
    return vec3(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
}

#ifdef ENTRY_depth
layout(location = 0) in vec3 i_p;
layout(location = 2) in uint i_row;

void main() {
    Instance inst = instances[i_row & 0x03ffffffu];
    gl_Position = frame.shadow * vec4(world_pos(i_p, inst), 1.0);
}
#endif

#ifdef ENTRY_vertex
layout(location = 0) in vec3 i_p;
layout(location = 1) in vec3 i_n;
layout(location = 2) in uint i_row;

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out vec4 v_base;
layout(location = 3) flat out vec4 v_glow;
layout(location = 4) flat out uint v_draw;

void main() {
    Instance inst = instances[i_row & 0x03ffffffu];
    vec3 p = world_pos(i_p, inst);
    // Rows of the cofactor matrix; the sign also handles reflected transforms.
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, i_n), dot(y, i_n), dot(z, i_n))) * sign(dot(x, inst.a.xyz));
    gl_Position = frame.clip * vec4(p, 1.0);
    v_p = p;
    v_n = n;
    v_base = inst.base;
    v_glow = inst.glow;
    v_draw = i_row;
}
#endif

#ifdef ENTRY_fragment
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) flat in uint v_draw;

layout(location = 0) out vec4 o_color;

float visibility(vec3 p, vec3 n, float nl) {
    // radiance.w enables shadows; sky.w stores world shadow texel scale per light clip w.
    if (frame.radiance.w == 0.0) {
        return 1.0;
    }
    vec3 l = frame.sun.xyz;
    vec3 perp = n - l * dot(n, l);
    float perp_len = length(perp);
    vec3 n_perp = (perp_len > 1e-4) ? (perp / max(perp_len, 1e-5)) : n;
    vec4 q0 = frame.shadow * vec4(p, 1.0);
    float texel_world = frame.sky.w * max(abs(q0.w), 1e-5);
    float offset = max(0.0002, texel_world * 1.35) * sqrt(max(1.0 - nl * nl, 0.0));
    vec4 q = frame.shadow * vec4(p + n_perp * offset, 1.0);
    vec3 ndc = q.xyz / q.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    vec2 uv = ndc.xy * vec2(0.5, -0.5) + 0.5;
    return texture(
        sampler2DShadow(shadow_map, shadow_sampler),
        vec3(uv, min(ndc.z + frame.sun.w * 0.5, 1.0))
    );
}

void main() {
    float metal = max(v_base.w, 0.0);
    // The sign carries the contact-shadow flag of the instance table.
    float rough = abs(v_glow.w);
    vec3 v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    vec3 front = normalize(v_n);
    vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p));
    // Same complementary ranks as the lighting visibility prepass.
    uint split = (v_draw >> 26u) & 31u;
    if (split != 0u) {
        vec2 p = gl_FragCoord.xy + vec2(5.588238 * float(v_draw & 255u));
        float rank = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
        if ((rank * 32.0 < float(split)) != ((v_draw >> 31u) != 0u)) {
            discard;
        }
    }
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    bool flip = (dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
    vec3 n = flip ? -front : front;
    vec3 l = frame.sun.xyz;
    vec3 h = normalize(v + l);
    float nl = max(dot(n, l), 0.0);
    float nv = max(dot(n, v), 0.001);
    float nh = max(dot(n, h), 0.0);
    float a2 = rough * rough * rough * rough;
    float denom = nh * nh * (a2 - 1.0) + 1.0;
    float d = a2 / (3.14159265 * denom * denom);
    float smith = 0.5 / max(
        nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2),
        0.00001
    );
    vec3 f0 = mix(vec3(0.04), v_base.rgb, metal);
    vec3 f = mix(f0, vec3(1.0), pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0));
    vec3 albedo = v_base.rgb * (1.0 - metal);
    vec3 diffuse = albedo * (vec3(1.0) - f);
    vec3 direct = (diffuse / 3.14159265 + f * d * smith) * frame.radiance.rgb * nl * visibility(v_p, n, nl);
    vec2 ab = env_brdf_approx(nv, rough);
    vec3 f_env = clamp(f0 * ab.x + vec3(ab.y), vec3(0.0), vec3(1.0));
    vec3 r_dir = reflect(-v, n);
    vec3 hemi_diff = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 hemi_spec = mix(frame.ground.rgb, frame.sky.rgb, r_dir.y * 0.5 + 0.5);
    vec3 ambient = hemi_diff * albedo * (vec3(1.0) - f_env) + hemi_spec * f_env;
    o_color = vec4(tonemap(v_glow.rgb + ambient + direct), 1.0);
}
#endif
