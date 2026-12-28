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
    uint row = i_row & 0x03ffffffu;
    Instance inst = instances[row];
    gl_Position = frame.shadow * vec4(world_pos(i_p, inst), 1.0);
}
#endif

#ifdef ENTRY_vertex
#ifdef ATMOSPHERE
layout(location = 3) in vec2 i_uv;
layout(location = 6) out vec2 v_uv;
layout(location = 7) flat out uint v_map;
layout(std430, set = 1, binding = 2) readonly buffer MapsBuf { uint map_ids[]; };
#endif
layout(location = 0) in vec3 i_p;
layout(location = 1) in vec3 i_n;
layout(location = 2) in uint i_row;

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out vec4 v_base;
layout(location = 3) flat out vec4 v_glow;
layout(location = 4) flat out uint v_draw;
layout(location = 5) out vec3 v_local_p;

void main() {
    uint row = i_row & 0x03ffffffu;
    Instance inst = instances[row];
    vec3 p = world_pos(i_p, inst);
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
    v_local_p = i_p;
#ifdef ATMOSPHERE
    v_uv = i_uv;
    v_map = map_ids[row];
#endif
}
#endif

#ifdef ENTRY_fragment
#ifdef ATMOSPHERE
layout(location = 6) in vec2 v_uv;
layout(location = 7) flat in uint v_map;
layout(set = 1, binding = 0) uniform texture2DArray base_maps;
layout(set = 1, binding = 1) uniform sampler base_sampler;

// Jittered stellar nuclei with a broader diffraction halo for the brightest stars.
float stars(vec2 uv) {
    vec2 cell = floor(uv);
    vec3 h = fract(vec3(cell.xyx) * vec3(0.1031, 0.1030, 0.0973));
    h += dot(h, h.yzx + 33.33);
    vec3 seed = fract((h.xxy + h.yzz) * h.zyx);
    vec2 d = fract(uv) - 0.15 - seed.xy * 0.7;
    float r2 = dot(d,d);
    return smoothstep(0.86, 1.0, seed.z) * (exp(-r2*490.0) + 0.055*exp(-r2*42.0));
}
#endif
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) flat in uint v_draw;
layout(location = 5) in vec3 v_local_p;

layout(location = 0) out vec4 o_color;

float visibility(vec3 p, vec3 n, float nl) {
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
    uint split = (v_draw >> 26u) & 31u;
    if (split != 0u) {
        vec2 px = gl_FragCoord.xy + vec2(5.588238 * float(v_draw & 255u));
        float rank = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
        if ((rank * 32.0 < float(split)) != ((v_draw >> 31u) != 0u)) {
            discard;
        }
    }

    vec3 v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    vec3 front = normalize(v_n);
    vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p));
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    bool flip = (dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
    vec3 n = flip ? -front : front;

    uint row = v_draw & 0x03ffffffu;
    float time = frame.eye.w;
    vec3 l = frame.sun.xyz;
    float limb = 1.0 - clamp(dot(n,v),0.0,1.0);
    float day = smoothstep(-0.28,0.5,dot(n,l));
    vec3 haze = vec3(0.14,0.54,1.0) * (limb*limb*limb * (0.08+day*0.72));
    vec3 emissive = row == 1u ? haze : v_glow.rgb;
    float rough = clamp(mod(abs(v_glow.w), 2.0), 0.08, 1.0);
    float metal = v_base.w;
    float radius = length(v_local_p);
    float grooves = 0.72 + 0.17*cos(radius*147.0) + 0.11*sin(radius*331.0);
    vec3 base_rgb = v_base.rgb;
#ifdef ATMOSPHERE
    vec2 uv = v_uv;
    if (row == 1u) {
        // Differential rotation: nearby latitudes advect at different rates.
        uv.x += 0.007*sin(uv.y*47.0 + time*0.42) + 0.003*cos(uv.y*97.0-time*0.55);
    } else if (row == 0u) {
        uv *= 2.0 / 3.0;
    } else if (radius > 2.4) {
        uv = vec2(radius*0.68,0.31);
    }
    vec3 texel = texture(sampler2DArray(base_maps,base_sampler),vec3(uv,float(max(v_map,1u)-1u))).rgb;
    if (row == 0u) {
        vec3 ray = -v;
        float belt = ray.y + ray.x*0.38 + 0.27 + (texel.r-0.5)*0.32;
        float dust = exp(-belt*belt*23.0)*pow(max(texel.g,0.0),3.0);
        vec3 tint = mix(vec3(0.042,0.23,0.39),vec3(0.38,0.115,0.16),smoothstep(0.3,0.72,texel.b));
        vec3 space = vec3(0.003,0.006,0.017) + dust*tint;
        vec2 field = v_uv*64.0;
        space += vec3(0.65,0.81,1.0)*stars(field) + vec3(1.0,0.78,0.53)*stars(field*0.5)*0.45;
        // Closest approach of the sight line to the atmosphere, in world units.
        vec3 tangent = frame.eye.xyz - ray*dot(ray,frame.eye.xyz);
        float altitude = max(length(tangent)-2.06,0.0);
        float sunward = max(dot(tangent,l)*0.48,0.0);
        space += vec3(0.12,0.5,1.0)*(0.055+sunward)*(exp(-altitude*36.0)+0.12*exp(-altitude*4.0));
        o_color = vec4(tonemap(space),1.0);
        return;
    }
    if (row == 1u) {
        base_rgb = texel;
    } else if (radius > 2.4) {
        // Fade subpixel grooves on the far, foreshortened side of the disc.
        float detail = 1.0 - smoothstep(0.009,0.04,fwidth(radius));
        base_rgb *= mix(0.72,grooves,detail) * (0.25+texel*1.15);
        // A little transmitted light on the underside of the ice sheet.
        emissive = base_rgb * 0.045;
    } else {
        base_rgb *= texel*texel;
    }
#else
    float jet = v_local_p.y*15.0 + sin(v_local_p.x*4.0 + time*0.6)*0.7;
    float band = 0.5 + 0.36*sin(jet) + 0.14*cos(jet*3.7);
    if (row == 1u) {
        base_rgb = mix(vec3(0.018,0.16,0.29), v_base.rgb, band);
    } else if (row == 0u) {
        float belt = v.y + v.x*0.38 - 0.27;
        emissive = vec3(0.003,0.006,0.017) + vec3(0.01,0.022,0.045)*exp(-belt*belt*18.0);
    } else if (radius > 2.4) {
        base_rgb *= grooves;
    }
#endif
    vec3 h = normalize(v + l);
    float nl = max(dot(n, l), 0.0);
    float nv = max(dot(n, v), 0.001);
    float nh = max(dot(n, h), 0.0);
    float a2 = rough * rough * rough * rough;
    float denom = nh * nh * (a2 - 1.0) + 1.0;
    float d = a2 / (3.1415927 * denom * denom);
    float smith = 0.5 / max(
        nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2),
        0.00001
    );
    vec3 f0 = mix(vec3(0.04), base_rgb, metal);
    vec3 f = mix(f0, vec3(1.0), pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0));
    vec3 albedo = base_rgb * (1.0 - metal);
    vec3 diffuse = albedo * (vec3(1.0) - f);
    vec3 direct = (diffuse / 3.1415927 + f * (d * smith)) * frame.radiance.rgb * (nl * visibility(v_p, n, nl));
    vec2 ab = karis_approx(nv, rough);
    vec3 f_env = clamp(f0 * ab.x + vec3(ab.y), vec3(0.0), vec3(1.0));
    vec3 r_dir = reflect(-v, n);
    vec3 hemi_diff = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 hemi_spec = mix(frame.ground.rgb, frame.sky.rgb, r_dir.y * 0.5 + 0.5);
    vec3 ambient = hemi_diff * albedo * (vec3(1.0) - f_env) + hemi_spec * f_env;
    o_color = vec4(tonemap(emissive + ambient + direct), 1.0);
}
#endif
