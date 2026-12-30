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

#if (defined(ENTRY_vertex) && defined(VELA_TEXTURES)) || (defined(ENTRY_depth) && defined(VELA_PBR))
layout(location = 3) in vec2 i_uv;
layout(location = 5) out vec2 v_uv;
layout(location = 6) flat out uint v_map;
layout(std430, set = 1, binding = 2) readonly buffer MapsBuf {
    uint map_ids[];
};
#if defined(VELA_TEXTURES) && defined(VELA_UV_PHASE)
layout(constant_id = 101) const bool INSTANCE_UV_PHASE = false;
layout(std430, set = 1, binding = 21) readonly buffer UvPhasesBuf {
    uint uv_phases[];
};
#endif
#endif

#ifdef ENTRY_depth
layout(location = 0) in vec3 i_p;
layout(location = 2) in uint i_row;

void main() {
    uint row_idx = i_row & 0x03ffffffu;
    Instance inst = instances[row_idx];
    gl_Position = frame.shadow * vec4(world_pos(i_p, inst), 1.0);
#ifdef VELA_PBR
#ifdef VELA_UV_PHASE
    v_uv = INSTANCE_UV_PHASE ? (i_uv + unpackUnorm2x16(uv_phases[row_idx])) : i_uv;
#else
    v_uv = i_uv;
#endif
    v_map = map_ids[row_idx];
#endif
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
#ifdef VELA_VERTEX_COLORS
layout(location = 4) in vec4 i_color;
layout(location = 7) out vec4 v_color;
#endif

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
#ifdef VELA_VERTEX_COLORS
    // Decode before interpolation. Alpha is already linear.
    vec3 c = i_color.rgb;
    vec3 linear_rgb = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
    v_color = vec4(linear_rgb, i_color.a);
#endif
#ifdef VELA_TEXTURES
    uint row_idx = i_row & 0x03ffffffu;
#if defined(VELA_TEXTURES) && defined(VELA_UV_PHASE)
    v_uv = INSTANCE_UV_PHASE ? (i_uv + unpackUnorm2x16(uv_phases[row_idx])) : i_uv;
#else
    v_uv = i_uv;
#endif
    v_map = map_ids[row_idx];
#endif
}
#endif

#ifdef ENTRY_fragment
#if defined(VELA_PBR) && defined(VELA_FORWARD_GLASS)
layout(constant_id = 102) const bool FORWARD_GLASS = false;
#endif
#if defined(VELA_PBR) && defined(VELA_FORWARD_TRANSMITTANCE)
layout(std140, set = 2, binding = 0) uniform SunTransmittanceParams {
    vec4 origin_max_t;  // xyz = plane corner (uv = 0,0), w = max ray distance (0 = unlimited)
    vec4 u_dual_gain;   // xyz = dual U axis, w = strength (0..1)
    vec4 v_dual_pad;    // xyz = dual V axis, w = unused
    vec4 normal_d;      // xyz = unit plane normal, w = dot(origin, normal)
    vec4 outside_rgb;   // rgb = outside transmittance (default 1,1,1), w = unused
} sun_trans;
layout(set = 2, binding = 1) uniform texture2D sun_trans_map;
layout(set = 2, binding = 2) uniform sampler sun_trans_sampler;

vec3 sun_transmittance_project(vec3 p, vec3 n, vec3 l, float vis) {
    if (vis <= 0.0 || sun_trans.u_dual_gain.w <= 0.0) {
        return vec3(1.0);
    }
    float denom = dot(l, sun_trans.normal_d.xyz);
    if (abs(denom) <= 1.0e-5) {
        return sun_trans.outside_rgb.rgb;
    }
    float t = (sun_trans.normal_d.w - dot(p, sun_trans.normal_d.xyz)) / denom;
    if (t <= 1.0e-4 || (sun_trans.origin_max_t.w > 0.0 && t > sun_trans.origin_max_t.w)) {
        return vec3(1.0);
    }
    vec3 hit = p + l * t - sun_trans.origin_max_t.xyz;
    vec2 uv = vec2(dot(hit, sun_trans.u_dual_gain.xyz), dot(hit, sun_trans.v_dual_pad.xyz));
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return sun_trans.outside_rgb.rgb;
    }
    vec3 tint = textureLod(sampler2D(sun_trans_map, sun_trans_sampler), uv, 0.0).rgb;
    return mix(vec3(1.0), tint, sun_trans.u_dual_gain.w);
}
#endif
#if defined(VELA_PBR) && defined(VELA_FORWARD_HOOK)
struct ForwardSurface {
    vec3 position;
    vec3 normal;
    vec3 view_dir;
    vec2 uv;
    uint material_id;
    uint draw_row;
    vec3 base_color;
    float roughness;
    float metallic;
    float ao;
    vec3 emission;
    float opacity;
};
VELA_FORWARD_HOOK_SOURCE
#endif
#if defined(VELA_TEXTURES) && !defined(VELA_PBR)
layout(location = 5) in vec2 v_uv;
layout(location = 6) flat in uint v_map;
layout(set = 1, binding = 0) uniform texture2DArray base_maps;
layout(set = 1, binding = 1) uniform sampler base_sampler;
#endif
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) flat in uint v_draw;
#ifdef VELA_VERTEX_COLORS
layout(location = 7) in vec4 v_color;
#endif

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
        vec3(uv, min(ndc.z + frame.sun.w * 0.5 / q.w, 1.0))
    );
}

void main() {
    vec3 base_color = v_base.rgb;
#ifdef VELA_VERTEX_COLORS
    base_color *= v_color.rgb;
#endif
#if defined(VELA_TEXTURES) && !defined(VELA_PBR)
    // Sample before the LOD discard so derivatives are defined across the quad.
    vec3 uvw = vec3(v_uv, float(max(v_map, 1u) - 1u));
    vec3 texel = texture(sampler2DArray(base_maps, base_sampler), uvw).rgb;
    base_color *= (v_map == 0u) ? vec3(1.0) : texel;
#endif
    float metal = max(v_base.w, 0.0);
    // The sign and the whole twos belong to the lighting pipeline, see `Instance::roughness`.
    float rough = clamp(mod(abs(v_glow.w), 2.0), 0.08, 1.0);
    vec3 v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    vec3 front = normalize(v_n);
#ifdef VELA_PBR
    vec3 px = dFdx(v_p);
    vec3 py = dFdy(v_p);
    vec3 raw_ng = cross(px, py);
    vec3 emission = v_glow.rgb;
    float ao = 1.0;
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    SurfaceMaps mat = materials[v_map];
#ifdef VELA_PARALLAX
    vec2 pbr_uv = parallax_uv(mat, v_uv, front, v, px, py, dx, dy);
#else
    vec2 pbr_uv = v_uv;
#endif
    uint wrap = mat_wrap(mat);
    vec4 color = base_sample_uv(mat.layers.x, wrap, pbr_uv, dx, dy);
    float cover = coverage_alpha(mat, color.a);
    float opacity = 1.0;
    if ((mat.layers.x >> 30u) == 3u) {
        // Glass: its opacity does not dim what it reflects, the alpha of the map does.
        cover = color.a;
        opacity = mat.factors.z;
    }
    base_color *= color.rgb;
#else
    vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p));
#endif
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
#ifdef VELA_PBR
    front = mapped_normal_uv(mat, pbr_uv, front, px, py, dx, dy);
    uint orm_layer = mat_orm(mat);
    uint emissive_layer = mat_emissive(mat);
    if (orm_layer != 0u) {
        vec3 orm = orm_sample_uv(orm_layer, wrap, pbr_uv, dx, dy);
        ao = mix(1.0, orm.r, mat.factors.y);
        rough = clamp(rough * orm.g, 0.08, 1.0);
        metal = clamp(metal * orm.b, 0.0, 1.0);
    }
    if (emissive_layer != 0u) {
        emission *= emissive_sample_uv(emissive_layer, wrap, pbr_uv, dx, dy);
    }
#endif
    vec3 n = flip ? -front : front;
#if defined(VELA_PBR) && defined(VELA_FORWARD_HOOK)
    ForwardSurface hook_s = ForwardSurface(
        v_p, n, v, pbr_uv, v_map, v_draw, base_color, rough, metal, ao, emission, opacity
    );
    app_forward_surface(hook_s);
    n = normalize(hook_s.normal);
    base_color = hook_s.base_color;
    rough = clamp(hook_s.roughness, 0.04, 1.0);
    metal = clamp(hook_s.metallic, 0.0, 1.0);
    ao = hook_s.ao;
    emission = hook_s.emission;
    opacity = hook_s.opacity;
    hook_s.normal = n;
    hook_s.roughness = rough;
    hook_s.metallic = metal;
#endif
    vec3 l = frame.sun.xyz;
    vec3 h = normalize(v + l);
    float nl = max(dot(n, l), 0.0);
    float nv = max(dot(n, v), 0.001);
    float nh = clamp(dot(n, h), 0.0, 1.0);
    float a2 = rough * rough * rough * rough;
    float denom = (1.0 - nh * nh) + nh * nh * a2;
    float d = a2 / (3.14159265 * denom * denom);
    float smith = 0.5 / max(
        nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2),
        0.00001
    );
    vec3 f0 = mix(vec3(0.04), base_color, metal);
    vec3 f = mix(f0, vec3(1.0), pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0));
    vec3 albedo = base_color * (1.0 - metal);
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);
    float vis = visibility(v_p, n, nl);
    vec3 light_irrad = frame.radiance.rgb * nl * vis;
#if defined(VELA_PBR) && defined(VELA_FORWARD_TRANSMITTANCE)
    light_irrad *= sun_transmittance_project(v_p, n, l, vis);
#elif defined(VELA_PBR) && defined(VELA_FORWARD_HOOK)
    light_irrad *= app_sun_transmittance(v_p, n, l, vis);
#endif
    vec3 direct_diff = (energy.diffuse / 3.14159265) * light_irrad;
    vec3 direct_spec = (f * energy.gain * d * smith) * light_irrad;
    vec3 direct = direct_diff + direct_spec;
    vec3 r_dir = reflect(-v, n);
    vec3 hemi_diff = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 hemi_spec = mix(frame.ground.rgb, frame.sky.rgb, specular_sky_weight(n.y, r_dir.y, rough));
    vec3 ambient_diff = hemi_diff * energy.diffuse;
    vec3 ambient_spec = hemi_spec * energy.specular;
    vec3 ambient = ambient_diff + ambient_spec;
#if defined(VELA_PBR) && defined(VELA_FORWARD_HOOK)
#ifdef VELA_FORWARD_GLASS
    if (!FORWARD_GLASS || (mat.layers.x >> 30u) != 3u)
#endif
    {
        app_forward_lighting(hook_s, albedo, f0, energy, direct, ambient);
    }
#endif
#if defined(VELA_PBR) && defined(VELA_FORWARD_GLASS)
    if (FORWARD_GLASS) {
        uint mode = mat.layers.x >> 30u;
        if (mode == 3u) {
            float body_opacity = mat.factors.z;
            float kept = 1.0 - metal;
            float mirrored = kept * dot(energy.specular, vec3(1.0 / 3.0));
            float glass_alpha = clamp(mix(mirrored, 1.0, body_opacity), 0.0, 1.0);
            float spec_scale = mix(body_opacity, 1.0, kept);
#ifdef VELA_FORWARD_HOOK
            // The hook sees the actual light contributions, including retained reflections.
            direct = direct_diff * body_opacity + direct_spec * spec_scale;
            ambient = ambient_diff * body_opacity + ambient_spec * spec_scale;
            app_forward_lighting(hook_s, albedo, f0, energy, direct, ambient);
            vec3 glass_rad = emission * body_opacity + ambient * ao + direct;
#else
            vec3 glass_rad = (emission + ambient_diff * ao + direct_diff) * body_opacity
                + (ambient_spec * ao + direct_spec) * spec_scale;
#endif
            vec3 trans = mat_glass_transmission(mat);
            if (dot(trans, trans) > 0.0) {
                float nl_back = max(dot(-n, l), 0.0);
                if (nl_back > 0.0) {
                    float back_vis = visibility(v_p, -n, nl_back);
                    vec3 back_irrad = frame.radiance.rgb * nl_back * back_vis;
#ifdef VELA_FORWARD_TRANSMITTANCE
                    back_irrad *= sun_transmittance_project(v_p, -n, l, back_vis);
#elif defined(VELA_FORWARD_HOOK)
                    back_irrad *= app_sun_transmittance(v_p, -n, l, back_vis);
#endif
                    glass_rad += (trans * albedo / 3.14159265) * back_irrad;
                }
            }
            o_color = vec4(tonemap(glass_rad) * color.a, color.a * glass_alpha);
        } else {
            o_color = vec4(tonemap(emission + ambient * ao + direct) * opacity, opacity);
        }
    } else {
        o_color = vec4(tonemap(emission + ambient * ao + direct), opacity);
    }
#elif defined(VELA_PBR)
    o_color = vec4(tonemap(emission + ambient * ao + direct), opacity);
#else
    o_color = vec4(tonemap(v_glow.rgb + ambient + direct), 1.0);
#endif
}
#endif
