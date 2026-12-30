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

#ifdef VELA_FORWARD_SURFACE_HOOK
struct ForwardSurface {
    uint material_id;
    vec3 world_pos;
    vec3 normal;
    vec3 geom_normal;
    vec2 uv;
    vec3 base_color;
    float roughness;
    float metallic;
    float ao;
    vec3 emission;
    float opacity;
};
#endif

#if defined(VELA_FORWARD_SURFACE_HOOK) || defined(VELA_FORWARD_TRANSMITTANCE_HOOK)
VELA_FORWARD_HOOK_SOURCE
#endif

void main() {
    vec3 base_color = v_base.rgb;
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
    float opacity = coverage_alpha(mat, color.a);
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
#if defined(VELA_PBR) && defined(VELA_FORWARD_SURFACE_HOOK)
    {
        ForwardSurface fs_in;
        fs_in.material_id = (v_map > 0u) ? (v_map - 1u) : 0xffffffffu;
        fs_in.world_pos = v_p;
        fs_in.normal = n;
        fs_in.geom_normal = (dot(ng, ng) > 1e-20) ? normalize(ng) : n;
        fs_in.uv = pbr_uv;
        fs_in.base_color = base_color;
        fs_in.roughness = rough;
        fs_in.metallic = metal;
        fs_in.ao = ao;
        fs_in.emission = emission;
        fs_in.opacity = opacity;
        app_forward_surface(fs_in);
        float n_len2 = dot(fs_in.normal, fs_in.normal);
        n = (n_len2 > 1e-12) ? (fs_in.normal * inversesqrt(n_len2)) : n;
        base_color = max(fs_in.base_color, vec3(0.0));
        rough = clamp(fs_in.roughness, 0.08, 1.0);
        metal = clamp(fs_in.metallic, 0.0, 1.0);
        ao = clamp(fs_in.ao, 0.0, 1.0);
        emission = max(fs_in.emission, vec3(0.0));
        opacity = clamp(fs_in.opacity, 0.0, 1.0);
    }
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
    float scalar_vis = visibility(v_p, n, nl);
    vec3 light_vis = vec3(scalar_vis);
#if defined(VELA_PBR) && defined(VELA_FORWARD_TRANSMITTANCE_HOOK)
    light_vis *= max(app_directional_transmittance(v_p, n, l, scalar_vis), vec3(0.0));
#endif
    vec3 light_irrad = frame.radiance.rgb * nl * light_vis;
    vec3 direct_diff = (energy.diffuse / 3.14159265) * light_irrad;
    vec3 direct_spec = (f * energy.gain * d * smith) * light_irrad;
    vec3 direct = direct_diff + direct_spec;
    vec3 r_dir = reflect(-v, n);
    vec3 hemi_diff = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 hemi_spec = mix(frame.ground.rgb, frame.sky.rgb, specular_sky_weight(n.y, r_dir.y, rough));
    vec3 ambient_diff = hemi_diff * energy.diffuse;
    vec3 ambient_spec = hemi_spec * energy.specular;
    vec3 ambient = ambient_diff + ambient_spec;
#if defined(VELA_PBR) && defined(VELA_FORWARD_GLASS)
    // Keep back-face shadow sampling in uniform control flow (override constant `FORWARD_GLASS`).
    float nl_back = max(dot(-n, l), 0.0);
    float vis_back = 1.0;
    if (FORWARD_GLASS) {
        vis_back = visibility(v_p, -n, nl_back);
    }
    if (FORWARD_GLASS) {
        uint mode = mat.layers.x >> 30u;
        if (mode == 3u) {
            float body_opacity = mat.factors.z;
            float kept = 1.0 - metal;
            float mirrored = kept * dot(energy.specular, vec3(1.0 / 3.0));
            float glass_alpha = clamp(mix(mirrored, 1.0, body_opacity), 0.0, 1.0);
            float spec_scale = mix(body_opacity, 1.0, kept);
            vec3 back_trans = mat_diffuse_transmission(mat);
            vec3 trans_rad = vec3(0.0);
            if (max(back_trans.r, max(back_trans.g, back_trans.b)) > 0.0) {
                vec3 back_vis = vec3(vis_back);
#ifdef VELA_FORWARD_TRANSMITTANCE_HOOK
                back_vis *= max(app_directional_transmittance(v_p, -n, l, vis_back), vec3(0.0));
#endif
                vec3 trans_direct = (albedo * back_trans / 3.14159265)
                    * (frame.radiance.rgb * nl_back * back_vis);
                vec3 back_hemi = mix(frame.ground.rgb, frame.sky.rgb, (-n.y) * 0.5 + 0.5);
                vec3 trans_ambient = back_hemi * albedo * back_trans * 0.35;
                trans_rad = (trans_direct + trans_ambient * ao) * kept;
            }
            vec3 glass_rad = (emission + ambient_diff * ao + direct_diff) * body_opacity
                + trans_rad
                + (ambient_spec * ao + direct_spec) * spec_scale;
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
