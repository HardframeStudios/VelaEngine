#version 450
// LightingPipeline-integrated linear-HDR deferred projected OBB decals (`decals` feature).
// Draws unit-cube back faces with reverse-Z LessEqual depth testing so camera-inside-OBB
// never clips, reconstructs world position from `scene_depth` and world normal from `vis_tex`,
// evaluates full Group 0 clustered/area/local lights + CSM + IBL + STAGE_HEIGHT_FOG + optional
// extra spotlight, supports optional albedo/alpha textures or procedural wet splatter masks,
// and writes via `ColorWrites::COLOR` so `hdr_view` alpha stays intact for `mip-blur`.
#include "lit_group0.glsl"

layout(std140, set = 1, binding = 0) uniform DecalsHdrUniform {
    vec4 params;         // x = has_albedo_tex (>0.5), y = global_wet_spec, z = angle_fade_width, w = unused
    vec4 extra_spot_pos; // pos.xyz, inv_range (<=0 disables)
    vec4 extra_spot_dir; // dir.xyz, cos_outer
    vec4 extra_spot_col; // rgb, cos_inner
} decals_u;

struct DecalInstance {
    mat4 model;
    mat4 inv_model;
    vec4 color_alpha; // linear rgb + opacity
    vec4 uv_rect;     // u0, v0, u_scale, v_scale
    vec4 material;    // x = roughness, y = wet_spec_boost, z = min_normal_cos, w = depth_edge_fade
};

layout(std430, set = 1, binding = 1) readonly buffer DecalsBuf {
    DecalInstance decals[];
};

#ifdef ENTRY_decals_hdr_vs
layout(location = 0) flat out uint v_inst;

// Unit cube [-0.5, 0.5]^3 back/front triangles (36 verts, CCW outward normals).
vec3 cube_vertex(uint vid) {
    const vec3 C[8] = vec3[8](
        vec3(-0.5, -0.5, -0.5), vec3( 0.5, -0.5, -0.5),
        vec3( 0.5,  0.5, -0.5), vec3(-0.5,  0.5, -0.5),
        vec3(-0.5, -0.5,  0.5), vec3( 0.5, -0.5,  0.5),
        vec3( 0.5,  0.5,  0.5), vec3(-0.5,  0.5,  0.5)
    );
    const uint IDX[36] = uint[36](
        0u, 2u, 1u, 0u, 3u, 2u, // -Z
        4u, 5u, 6u, 4u, 6u, 7u, // +Z
        0u, 1u, 5u, 0u, 5u, 4u, // -Y
        3u, 7u, 6u, 3u, 6u, 2u, // +Y
        0u, 4u, 7u, 0u, 7u, 3u, // -X
        1u, 2u, 6u, 1u, 6u, 5u  // +X
    );
    return C[IDX[vid]];
}

void main() {
    uint inst = uint(gl_InstanceIndex);
    v_inst = inst;
    vec3 local = cube_vertex(uint(gl_VertexIndex));
    vec4 world = decals[inst].model * vec4(local, 1.0);
    gl_Position = frame.clip * world;
}
#endif

#ifdef ENTRY_decals_hdr_fs
layout(set = 1, binding = 2) uniform texture2D scene_depth;
layout(set = 1, binding = 3) uniform utexture2D vis_tex;
layout(set = 1, binding = 4) uniform texture2D albedo_tex;
layout(set = 1, binding = 5) uniform sampler decal_sampler;

layout(location = 0) flat in uint v_inst;
layout(location = 0) out vec4 o_color;

vec3 reconstruct_world(vec2 uv, float z_ndc) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 h = frame.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
    return frame.eye.xyz + h.xyz * (1.0 / max(abs(h.w), 1.0e-7)) * sign(h.w);
}

// Smooth organic splatter silhouette when no external albedo texture is bound.
float procedural_splatter_mask(vec2 uv, uint seed) {
    vec2 p = uv * 2.0 - 1.0;
    float r = length(p);
    float ang = atan(p.y, p.x);
    float ph = float(seed & 255u) * 0.618034;
    float wobble = 0.14 * sin(ang * 3.0 + ph) + 0.09 * sin(ang * 7.0 - ph * 1.7) + 0.05 * cos(ang * 11.0 + ph * 2.3);
    return 1.0 - smoothstep(0.62 + wobble, 0.92 + wobble, r);
}

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    float bg_z = texelFetch(scene_depth, px, 0).r;
    if (bg_z <= 1.0e-7) {
        discard;
    }
    vec2 screen_uv = gl_FragCoord.xy * frame.viewport.zw;
    vec3 world_p = reconstruct_world(screen_uv, bg_z);

    DecalInstance d = decals[v_inst];
    vec3 local_p = (d.inv_model * vec4(world_p, 1.0)).xyz;
    if (any(greaterThan(abs(local_p), vec3(0.5)))) {
        discard;
    }

    // Decode G-buffer world normal from `vis_tex` (skip sky/non-geometry when vis.x == 0).
    uvec2 vis = texelFetch(vis_tex, px, 0).xy;
    if (vis.x == 0u) {
        discard;
    }
    vec3 n = unpack_oct_normal(vis.y);

    // Local +Z of the OBB is the surface projection normal axis; fade smoothly at grazing angles.
    vec3 proj_axis = normalize(d.model[2].xyz);
    float align = dot(n, proj_axis);
    float min_cos = d.material.z;
    float angle_fade = smoothstep(min_cos, min(min_cos + max(decals_u.params.z, 0.05), 0.99), align);
    if (angle_fade <= 1.0e-4) {
        discard;
    }

    // Fade softly near front/back OBB Z faces to avoid hard clipping across corners/steps.
    float z_edge = 1.0 - smoothstep(max(0.5 - max(d.material.w, 0.01), 0.0), 0.5, abs(local_p.z));

    vec2 uv01 = local_p.xy + vec2(0.5);
    vec2 uv = d.uv_rect.xy + uv01 * d.uv_rect.zw;
    vec3 albedo = d.color_alpha.rgb;
    float tex_alpha = 1.0;
    if (decals_u.params.x > 0.5) {
        vec4 s = texture(sampler2D(albedo_tex, decal_sampler), uv);
        albedo *= s.rgb;
        tex_alpha = s.a;
    } else {
        tex_alpha = procedural_splatter_mask(uv01, v_inst);
    }

    float alpha = clamp(d.color_alpha.a * tex_alpha * angle_fade * z_edge, 0.0, 1.0);
    if (alpha <= 1.0e-3) {
        discard;
    }

    vec3 to_eye = frame.eye.xyz - world_p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1.0e-5));
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(world_p, 1.0)), 0.001);

    float rough = clamp(d.material.x, 0.04, 1.0);
    float spec_boost = max(d.material.y, 0.0) * max(decals_u.params.y, 0.0);
    vec3 f0 = vec3(0.04);
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);

    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    vec3 sun_l = frame.sun.xyz;
    float sun_nl = max(dot(n, sun_l), 0.0);
    if (sun_nl > 0.0) {
        float vis_s = lit_csm_shadow(world_p, n, view_depth);
        vec3 sun_rad = frame.radiance.rgb * vis_s;
        BrdfSplit sb = eval_pbr_split(energy, f0, rough, n, v, sun_l);
        direct_diff += sb.diffuse * sun_rad;
        direct_spec += sb.specular * sun_rad;
    }
    eval_clustered_local_lights(
        gl_FragCoord.xy,
        view_depth,
        energy,
        f0,
        rough,
        world_p,
        n,
        v,
        direct_diff,
        direct_spec
    );
    lit_eval_extra_spot(
        decals_u.extra_spot_pos,
        decals_u.extra_spot_dir,
        decals_u.extra_spot_col,
        world_p,
        n,
        v,
        nv,
        rough,
        f0,
        energy,
        direct_diff,
        direct_spec
    );
    direct_spec *= spec_boost;

    vec3 hemi = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 env_diff = hemi * energy.diffuse;
    vec3 env_spec = hemi * energy.specular * 0.35 * spec_boost;
#ifdef VELA_IBL
    if (probe.params.z > 0.0) {
        vec3 pn = probe_direction(n);
        vec3 sh = probe.sh[0].rgb
            + probe.sh[1].rgb * pn.y + probe.sh[2].rgb * pn.z + probe.sh[3].rgb * pn.x
            + probe.sh[4].rgb * (pn.x * pn.y) + probe.sh[5].rgb * (pn.y * pn.z)
            + probe.sh[6].rgb * (3.0 * pn.z * pn.z - 1.0)
            + probe.sh[7].rgb * (pn.x * pn.z)
            + probe.sh[8].rgb * (pn.x * pn.x - pn.y * pn.y);
        env_diff = max(sh, vec3(0.0)) * probe.params.z * energy.diffuse;
        vec3 r = reflect(-v, n);
        float lod = rough * probe.params.w;
        vec3 pref = textureLod(samplerCube(environment_cube, linear_sampler), probe_direction(r), lod).rgb * probe.params.z;
        env_spec = pref * energy.specular * spec_boost;
    }
#endif

    vec3 hdr = direct_diff + direct_spec + env_diff + env_spec;
    hdr = lit_apply_fog(hdr, world_p, cam_dist);
    o_color = vec4(min(max(hdr, vec3(0.0)), vec3(65504.0)), alpha);
}
#endif
