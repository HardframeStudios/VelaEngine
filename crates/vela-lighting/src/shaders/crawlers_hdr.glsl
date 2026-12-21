#version 450
// LightingPipeline-integrated linear HDR crawler tube pass.
// Shares Group 0 (`lit_bg`) for TAA-jittered clip, clustered Point/Spot/RectArea lights,
// local shadows, spot cookies, CSM directional lighting, IBL, and fog.
#include "lit_group0.glsl"

layout(std140, set = 1, binding = 0) uniform CrawlerFrame {
    vec4 params;   // link, radius, roughness, metallic
    vec4 color_a;  // dark crimson rgb, annuli bump strength
    vec4 color_b;  // bright crimson rgb, sheen/wetness boost
    vec4 extra;    // bead_count, 0, 0, 0
} crawler;

struct Bead {
    vec4 center;   // xyz, tint
    vec4 tangent;  // xyz, solved local length
    vec4 right;    // xyz, frequency * 0.1
};
layout(std430, set = 1, binding = 1) readonly buffer Spine {
    Bead data[];
} spine;

#ifdef ENTRY_skin_hdr_vs
layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) out vec3 v_coord;
layout(location = 3) out vec3 v_axis;

vec3 safe_unit(vec3 v, vec3 fallback) {
    float l2 = dot(v, v);
    return l2 > 1.0e-12 ? v * inversesqrt(l2) : fallback;
}

void main() {
    int beads = max(int(crawler.extra.x + 0.5), 2);
    int max_step = (beads - 1) * 2;
    int ring = int(gl_VertexIndex) / 8;
    int step = clamp(ring - 2, 0, max_step);
    int i = int(gl_InstanceIndex) * beads + step / 2;
    Bead a = spine.data[i];
    Bead b = spine.data[i + (step & 1)];
    vec3 tangent = safe_unit(a.tangent.xyz + b.tangent.xyz, a.tangent.xyz);
    vec3 up = safe_unit(cross(tangent, a.right.xyz + b.right.xyz), cross(tangent, a.right.xyz));
    vec3 right = cross(up, tangent);
    float angle = float(int(gl_VertexIndex) & 7) * 0.78539816;
    vec3 radial = right * cos(angle) + up * sin(angle);
    vec3 center = (a.center.xyz + b.center.xyz) * 0.5
        + (a.tangent.xyz * a.tangent.w - b.tangent.xyz * b.tangent.w) * 0.125;
    float u = float(step) * 0.5;
    float local = (a.tangent.w + b.tangent.w) * 0.5;
    float stretch = clamp(local / max(crawler.params.x, 1.0e-4), 0.25, 4.0);
    float volume = mix(1.0, inversesqrt(stretch), 0.55);
    float tail_start = max(float(beads) - 6.0, 1.0);
    float tail_end = float(beads - 1);
    float radius = crawler.params.y * (0.86 + 0.15 * a.right.w)
        * (1.0 - 0.42 * smoothstep(tail_start, tail_end, u));
    radius *= 1.0 + 0.105 * exp(-4.0 * (u - 3.4) * (u - 3.4));
    radius *= clamp(volume, 0.8, 1.2);
    float cap = float(ring - step - 2) * 0.78539816;
    vec3 n = radial * cos(cap) + tangent * sin(cap);
    vec3 p = center + n * radius;
    v_p = p;
    v_n = n;
    v_axis = tangent;
    v_coord = vec3(u + cap * 0.36, a.center.w, a.right.w);
    gl_Position = frame.clip * vec4(p, 1.0);
}
#endif

#ifdef ENTRY_skin_hdr_fs
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) in vec3 v_coord;
layout(location = 3) in vec3 v_axis;

layout(location = 0) out vec4 o_color;
layout(location = 1) out uvec2 o_vis;

void main() {
    float u = v_coord.x;
    float tint = v_coord.y;
    float wave_rate = 14.5;
    float wave_filter = exp(-0.14 * (fwidth(u) * wave_rate) * (fwidth(u) * wave_rate));
    float clitellum = smoothstep(2.6, 3.05, u) * (1.0 - smoothstep(3.65, 4.05, u));
    float annuli = sin(u * wave_rate) * (1.0 - 0.72 * clitellum) * wave_filter;
    vec3 ax = normalize(v_axis);
    vec3 n = normalize(normalize(v_n) + ax * (crawler.color_a.w * cos(u * wave_rate) * (1.0 - 0.72 * clitellum) * wave_filter));

    vec3 to_eye = frame.eye.xyz - v_p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1.0e-5));
    float nv = clamp(dot(n, v), 0.001, 1.0);

    vec3 albedo = mix(crawler.color_a.rgb, crawler.color_b.rgb, tint * tint);
    albedo = mix(albedo, albedo * vec3(1.18, 0.92, 0.88), clitellum * 0.65);
    albedo *= 0.92 + 0.08 * annuli;

    float rough = clamp(crawler.params.z - 0.05 * clitellum, 0.08, 1.0);
    float metal = clamp(crawler.params.w, 0.0, 1.0);
    vec3 f0 = mix(vec3(0.04 * crawler.color_b.w), albedo, metal);
    BrdfEnergy energy = brdf_energy(albedo * (1.0 - metal), f0, nv, rough);

    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    float view_depth = max(dot(frame.view_z_row, vec4(v_p, 1.0)), 0.001);

    // Directional sun + CSM
    vec3 sun_rad = frame.radiance.rgb;
    if (dot(sun_rad, sun_rad) > 1.0e-10) {
        float sun_vis = lit_csm_shadow(v_p, n, view_depth);
        BrdfSplit s = eval_pbr_split(energy, f0, rough, n, v, frame.sun.xyz);
        direct_diff += s.diffuse * sun_rad * sun_vis;
        direct_spec += s.specular * sun_rad * sun_vis;
    }

    // Clustered Point / Spot / RectArea lights + local shadows + spot cookies
    eval_clustered_local_lights(
        gl_FragCoord.xy,
        view_depth,
        energy,
        f0,
        rough,
        v_p,
        n,
        v,
        direct_diff,
        direct_spec
    );

    // Indirect hemisphere / IBL
    vec3 refl = reflect(-v, n);
    vec3 hemi = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 env_spec = mix(frame.ground.rgb, frame.sky.rgb, specular_sky_weight(n.y, refl.y, rough));
#ifdef VELA_IBL
    if (probe.params.y != 0.0 || probe.params.x != 0.0) {
        vec3 d = probe_direction(n);
        vec3 diffuse = probe.sh[0].rgb + probe.sh[1].rgb * d.x + probe.sh[2].rgb * d.y + probe.sh[3].rgb * d.z
            + probe.sh[4].rgb * d.x * d.y + probe.sh[5].rgb * d.y * d.z + probe.sh[6].rgb * d.z * d.x
            + probe.sh[7].rgb * (d.x * d.x - d.y * d.y) + probe.sh[8].rgb * (3.0 * d.z * d.z - 1.0);
        hemi = max(diffuse, vec3(0.0)) * probe.params.z;
        env_spec = textureLod(samplerCube(environment_cube, linear_sampler), probe_direction(refl),
                              rough * probe.params.w).rgb * probe.params.z;
    }
#endif
    vec3 hdr = direct_diff + direct_spec + hemi * energy.diffuse + env_spec * energy.specular;
    if (frame.environment.x > 0.0) {
        float od = cam_dist * frame.environment.x;
        hdr = mix(frame.sky.rgb, hdr, exp(-od * od));
    }
    o_color = vec4(min(hdr, vec3(65504.0)), 1.0);
    o_vis = uvec2(0u);
}
#endif
