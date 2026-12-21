#version 450
// Indoor linear-HDR screen-space liquid resolve with full Group 0 scene lighting
// (sun + CSM, clustered point/spot/rect-area lights + local shadows + cookies, IBL, height fog).
// Replaces hardcoded outdoor sky/cyan scatter with physically lit Beer-Lambert transmission & scatter.
#include "lit_group0.glsl"

layout(std140, set = 1, binding = 0) uniform LiquidHdrUniform {
    mat4 inv_view;
    vec4 proj_xy_spacing_ior;   // (proj.x, proj.y, spacing, ior)
    vec4 absorption_rough;      // (sigma_r, sigma_g, sigma_b, roughness)
    vec4 scatter_refract;       // (scatter_r, scatter_g, scatter_b, refraction_strength)
    vec4 optical_params;        // (spec_boost, scatter_density, env_reflect_scale, 0)
    vec4 extra_spot_pos;        // xyz = world pos, w = inv_range
    vec4 extra_spot_dir;        // xyz = unit dir, w = cos_outer
    vec4 extra_spot_col;        // rgb = radiance, w = cos_inner
} liq;

#ifdef STAGE_VERTEX
void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
#endif

#ifdef STAGE_FRAGMENT
layout(set = 1, binding = 1) uniform texture2D scene_hdr;
layout(set = 1, binding = 2) uniform texture2D front_depth;
layout(set = 1, binding = 3) uniform texture2D optical_col;
layout(location = 0) out vec4 o_color;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float z = texelFetch(front_depth, pixel, 0).r;
    if (z >= 65504.0 || z <= 1.0e-4) {
        discard;
    }
    ivec2 size = textureSize(front_depth, 0);
    vec2 focal = 0.5 * vec2(size) * liq.proj_xy_spacing_ior.xy;
    float spacing = max(liq.proj_xy_spacing_ior.z, 1.0e-4);
    float stride = clamp(0.39 * spacing * focal.y / z, 1.0, 6.0);
    float path = texelFetch(optical_col, pixel, 0).r;

    // Range-limited weighted plane fit (do not blur across disjoint fluid layers).
    vec2 slope = vec2(0.0);
    vec2 weight = vec2(0.0);
    float sum = 0.0;
    float norm = 0.0;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            vec2 offset = round(vec2(float(x), float(y)) * stride);
            ivec2 at = clamp(pixel + ivec2(offset), ivec2(0), size - 1);
            float dz = texelFetch(front_depth, at, 0).r - z;
            float w = max(0.0, 1.0 - abs(dz) / (1.75 * spacing)) / (1.0 + 0.16 * float(x * x + y * y));
            float depth = texelFetch(optical_col, at, 0).r;
            slope += w * offset * (dz + 0.16 * (path - depth));
            weight += w * offset * offset;
            sum += w * depth;
            norm += w;
        }
    }
    path = mix(path, sum / max(norm, 0.001), 0.68);
    float coverage = smoothstep(0.0, 0.24 * spacing, path);
    if (coverage <= 1.0e-4) {
        discard;
    }

    vec2 uv = (gl_FragCoord.xy - 0.5 * vec2(size)) / max(focal, vec2(1.0e-4));
    vec3 v_view = normalize(vec3(-uv.x, uv.y, 1.0));
    vec2 g = slope / max(weight, vec2(0.001)) * focal / z;
    vec3 n_view = normalize(vec3(g.x, -g.y, 1.0 + dot(g, uv)));

    // Screen-space refraction against the pre-liquid linear-HDR scene snapshot.
    float ior = max(liq.proj_xy_spacing_ior.w, 1.001);
    float eta = 1.0 / ior;
    vec3 transmitted = refract(-v_view, n_view, eta);
    vec2 bend = (transmitted.xy + v_view.xy)
        * vec2(1.0, -1.0)
        * focal
        * min(2.2, path * 3.7)
        * liq.scatter_refract.w
        / z;
    ivec2 sample_at = clamp(pixel + ivec2(round(bend)), ivec2(0), size - 1);
    vec3 background = texelFetch(scene_hdr, pixel, 0).rgb;
    vec3 behind = texelFetch(scene_hdr, sample_at, 0).rgb;

    // Reconstruct world-space surface point & normal for Group 0 lighting.
    vec3 p_view = vec3(uv.x * z, -uv.y * z, -z);
    vec3 world_p = (liq.inv_view * vec4(p_view, 1.0)).xyz;
    vec3 n = normalize((liq.inv_view * vec4(n_view, 0.0)).xyz);
    vec3 to_cam = frame.eye.xyz - world_p;
    float cam_dist = length(to_cam);
    vec3 v = to_cam / max(cam_dist, 1.0e-5);
    float nv = clamp(dot(n, v), 0.001, 1.0);

    float rough = clamp(liq.absorption_rough.w, 0.08, 1.0);
    float f0_s = (ior - 1.0) / (ior + 1.0);
    vec3 f0 = vec3(f0_s * f0_s);
    BrdfEnergy energy = brdf_energy(vec3(1.0), f0, nv, rough);

    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    vec3 sun_l = frame.sun.xyz;
    float sun_nl = max(dot(n, sun_l), 0.0);
    if (sun_nl > 0.0) {
        float vis = lit_csm_shadow(world_p, n, z);
        vec3 sun_rad = frame.radiance.rgb * vis;
        BrdfSplit sb = eval_pbr_split(energy, f0, rough, n, v, sun_l);
        direct_diff += sb.diffuse * sun_rad;
        direct_spec += sb.specular * sun_rad;
    }

    eval_clustered_local_lights(
        gl_FragCoord.xy,
        z,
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
        liq.extra_spot_pos,
        liq.extra_spot_dir,
        liq.extra_spot_col,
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
    float spec_boost = liq.optical_params.x;
    direct_spec *= spec_boost;

    vec3 hemi = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 env_irrad = hemi;
    vec3 env_refl = hemi * 0.35;
#ifdef VELA_IBL
    if (probe.params.z > 0.0) {
        vec3 pn = probe_direction(n);
        vec3 sh = probe.sh[0].rgb
            + probe.sh[1].rgb * pn.y + probe.sh[2].rgb * pn.z + probe.sh[3].rgb * pn.x
            + probe.sh[4].rgb * (pn.x * pn.y) + probe.sh[5].rgb * (pn.y * pn.z)
            + probe.sh[6].rgb * (3.0 * pn.z * pn.z - 1.0)
            + probe.sh[7].rgb * (pn.x * pn.z)
            + probe.sh[8].rgb * (pn.x * pn.x - pn.y * pn.y);
        env_irrad = max(sh, vec3(0.0)) * probe.params.z;
        vec3 r_dir = reflect(-v, n);
        float lod = rough * probe.params.w;
        env_refl = textureLod(samplerCube(environment_cube, linear_sampler), probe_direction(r_dir), lod).rgb * probe.params.z;
    }
#endif

    vec3 trans = exp(-max(liq.absorption_rough.rgb, vec3(0.0)) * path);
    float scatter_amt = 1.0 - exp(-path * max(liq.optical_params.y, 0.0));
    vec3 body_scatter = max(liq.scatter_refract.rgb, vec3(0.0))
        * (direct_diff + env_irrad * energy.diffuse)
        * scatter_amt;
    vec3 refracted = behind * trans + body_scatter;
    float fresnel = clamp(f0_s * f0_s + (1.0 - f0_s * f0_s) * pow(1.0 - nv, 5.0), 0.0, 1.0);
    vec3 liquid_hdr = mix(refracted, env_refl * liq.optical_params.z, fresnel) + direct_spec;
    liquid_hdr = lit_apply_fog(liquid_hdr, world_p, cam_dist);

    vec3 out_rgb = mix(background, liquid_hdr, coverage);
    o_color = vec4(min(max(out_rgb, vec3(0.0)), vec3(65504.0)), 1.0);
}
#endif
