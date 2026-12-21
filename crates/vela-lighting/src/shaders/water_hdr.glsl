#version 450
// LightingPipeline-integrated linear HDR indoor/outdoor water pass.
// Reads `hdr_snapshot` and reverse-Z `scene_depth` for Beer-Lambert absorption/scatter,
// depth-safe screen-space refraction, screen-space reflections, optional `Ripples` R32Float
// heightfield normals, and full clustered Point/Spot/RectArea lights + local shadows.
#include "lit_group0.glsl"

layout(std140, set = 1, binding = 0) uniform WaterHdrUniform {
    vec4 origin_size;    // origin.x, origin.z, size_x, size_z
    vec4 height_params;  // water_y, time, wave_amp, wave_freq
    vec4 absorption;     // Beer-Lambert sigma_a rgb, roughness
    vec4 scatter;        // deep scatter albedo rgb, refraction_strength
    vec4 reflection;     // ssr_strength, ssr_distance, ssr_thickness, ssr_steps
    vec4 ripple_params;  // ripple_scale, ripple_normal_strength, has_ripples (>0.5), ior
    vec4 depth_params;   // near, far, is_ortho (>0.5), specular_boost
} water;

#ifdef ENTRY_water_hdr_vs
layout(location = 0) out vec3 v_p;
layout(location = 1) out vec2 v_uv;

void main() {
    uint vid = uint(gl_VertexIndex);
    vec2 uv = vec2(
        float((vid == 1u || vid == 4u || vid == 5u) ? 1 : 0),
        float((vid == 2u || vid == 3u || vid == 5u) ? 1 : 0)
    );
    vec3 p = vec3(
        water.origin_size.x + uv.x * water.origin_size.z,
        water.height_params.x,
        water.origin_size.y + uv.y * water.origin_size.w
    );
    v_p = p;
    v_uv = uv;
    gl_Position = frame.clip * vec4(p, 1.0);
}
#endif

#ifdef ENTRY_water_hdr_fs
layout(set = 1, binding = 1) uniform texture2D hdr_snapshot;
layout(set = 1, binding = 2) uniform texture2D scene_depth;
layout(set = 1, binding = 3) uniform texture2D ripples_tex;
layout(set = 1, binding = 4) uniform sampler water_sampler;

layout(location = 0) in vec3 v_p;
layout(location = 1) in vec2 v_uv;

layout(location = 0) out vec4 o_color;

vec3 reconstruct_world(vec2 uv, float z_ndc) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 h = frame.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
    return frame.eye.xyz + h.xyz * (1.0 / max(abs(h.w), 1.0e-7)) * sign(h.w);
}

vec4 trace_water_ssr(vec3 p, vec3 n, vec3 incident, vec2 pixel, float rough) {
    float strength = water.reflection.x;
    float max_dist = water.reflection.y;
    float thickness = water.reflection.z;
    float max_steps = water.reflection.w;
    if (strength <= 0.0 || max_dist <= 0.0 || thickness <= 0.0 || max_steps < 1.0) {
        return vec4(0.0);
    }
    vec3 ray = reflect(incident, n);
    if (dot(ray, n) <= 0.001) {
        return vec4(0.0);
    }
    vec4 start = frame.clip * vec4(p, 1.0);
    vec4 dir = frame.clip * vec4(ray, 0.0);
    float travel = max_dist;
    if (dir.z > dir.w) { travel = min(travel, (start.w - start.z) / (dir.z - dir.w)); }
    if (dir.z < 0.0) { travel = min(travel, -start.z / dir.z); }
    vec2 side = sign(dir.xy * start.w - start.xy * dir.w);
    vec2 bound = 1.0 - frame.viewport.zw;
    vec2 rate = dir.xy * side - dir.w * bound;
    vec2 room = start.w * bound - start.xy * side;
    if (rate.x > 0.0) { travel = min(travel, room.x / rate.x); }
    if (rate.y > 0.0) { travel = min(travel, room.y / rate.y); }
    vec4 finish = start + dir * travel;
    if (travel <= 0.0 || finish.w <= 0.0 || start.w <= 0.0) {
        return vec4(0.0);
    }
    vec3 origin = vec3(pixel, start.z / start.w);
    vec3 end_ndc = finish.xyz / finish.w;
    vec2 end_pixel = (end_ndc.xy * vec2(0.5, -0.5) + 0.5) * frame.viewport.xy;
    vec3 delta = vec3(clamp(end_pixel, vec2(0.5), frame.viewport.xy - 0.5), end_ndc.z) - origin;
    float span = max(abs(delta.x), abs(delta.y));
    if (span < 2.0) {
        return vec4(0.0);
    }
    bool is_ortho = water.depth_params.z > 0.5;
    float near_z = water.depth_params.x;
    float far_z = water.depth_params.y;
    int steps = int(min(ceil(span), clamp(max_steps, 1.0, 64.0)));
    float previous = 0.0;
    for (int k = 1; k <= steps; k = k + 1) {
        float t = float(k) / float(steps);
        vec3 point = origin + delta * t;
        float depth = texelFetch(scene_depth, ivec2(point.xy), 0).r;
        if (depth <= 0.0 || point.z >= depth || t * span < 1.5) {
            previous = t;
            continue;
        }
        for (int j = 0; j < 4 && (t - previous) * span > 1.0; j = j + 1) {
            float mid = (previous + t) * 0.5;
            vec3 q = origin + delta * mid;
            float z = texelFetch(scene_depth, ivec2(q.xy), 0).r;
            if (z > q.z) { t = mid; point = q; depth = z; } else { previous = mid; }
        }
        float z_pt = view_depth_from_ndc(point.z, near_z, far_z, is_ortho);
        float z_prev = view_depth_from_ndc(origin.z + delta.z * previous, near_z, far_z, is_ortho);
        float z_hit = view_depth_from_ndc(depth, near_z, far_z, is_ortho);
        float slab = thickness + abs(z_pt - z_prev);
        float gap = z_pt - z_hit;
        if (gap > slab || t * span < 1.5) {
            break;
        }
        vec2 hit_uv = point.xy * frame.viewport.zw;
        vec2 edge = min(hit_uv, 1.0 - hit_uv);
        float weight = strength * smoothstep(0.0, 0.06, min(edge.x, edge.y));
        float dist = travel * t * start.w / mix(finish.w, start.w, t);
        weight *= 1.0 - smoothstep(0.65, 1.0, dist / max_dist);
        weight *= 1.0 - smoothstep(0.5, 1.0, gap / slab);
        weight *= 1.0 - smoothstep(0.25, 0.85, rough);
        if (weight > 0.0) {
            vec3 hit_rgb = texelFetch(hdr_snapshot, ivec2(point.xy), 0).rgb;
            return vec4(hit_rgb, weight);
        }
        break;
    }
    return vec4(0.0);
}

void main() {
    vec2 screen_uv = gl_FragCoord.xy * frame.viewport.zw;
    ivec2 px = ivec2(gl_FragCoord.xy);
    float bg_z = texelFetch(scene_depth, px, 0).r;
    float water_z = gl_FragCoord.z;

    // Analytic capillary micro-ripples + optional Ripples R32Float heightfield gradient.
    float t = water.height_params.y;
    float amp = water.height_params.z;
    float freq = water.height_params.w;
    vec2 xz = v_p.xz;
    vec2 grad = vec2(0.0);
    if (amp > 0.0 && freq > 0.0) {
        float a1 = dot(xz, vec2(1.0, 0.37)) * freq + t * 1.9;
        float a2 = dot(xz, vec2(-0.53, 0.85)) * (freq * 1.47) - t * 2.3;
        float a3 = dot(xz, vec2(0.29, -0.96)) * (freq * 2.13) + t * 2.9;
        grad += vec2(1.0, 0.37) * (cos(a1) * amp * freq);
        grad += vec2(-0.53, 0.85) * (cos(a2) * amp * freq * 0.72);
        grad += vec2(0.29, -0.96) * (cos(a3) * amp * freq * 0.48);
    }
    if (water.ripple_params.z > 0.5) {
        ivec2 rsz = max(textureSize(ripples_tex, 0), ivec2(1));
        vec2 rp = clamp(v_uv, vec2(0.0), vec2(1.0)) * vec2(rsz - ivec2(1));
        ivec2 r0 = ivec2(floor(rp));
        ivec2 rmax = rsz - ivec2(1);
        float hL = texelFetch(ripples_tex, clamp(r0 - ivec2(1, 0), ivec2(0), rmax), 0).r;
        float hR = texelFetch(ripples_tex, clamp(r0 + ivec2(1, 0), ivec2(0), rmax), 0).r;
        float hD = texelFetch(ripples_tex, clamp(r0 - ivec2(0, 1), ivec2(0), rmax), 0).r;
        float hU = texelFetch(ripples_tex, clamp(r0 + ivec2(0, 1), ivec2(0), rmax), 0).r;
        float scale = water.ripple_params.x * water.ripple_params.y;
        grad += vec2((hR - hL) * 0.5, (hU - hD) * 0.5) * scale;
    }
    vec3 n = normalize(vec3(-grad.x, 1.0, -grad.y));

    vec3 to_eye = frame.eye.xyz - v_p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1.0e-5));
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(v_p, 1.0)), 0.001);

    // Compute exact world water column thickness beneath the fragment.
    float water_depth = 8.0;
    if (bg_z > 1.0e-7) {
        vec3 under_p = reconstruct_world(screen_uv, bg_z);
        water_depth = max(length(under_p - v_p), 0.0);
    }

    // Depth-safe screen-space refraction (prevents foreground geometry bleeding).
    vec2 refract_off = n.xz * water.scatter.w * clamp(water_depth * 0.5, 0.0, 1.0);
    vec2 refract_uv = clamp(screen_uv + refract_off, vec2(0.5) * frame.viewport.zw, vec2(1.0) - vec2(0.5) * frame.viewport.zw);
    ivec2 rpx = clamp(ivec2(refract_uv * frame.viewport.xy), ivec2(0), ivec2(frame.viewport.xy) - ivec2(1));
    float r_depth = texelFetch(scene_depth, rpx, 0).r;
    if (r_depth > water_z) {
        // Refracted sample hit foreground geometry in front of the water surface.
        refract_uv = screen_uv;
    } else if (r_depth > 1.0e-7) {
        vec3 r_world = reconstruct_world(refract_uv, r_depth);
        water_depth = max(length(r_world - v_p), 0.0);
    }
    vec3 bg_hdr = textureLod(sampler2D(hdr_snapshot, water_sampler), refract_uv, 0.0).rgb;

    // Physical Beer-Lambert absorption.
    vec3 trans = exp(-max(water.absorption.rgb, vec3(0.0)) * water_depth);

    // Direct clustered + area + directional lighting for water specular & volume scatter.
    float rough_raw = clamp(water.absorption.w, 0.0, 1.0);
    float rough = max(rough_raw, 0.08);
    float ior = max(water.ripple_params.w, 1.01);
    float f0_s = (ior - 1.0) / (ior + 1.0);
    vec3 f0 = vec3(f0_s * f0_s) * water.depth_params.w;
    BrdfEnergy energy = brdf_energy(max(water.scatter.rgb, vec3(0.0)), f0, nv, rough);

    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    vec3 sun_rad = frame.radiance.rgb;
    if (dot(sun_rad, sun_rad) > 1.0e-10) {
        float sun_vis = lit_csm_shadow(v_p, n, view_depth);
        BrdfSplit s = eval_pbr_split(energy, f0, rough, n, v, frame.sun.xyz);
        direct_diff += s.diffuse * (sun_rad * sun_vis);
        direct_spec += s.specular * (sun_rad * sun_vis);
    }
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

    // Indirect environment & screen-space reflections (stays truly dark in zero-light interiors).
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
    vec4 ssr = trace_water_ssr(v_p, n, -v, gl_FragCoord.xy, rough_raw);
    env_spec = mix(env_spec, ssr.rgb, ssr.a);

    float om = 1.0 - nv;
    float om2 = om * om;
    vec3 fresnel = clamp(f0 + (vec3(1.0) - f0) * (om2 * om2 * om), vec3(0.0), vec3(1.0));
    vec3 deep_scatter = (direct_diff + hemi * energy.diffuse) * (vec3(1.0) - trans);
    vec3 refracted = bg_hdr * trans + deep_scatter;
    vec3 hdr = refracted * (vec3(1.0) - fresnel) + env_spec * fresnel + direct_spec;
    if (frame.environment.x > 0.0) {
        float od = cam_dist * frame.environment.x;
        hdr = mix(frame.sky.rgb, hdr, exp(-od * od));
    }
    o_color = vec4(min(hdr, vec3(65504.0)), 1.0);
}
#endif
