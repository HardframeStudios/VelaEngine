#version 450
// LightingPipeline-integrated linear HDR indoor/outdoor water pass.
// Supports sliding bilinear Ripples patches with spacing & edge fade, up to 4 finite-depth
// Gerstner waves with far-field TAA distance fade, Beer-Lambert absorption/scatter, shoreline
// meniscus fade, depth-safe refraction, configurable SSR, off-screen ambient bounce,
// optional extra spotlight, STAGE_HEIGHT_FOG, and full Group 0 clustered/area/local lights.
#include "lit_group0.glsl"

layout(std140, set = 1, binding = 0) uniform WaterHdrUniform {
    vec4 origin_size;    // origin.x, origin.z, size_x, size_z
    vec4 height_params;  // water_y, time, wave_amp, wave_freq
    vec4 absorption;     // Beer-Lambert sigma_a rgb, roughness
    vec4 scatter;        // deep scatter albedo rgb, refraction_strength
    vec4 reflection;     // ssr_strength, ssr_distance, ssr_thickness, ssr_steps
    vec4 ripple_params;  // ripple_scale, ripple_normal_strength, has_ripples (>0.5), ior
    vec4 depth_params;   // near, far, is_ortho (>0.5), specular_boost
    vec4 ripple_rect;    // ripple_origin.x, ripple_origin.y, ripple_spacing (<=0: full quad), edge_fade_cells
    vec4 optical_knobs;  // shore_fade_m, shore_meniscus_darken, ssr_edge_fade, ssr_dist_fade_start
    vec4 ambient_ssr;    // ambient_reflect_rgb.xyz, ssr_max_roughness
    vec4 wave_meta;      // wave_count, wave_fade_start, wave_fade_end, ceiling_bounce
    vec4 waves_a[4];     // [dir.x, dir.y, k, amplitude]
    vec4 waves_b[4];     // [omega, phase, phase of capillary wave 0..3, 0]
    vec4 extra_spot_pos; // pos.xyz, inv_range (<=0 disables)
    vec4 extra_spot_dir; // dir.xyz, cos_outer
    vec4 extra_spot_col; // rgb, cos_inner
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

// Smooth manual bilinear sampling for non-filterable R32Float ripple heightfield textures.
float sample_ripple_bilinear(vec2 tc, ivec2 rmax) {
    vec2 f = floor(tc);
    vec2 w = tc - f;
    ivec2 c0 = clamp(ivec2(f), ivec2(0), rmax);
    ivec2 c1 = clamp(c0 + ivec2(1), ivec2(0), rmax);
    float h00 = texelFetch(ripples_tex, c0, 0).r;
    float h10 = texelFetch(ripples_tex, ivec2(c1.x, c0.y), 0).r;
    float h01 = texelFetch(ripples_tex, ivec2(c0.x, c1.y), 0).r;
    float h11 = texelFetch(ripples_tex, c1, 0).r;
    return mix(mix(h00, h10, w.x), mix(h01, h11, w.x), w.y);
}

vec4 trace_water_ssr(vec3 p, vec3 n, vec3 incident, vec2 pixel, float rough) {
    float strength = water.reflection.x;
    float max_dist = water.reflection.y;
    float thickness = water.reflection.z;
    float max_steps = water.reflection.w;
    float max_rough = max(water.ambient_ssr.w, 0.05);
    if (strength <= 0.0 || max_dist <= 0.0 || thickness <= 0.0 || max_steps < 1.0 || rough >= max_rough) {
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
    float edge_fade = max(water.optical_knobs.z, 1.0e-4);
    float dist_fade_start = clamp(water.optical_knobs.w, 0.0, 0.99);
    float rough_lo = max_rough * 0.3;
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
        float weight = strength * smoothstep(0.0, edge_fade, min(edge.x, edge.y));
        float dist = travel * t * start.w / mix(finish.w, start.w, t);
        weight *= 1.0 - smoothstep(dist_fade_start, 1.0, dist / max_dist);
        weight *= 1.0 - smoothstep(0.5, 1.0, gap / slab);
        weight *= 1.0 - smoothstep(rough_lo, max_rough, rough);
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

    vec3 to_eye = frame.eye.xyz - v_p;
    float cam_dist = length(to_eye);
    float wave_fade = 1.0;
    if (water.wave_meta.z > water.wave_meta.y) {
        wave_fade = 1.0 - smoothstep(water.wave_meta.y, water.wave_meta.z, cam_dist);
    }

    // Analytic Gerstner / finite-depth waves combined additively with capillary micro-ripples.
    float t = water.height_params.y;
    vec2 xz = v_p.xz;
    vec2 grad = vec2(0.0);
    int wcount = clamp(int(water.wave_meta.x + 0.5), 0, 4);
    if (wcount > 0) {
        for (int wi = 0; wi < 4; wi = wi + 1) {
            if (wi >= wcount) { break; }
            vec4 wa = water.waves_a[wi];
            vec4 wb = water.waves_b[wi];
            float phase = dot(wa.xy, xz) * wa.z - wb.x * t + wb.y;
            grad += wa.xy * (cos(phase) * wa.z * wa.w);
        }
    }
    float amp = water.height_params.z;
    float freq = water.height_params.w;
    if (amp > 0.0 && freq > 0.0) {
        float a1 = dot(xz, vec2(1.0, 0.37)) * freq + t * 1.9 + water.waves_b[0].z;
        float a2 = dot(xz, vec2(-0.53, 0.85)) * (freq * 1.47) - t * 2.3 + water.waves_b[1].z;
        float a3 = dot(xz, vec2(0.29, -0.96)) * (freq * 2.13) + t * 2.9 + water.waves_b[2].z;
        grad += vec2(1.0, 0.37) * (cos(a1) * amp * freq);
        grad += vec2(-0.53, 0.85) * (cos(a2) * amp * freq * 0.72);
        grad += vec2(0.29, -0.96) * (cos(a3) * amp * freq * 0.48);
    }
    grad *= wave_fade;

    // Optional Ripples R32Float heightfield with smooth bilinear sampling, sliding world rect,
    // proper / spacing finite-difference slope, and edge fade.
    if (water.ripple_params.z > 0.5) {
        ivec2 rsz = max(textureSize(ripples_tex, 0), ivec2(1));
        ivec2 rmax = rsz - ivec2(1);
        float spacing = water.ripple_rect.z;
        if (spacing > 0.0) {
            vec2 rp = (xz - water.ripple_rect.xy) / spacing - vec2(0.5);
            vec2 fsz = vec2(rmax);
            if (rp.x >= 0.0 && rp.y >= 0.0 && rp.x <= fsz.x && rp.y <= fsz.y) {
                float fade_cells = max(water.ripple_rect.w, 1.0);
                float edge_x = smoothstep(0.0, fade_cells, min(rp.x, fsz.x - rp.x));
                float edge_y = smoothstep(0.0, fade_cells, min(rp.y, fsz.y - rp.y));
                float fade = edge_x * edge_y;
                float hL = sample_ripple_bilinear(rp - vec2(1.0, 0.0), rmax);
                float hR = sample_ripple_bilinear(rp + vec2(1.0, 0.0), rmax);
                float hD = sample_ripple_bilinear(rp - vec2(0.0, 1.0), rmax);
                float hU = sample_ripple_bilinear(rp + vec2(0.0, 1.0), rmax);
                float scale = water.ripple_params.x * water.ripple_params.y * fade / (2.0 * spacing);
                grad += vec2(hR - hL, hU - hD) * scale;
            }
        } else {
            vec2 rp = clamp(v_uv, vec2(0.0), vec2(1.0)) * vec2(rmax);
            float hL = sample_ripple_bilinear(rp - vec2(1.0, 0.0), rmax);
            float hR = sample_ripple_bilinear(rp + vec2(1.0, 0.0), rmax);
            float hD = sample_ripple_bilinear(rp - vec2(0.0, 1.0), rmax);
            float hU = sample_ripple_bilinear(rp + vec2(0.0, 1.0), rmax);
            float scale = water.ripple_params.x * water.ripple_params.y * 0.5;
            grad += vec2(hR - hL, hU - hD) * scale;
        }
    }

    // Compute exact world water column thickness beneath the fragment.
    float water_depth = 8.0;
    if (bg_z > 1.0e-7) {
        vec3 under_p = reconstruct_world(screen_uv, bg_z);
        water_depth = max(length(under_p - v_p), 0.0);
    }

    float shore_fade_m = water.optical_knobs.x;
    float shore_t = (shore_fade_m > 1.0e-4) ? clamp(water_depth / shore_fade_m, 0.0, 1.0) : 1.0;
    grad *= mix(0.25, 1.0, shore_t);
    vec3 n = normalize(vec3(-grad.x, 1.0, -grad.y));

    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1.0e-5));
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(v_p, 1.0)), 0.001);

    // Depth-safe screen-space refraction (prevents foreground geometry bleeding).
    vec2 refract_off = n.xz * water.scatter.w * clamp(water_depth * 0.5, 0.0, 1.0) * shore_t;
    vec2 refract_uv = clamp(screen_uv + refract_off, vec2(0.5) * frame.viewport.zw, vec2(1.0) - vec2(0.5) * frame.viewport.zw);
    ivec2 rpx = clamp(ivec2(refract_uv * frame.viewport.xy), ivec2(0), ivec2(frame.viewport.xy) - ivec2(1));
    float r_depth = texelFetch(scene_depth, rpx, 0).r;
    if (r_depth > water_z) {
        refract_uv = screen_uv;
    } else if (r_depth > 1.0e-7) {
        vec3 r_world = reconstruct_world(refract_uv, r_depth);
        water_depth = max(length(r_world - v_p), 0.0);
    }
    vec3 bg_hdr = textureLod(sampler2D(hdr_snapshot, water_sampler), refract_uv, 0.0).rgb;

    // Shoreline meniscus darkening when `shore_fade_m > 0`.
    float meniscus = 1.0 - water.optical_knobs.y * (1.0 - shore_t) * smoothstep(0.0, 0.15, shore_t);

    // Physical Beer-Lambert absorption.
    vec3 trans = exp(-max(water.absorption.rgb, vec3(0.0)) * water_depth);

    // Direct clustered + area + directional + optional extra spotlight lighting.
    float rough_raw = clamp(water.absorption.w, 0.0, 1.0);
    float rough = max(rough_raw, 0.02);
    float ior = max(water.ripple_params.w, 1.01);
    float f0_s = (ior - 1.0) / (ior + 1.0);
    vec3 f0 = vec3(f0_s * f0_s);
    BrdfEnergy energy = brdf_energy(vec3(1.0), f0, nv, rough);

    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    vec3 sun_l = frame.sun.xyz;
    float sun_nl = max(dot(n, sun_l), 0.0);
    if (sun_nl > 0.0) {
        float vis = lit_csm_shadow(v_p, n, view_depth) * sun_transmission(v_p);
        vec3 sun_rad = frame.radiance.rgb * vis;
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
        v_p,
        n,
        n,
        v,
        direct_diff,
        direct_spec
    );
    lit_eval_extra_spot(
        water.extra_spot_pos,
        water.extra_spot_dir,
        water.extra_spot_col,
        v_p,
        n,
        v,
        nv,
        rough,
        f0,
        energy,
        direct_diff,
        direct_spec
    );
    direct_spec *= water.depth_params.w;

    // Indirect reflection: SSR -> IBL specular -> off-screen ceiling-bounce fallback.
    vec3 r_dir = reflect(-v, n);
    vec3 env_refl = water.ambient_ssr.rgb;
    if (water.wave_meta.w > 0.0) {
        float up_w = pow(max(r_dir.y, 0.0), 1.5);
        vec3 ceil_col = max(water.ambient_ssr.rgb, (frame.sky.rgb + frame.ground.rgb) * 0.5);
        env_refl += ceil_col * (water.wave_meta.w * up_w);
    }
#ifdef VELA_IBL
    if (environment_installed(0u)) { env_refl += environment_specular(0u, r_dir, rough); }
#endif
    vec4 ssr_hit = trace_water_ssr(v_p, n, -v, gl_FragCoord.xy, rough_raw);
    vec3 refl_radiance = mix(env_refl, ssr_hit.rgb, ssr_hit.a);

    float fresnel = clamp(f0_s * f0_s + (1.0 - f0_s * f0_s) * pow(1.0 - nv, 5.0), 0.0, 1.0);
    vec3 ambient_inscatter = (frame.sky.rgb * 0.5 + frame.ground.rgb * 0.5) * 0.25;
    vec3 body_scatter = max(water.scatter.rgb, vec3(0.0)) * (direct_diff + ambient_inscatter) * (vec3(1.0) - trans);
    vec3 refracted = (bg_hdr * trans + body_scatter) * meniscus;

    vec3 water_hdr = mix(refracted, refl_radiance, fresnel * shore_t) + direct_spec * shore_t;
    water_hdr = lit_apply_fog(water_hdr, v_p, cam_dist);
    o_color = vec4(min(max(water_hdr, vec3(0.0)), vec3(65504.0)), 1.0);
}
#endif
