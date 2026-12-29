#pragma once
// Binding-free analytic height-fog and Gaussian distance-fog math shared across
// lighting passes (`fog_common.glsl`, `lit_group0.glsl`) and `SphereCloud` (`cloud_common.glsl`).

const uint FOG_STAGE_HEIGHT = 128u;
const uint FOG_STAGE_FROXEL = 1024u;

float phi1_neg(float u) {
    if (abs(u) < 1e-2) {
        return 1.0 + u * (-0.5 + u * (0.16666667 - u * 0.041666668));
    }
    return (1.0 - exp(clamp(-u, -85.0, 40.0))) / u;
}

vec2 height_density_layers(float y, vec3 l0, vec3 l1) {
    float d0 = 0.0;
    if (l0.x > 0.0) {
        d0 = l0.x * exp(clamp(-l0.z * (y - l0.y), -85.0, 40.0));
    }
    float d1 = 0.0;
    if (l1.x > 0.0) {
        d1 = l1.x * exp(clamp(-l1.z * (y - l1.y), -85.0, 40.0));
    }
    return vec2(d0, d1);
}

// Integrate from the denser endpoint so even long downward rays avoid 0 * inf.
vec2 height_depths_layers(float eye_y, float dy, float a, float b, vec3 l0, vec3 l1) {
    float dt = max(b - a, 0.0);
    float y_dense = eye_y + dy * ((dy < 0.0) ? b : a);
    float dh = abs(dy) * dt;
    float t0 = 0.0;
    if (l0.x > 0.0) {
        t0 = l0.x * exp(clamp(-l0.z * (y_dense - l0.y), -85.0, 40.0)) * dt * phi1_neg(l0.z * dh);
    }
    float t1 = 0.0;
    if (l1.x > 0.0) {
        t1 = l1.x * exp(clamp(-l1.z * (y_dense - l1.y), -85.0, 40.0)) * dt * phi1_neg(l1.z * dh);
    }
    return vec2(t0, t1);
}

float height_tau_layers(float eye_y, float dy, float a, float b, vec3 l0, vec3 l1) {
    vec2 depths = height_depths_layers(eye_y, dy, a, b, l0, l1);
    return depths.x + depths.y;
}

// A nonempty layer with a nondecaying sun path has infinite optical
// depth. A disabled layer contributes nothing, including at the horizon.
float layer_sun_depth(float sigma, float rate) {
    if (sigma <= 0.0) { return 0.0; }
    if (rate <= 0.0) { return 1e30; }
    return sigma / rate;
}

float sun_optical_depth_layers(vec2 sigma, float sun_y, vec2 falloff) {
    return layer_sun_depth(sigma.x, falloff.x * sun_y)
         + layer_sun_depth(sigma.y, falloff.y * sun_y);
}

float fog_sun_transmission_layers(uint vol_flags, float y, float sun_y, vec3 l0, vec3 l1) {
    if ((vol_flags & (FOG_STAGE_HEIGHT | FOG_STAGE_FROXEL)) != 0u) {
        return exp(-sun_optical_depth_layers(
            height_density_layers(y, l0, l1),
            sun_y,
            vec2(l0.z, l1.z)
        ));
    }
    return 1.0;
}

// Evaluate height fog or Gaussian fallback haze, returning (inscatter.rgb, transmittance).
// When fog is disabled, returns vec4(0.0, 0.0, 0.0, 1.0) without calling `exp`.
vec4 eval_surface_fog(
    uint vol_flags,
    float gaussian_density,
    float eye_y,
    float ray_dir_y,
    float cam_dist,
    vec4 l0_curve,
    vec4 l1_dissolve,
    vec4 inscatter_min_t,
    vec3 dist_obs,
    vec3 sky,
    vec3 ground
) {
    if ((vol_flags & FOG_STAGE_HEIGHT) != 0u) {
        float start = dist_obs.x;
        float cutoff = dist_obs.y;
        uint curve = uint(l0_curve.w + 0.5);
        float obs_y = min(eye_y, dist_obs.z);
        if (cam_dist > start && (cutoff <= 0.0 || curve == 2u || cam_dist <= cutoff)) {
            float trans;
            if (curve == 2u) {
                trans = 1.0 - clamp((cam_dist - start) / max(cutoff - start, 1.0), 0.0, 1.0);
            } else {
                float tau = height_tau_layers(obs_y, ray_dir_y, start, cam_dist, l0_curve.xyz, l1_dissolve.xyz);
                if (curve == 1u) {
                    trans = exp(-tau * tau);
                } else {
                    trans = exp(-tau);
                }
            }
            trans = clamp(max(trans, inscatter_min_t.w), 0.0, 1.0);
            float fog_f = 1.0 - trans;
            float dissolve = clamp(fog_f * fog_f * l1_dissolve.w, 0.0, 1.0);
            vec3 horizon = mix(ground, sky, clamp(ray_dir_y * 0.5 + 0.5, 0.0, 1.0));
            vec3 base = mix(inscatter_min_t.rgb, horizon, dissolve);
            return vec4(base * fog_f, trans);
        }
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    if (gaussian_density > 0.0) {
        float fog_t = clamp(1.0 - exp(-gaussian_density * gaussian_density * cam_dist * cam_dist), 0.0, 1.0);
        vec3 fog_col = mix(ground, sky, 0.35);
        return vec4(fog_col * fog_t, 1.0 - fog_t);
    }
    return vec4(0.0, 0.0, 0.0, 1.0);
}
