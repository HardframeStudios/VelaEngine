#pragma once
// Reusable binding-free height-ray intersection & self-shadowing helpers.
// Samples height via `dot(textureGrad(sampler2D(tex, samp), uv, dx, dy), channel)`
// so callers can pass RGBA16F `.r`, packed ORM `.a`, or any custom channel mask.

// Tangent-space UV span across the full `[0, 1]` height range for an offset-limited
// tangent-space ray `ray_ts` (`ray_ts.z > 0` points out of the surface).
vec2 height_ray_span(vec3 ray_ts, float scale) {
    return (ray_ts.xy / max(ray_ts.z + 0.15, 1.0e-4)) * scale;
}

// March a tangent-space ray into a heightfield (`height = 1` top, `0` bottom) using
// linear coarse stepping, secant interpolation, and 1-tap Regula-Falsi refinement.
// Returns the crossing depth in `[0.0, 1.0]`; hit UV is `uv - height_ray_span(ray_ts, scale) * depth`.
float height_ray_depth(
    texture2D height_tex,
    sampler height_samp,
    vec4 channel,
    vec2 uv,
    vec2 dx,
    vec2 dy,
    vec3 ray_ts,
    float scale,
    int max_steps
) {
    if (scale <= 1.0e-5 || ray_ts.z <= 1.0e-3 || max_steps <= 0) {
        return 0.0;
    }
    int steps = clamp(max_steps, 1, 64);
    vec2 span = height_ray_span(ray_ts, scale);
    float layer_step = 1.0 / float(steps);
    vec2 uv_step = span * layer_step;

    vec2 cur_uv = uv;
    float cur_depth = 0.0;
    float cur_h = 1.0 - clamp(
        dot(textureGrad(sampler2D(height_tex, height_samp), cur_uv, dx, dy), channel),
        0.0,
        1.0
    );
    float prev_h = cur_h;
    float prev_depth = 0.0;
    for (int i = 0; i < 64; ++i) {
        if (i >= steps || cur_depth >= cur_h) {
            break;
        }
        prev_h = cur_h;
        prev_depth = cur_depth;
        cur_uv -= uv_step;
        cur_depth += layer_step;
        cur_h = 1.0 - clamp(
            dot(textureGrad(sampler2D(height_tex, height_samp), cur_uv, dx, dy), channel),
            0.0,
            1.0
        );
    }
    float after = cur_h - cur_depth;
    float before = prev_h - prev_depth;
    float weight = clamp(after / min(after - before, -1.0e-5), 0.0, 1.0);
    float mid_depth = mix(cur_depth, prev_depth, weight);
    vec2 hit_uv = uv - span * mid_depth;
    float mid_h = 1.0 - clamp(
        dot(textureGrad(sampler2D(height_tex, height_samp), hit_uv, dx, dy), channel),
        0.0,
        1.0
    );
    float refine = clamp((mid_h - mid_depth) / max(abs(after - before), 1.0e-4), -0.5, 0.5);
    return clamp(mix(cur_depth, prev_depth, clamp(weight - refine * 0.5, 0.0, 1.0)), 0.0, 1.0);
}

// March a tangent-space ray and return `vec3(hit_uv.x, hit_uv.y, crossing_depth)`.
vec3 height_ray_march(
    texture2D height_tex,
    sampler height_samp,
    vec4 channel,
    vec2 uv,
    vec2 dx,
    vec2 dy,
    vec3 ray_ts,
    float scale,
    int max_steps
) {
    float depth = height_ray_depth(
        height_tex,
        height_samp,
        channel,
        uv,
        dx,
        dy,
        ray_ts,
        scale,
        max_steps
    );
    return vec3(uv - height_ray_span(ray_ts, scale) * depth, depth);
}

// Soft self-shadow visibility in `[0.0, 1.0]` marching from `(hit_uv, start_depth)` toward
// tangent-space light vector `light_ts` (`light_ts.z > 0` above surface) for directional or point lights.
float height_ray_shadow(
    texture2D height_tex,
    sampler height_samp,
    vec4 channel,
    vec2 hit_uv,
    float start_depth,
    vec2 dx,
    vec2 dy,
    vec3 light_ts,
    float scale,
    int max_steps
) {
    if (light_ts.z <= 1.0e-3) {
        return 0.0;
    }
    if (scale <= 1.0e-5 || start_depth <= 1.0e-4 || max_steps <= 0) {
        return 1.0;
    }
    int steps = clamp(max_steps, 1, 32);
    vec2 span = height_ray_span(light_ts, scale);
    float layer_step = start_depth / float(steps);
    vec2 uv_step = span * layer_step;
    float cur_depth = start_depth - layer_step;
    vec2 cur_uv = hit_uv + uv_step;
    float occlusion = 0.0;
    for (int i = 1; i <= 32; ++i) {
        if (i > steps || cur_depth <= 0.0) {
            break;
        }
        float sample_depth = 1.0 - clamp(
            dot(textureGrad(sampler2D(height_tex, height_samp), cur_uv, dx, dy), channel),
            0.0,
            1.0
        );
        float pen = (cur_depth - sample_depth) * (float(i) / float(steps));
        occlusion = max(occlusion, pen);
        cur_depth -= layer_step;
        cur_uv += uv_step;
    }
    return clamp(1.0 - occlusion * 4.0, 0.0, 1.0);
}
