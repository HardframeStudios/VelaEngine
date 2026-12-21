#if defined(ENTRY_fragment) || defined(ENTRY_blend_fs) || defined(ENTRY_coverage) || defined(ENTRY_prepass_fs) || defined(ENTRY_coverage_fs)
#ifdef VELA_MATERIALS
layout(location = 7) in vec2 v_uv;
layout(set = 1, binding = 8) uniform texture2DArray base_maps;
#else
layout(location = 5) in vec2 v_uv;
layout(set = 1, binding = 0) uniform texture2DArray base_maps;
#endif
layout(location = 6) flat in uint v_map;
layout(set = 1, binding = 1) uniform sampler base_sampler;
struct SurfaceMaps {
    uvec4 layers;
#ifdef VELA_PARALLAX
    vec3 factors; // normal scale, AO strength, opacity
    uint extra;   // low 16 = cutoff unorm16, high 16 = parallax_scale unorm16 (0..0.25)
#else
    vec4 factors; // normal scale, AO strength, opacity, cutoff
#endif
};
layout(std430, set = 1, binding = 3) readonly buffer MaterialBuffer {
    SurfaceMaps materials[];
};

#ifdef VELA_BUCKETS
layout(set = 1, binding = 9) uniform texture2DArray base_extra;
#endif
#ifdef VELA_BUCKETS_4
layout(set = 1, binding = 13) uniform texture2DArray base_b2;
layout(set = 1, binding = 17) uniform texture2DArray base_b3;
#endif

float mat_cutoff(SurfaceMaps mat) {
#ifdef VELA_PARALLAX
    return float(mat.extra & 0xffffu) * (1.0 / 65535.0);
#else
    return mat.factors.w;
#endif
}

#ifdef VELA_PARALLAX
float mat_parallax(SurfaceMaps mat) {
    return float(mat.extra >> 16u) * (0.25 / 65535.0);
}
#endif

vec4 base_sample_uv(uint word, vec2 sample_uv, vec2 dx, vec2 dy) {
    uint layer = word & 0x3fffffffu;
    if (layer == 0u) { return vec4(1.0); }
#ifdef VELA_BUCKETS
    // A virtual layer is a square tile on slice zero. Clamp mip footprint to
    // keep filter taps strictly inside the tile while preserving hardware mips.
#ifdef VELA_BUCKETS_4
    uint shift = (layer >> 24u) & 15u;
    uint bcode = (layer >> 28u) & 3u;
#else
    uint shift = (layer >> 24u) & 31u;
    uint bcode = (layer & 0x20000000u) != 0u ? 2u : 0u;
#endif
    if (shift != 0u) {
        uvec2 size = uvec2(textureSize(base_maps, 0).xy);
        if (bcode == 2u) { size = uvec2(textureSize(base_extra, 0).xy); }
#ifdef VELA_BUCKETS_4
        else if (bcode == 1u) { size = uvec2(textureSize(base_b2, 0).xy); }
        else if (bcode == 3u) { size = uvec2(textureSize(base_b3, 0).xy); }
#endif
        uint tile = (layer & 0x00ffffffu) - 1u;
        uint side = 1u << shift;
        uint cols = max(1u, size.x / side);
        vec2 origin = vec2(uvec2(tile % cols, tile / cols) * side);
        vec2 fsize = vec2(size);
        vec2 tile_scale = vec2(float(side)) / fsize;
        vec2 tdx = dx * tile_scale;
        vec2 tdy = dy * tile_scale;
        float max_mip = max(float(shift) - 1.0, 0.0);
        float grad_px = max(length(tdx * fsize), length(tdy * fsize));
        float mip = clamp(log2(max(grad_px, 1.0)), 0.0, max_mip);
        float max_grad = exp2(max_mip);
        if (grad_px > max_grad && grad_px > 1e-6) {
            float s = max_grad / grad_px;
            tdx *= s;
            tdy *= s;
        }
        float pad = min(0.5 * exp2(mip), float(side) * 0.5 - 0.5);
        vec2 uv = (origin + clamp(fract(sample_uv) * float(side), vec2(pad), vec2(float(side) - pad))) / fsize;
        if (bcode == 2u) {
            return textureGrad(sampler2DArray(base_extra, base_sampler), vec3(uv, 0.0), tdx, tdy);
        }
#ifdef VELA_BUCKETS_4
        if (bcode == 1u) {
            return textureGrad(sampler2DArray(base_b2, base_sampler), vec3(uv, 0.0), tdx, tdy);
        }
        if (bcode == 3u) {
            return textureGrad(sampler2DArray(base_b3, base_sampler), vec3(uv, 0.0), tdx, tdy);
        }
#endif
        return textureGrad(sampler2DArray(base_maps, base_sampler), vec3(uv, 0.0), tdx, tdy);
    }
#ifdef VELA_BUCKETS_4
    float idx = float((layer & 0x0fffffffu) - 1u);
    if (bcode == 2u) {
        return textureGrad(sampler2DArray(base_extra, base_sampler), vec3(sample_uv, idx), dx, dy);
    }
    if (bcode == 1u) {
        return textureGrad(sampler2DArray(base_b2, base_sampler), vec3(sample_uv, idx), dx, dy);
    }
    if (bcode == 3u) {
        return textureGrad(sampler2DArray(base_b3, base_sampler), vec3(sample_uv, idx), dx, dy);
    }
#else
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(base_extra, base_sampler), vec3(sample_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy);
    }
#endif
#endif
    return textureGrad(sampler2DArray(base_maps, base_sampler), vec3(sample_uv, float(layer - 1u)), dx, dy);
}

vec4 base_sample(uint word, vec2 dx, vec2 dy) {
    return base_sample_uv(word, v_uv, dx, dy);
}

float coverage_alpha(SurfaceMaps mat, float alpha) {
    uint mode = mat.layers.x >> 30u;
    float opacity = alpha * mat.factors.z;
    if (mode == 1u && opacity < mat_cutoff(mat)) { discard; }
    return mode == 2u ? opacity : 1.0;
}
#endif

#if defined(ENTRY_fragment) || defined(ENTRY_blend_fs) || defined(ENTRY_prepass_fs)
layout(set = 1, binding = 4) uniform texture2DArray normal_maps;
layout(set = 1, binding = 5) uniform texture2DArray orm_maps;
layout(set = 1, binding = 6) uniform texture2DArray emissive_maps;
#ifdef VELA_BUCKETS
layout(set = 1, binding = 10) uniform texture2DArray normal_extra;
layout(set = 1, binding = 11) uniform texture2DArray orm_extra;
layout(set = 1, binding = 12) uniform texture2DArray emissive_extra;
#endif
#ifdef VELA_BUCKETS_4
layout(set = 1, binding = 14) uniform texture2DArray normal_b2;
layout(set = 1, binding = 15) uniform texture2DArray orm_b2;
layout(set = 1, binding = 16) uniform texture2DArray emissive_b2;
layout(set = 1, binding = 18) uniform texture2DArray normal_b3;
layout(set = 1, binding = 19) uniform texture2DArray orm_b3;
layout(set = 1, binding = 20) uniform texture2DArray emissive_b3;
#endif

vec4 orm_sample_rgba(uint layer, vec2 sample_uv, vec2 dx, vec2 dy) {
#ifdef VELA_BUCKETS_4
    uint bcode = (layer >> 28u) & 3u;
    float idx = float((layer & 0x0fffffffu) - 1u);
    if (bcode == 2u) { return textureGrad(sampler2DArray(orm_extra, base_sampler), vec3(sample_uv, idx), dx, dy); }
    if (bcode == 1u) { return textureGrad(sampler2DArray(orm_b2, base_sampler), vec3(sample_uv, idx), dx, dy); }
    if (bcode == 3u) { return textureGrad(sampler2DArray(orm_b3, base_sampler), vec3(sample_uv, idx), dx, dy); }
#elif defined(VELA_BUCKETS)
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(orm_extra, base_sampler), vec3(sample_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy);
    }
#endif
    return textureGrad(sampler2DArray(orm_maps, base_sampler), vec3(sample_uv, float(layer - 1u)), dx, dy);
}

vec3 orm_sample_uv(uint layer, vec2 sample_uv, vec2 dx, vec2 dy) {
    return orm_sample_rgba(layer, sample_uv, dx, dy).rgb;
}

vec3 orm_sample(uint layer, vec2 dx, vec2 dy) {
    return orm_sample_uv(layer, v_uv, dx, dy);
}

vec3 emissive_sample_uv(uint layer, vec2 sample_uv, vec2 dx, vec2 dy) {
#ifdef VELA_BUCKETS_4
    uint bcode = (layer >> 28u) & 3u;
    float idx = float((layer & 0x0fffffffu) - 1u);
    if (bcode == 2u) { return textureGrad(sampler2DArray(emissive_extra, base_sampler), vec3(sample_uv, idx), dx, dy).rgb; }
    if (bcode == 1u) { return textureGrad(sampler2DArray(emissive_b2, base_sampler), vec3(sample_uv, idx), dx, dy).rgb; }
    if (bcode == 3u) { return textureGrad(sampler2DArray(emissive_b3, base_sampler), vec3(sample_uv, idx), dx, dy).rgb; }
#elif defined(VELA_BUCKETS)
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(emissive_extra, base_sampler), vec3(sample_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy).rgb;
    }
#endif
    return textureGrad(sampler2DArray(emissive_maps, base_sampler), vec3(sample_uv, float(layer - 1u)), dx, dy).rgb;
}

vec3 emissive_sample(uint layer, vec2 dx, vec2 dy) {
    return emissive_sample_uv(layer, v_uv, dx, dy);
}

vec3 normal_sample_uv(uint layer, vec2 sample_uv, vec2 dx, vec2 dy) {
#ifdef VELA_BUCKETS_4
    uint bcode = (layer >> 28u) & 3u;
    float idx = float((layer & 0x0fffffffu) - 1u);
    if (bcode == 2u) { return textureGrad(sampler2DArray(normal_extra, base_sampler), vec3(sample_uv, idx), dx, dy).rgb; }
    if (bcode == 1u) { return textureGrad(sampler2DArray(normal_b2, base_sampler), vec3(sample_uv, idx), dx, dy).rgb; }
    if (bcode == 3u) { return textureGrad(sampler2DArray(normal_b3, base_sampler), vec3(sample_uv, idx), dx, dy).rgb; }
#elif defined(VELA_BUCKETS)
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(normal_extra, base_sampler), vec3(sample_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy).rgb;
    }
#endif
    return textureGrad(sampler2DArray(normal_maps, base_sampler), vec3(sample_uv, float(layer - 1u)), dx, dy).rgb;
}

vec3 normal_sample(uint layer, vec2 dx, vec2 dy) {
    return normal_sample_uv(layer, v_uv, dx, dy);
}

#ifdef VELA_PARALLAX
// Offset-limited adaptive Parallax Occlusion Mapping sampling height from `orm.a`
// with grazing/mip fade, zero-extra-fetch secant interpolation, and 1-tap refinement.
vec2 parallax_uv(SurfaceMaps mat, vec2 uv, vec3 n, vec3 view_dir, vec3 px, vec3 py, vec2 dx, vec2 dy) {
    float pscale = mat_parallax(mat);
    if (pscale <= 1e-5 || mat.layers.z == 0u) { return uv; }
    float nv = dot(n, view_dir);
    if (nv <= 1e-3) { return uv; }
    float det = dx.x * dy.y - dy.x * dx.y;
    if (abs(det) <= 1e-20) { return uv; }
    float grazing = smoothstep(0.0, 0.15, nv);
    float mip_fade = 1.0 - smoothstep(0.02, 0.08, max(length(dx), length(dy)));
    float eff = pscale * grazing * mip_fade;
    if (eff <= 1e-5) { return uv; }

    vec3 t = (px * dy.y - py * dx.y) * sign(det);
    t -= n * dot(n, t);
    if (dot(t, t) < 1e-30) { return uv; }
    t = normalize(t);
    vec3 b = cross(n, t);
    b *= sign(dot(b, (py * dx.x - px * dy.x) * sign(det)));

    vec2 v_ts = vec2(dot(view_dir, t), dot(view_dir, b));
    vec2 max_offset = (v_ts / (nv + 0.15)) * eff;
    int steps = int(mix(16.0, 6.0, clamp(nv, 0.0, 1.0)));
    float layer_step = 1.0 / float(steps);
    vec2 uv_step = max_offset * layer_step;

    vec2 cur_uv = uv;
    float cur_depth = 0.0;
    float cur_h = 1.0 - orm_sample_rgba(mat.layers.z, cur_uv, dx, dy).a;
    float prev_h = cur_h;
    float prev_depth = 0.0;
    for (int i = 0; i < 16; ++i) {
        if (i >= steps || cur_depth >= cur_h) { break; }
        prev_h = cur_h;
        prev_depth = cur_depth;
        cur_uv -= uv_step;
        cur_depth += layer_step;
        cur_h = 1.0 - orm_sample_rgba(mat.layers.z, cur_uv, dx, dy).a;
    }
    float after = cur_h - cur_depth;
    float before = prev_h - prev_depth;
    float weight = clamp(after / min(after - before, -1e-5), 0.0, 1.0);
    vec2 hit_uv = cur_uv + uv_step * weight;
    // 1-tap Regula-Falsi refinement for crisp silhouettes at low step counts.
    float mid_depth = mix(cur_depth, prev_depth, weight);
    float mid_h = 1.0 - orm_sample_rgba(mat.layers.z, hit_uv, dx, dy).a;
    float refine = clamp((mid_h - mid_depth) / max(abs(after - before), 1e-4), -0.5, 0.5);
    // Increasing depth moves along -uv_step. Keep the corrected sample
    // between the last two steps even near steep height discontinuities.
    return cur_uv + uv_step * clamp(weight - refine * 0.5, 0.0, 1.0);
}
#endif

// Differentiate before any discard. Project dP/du onto the interpolated
// tangent plane; use dP/dv to retain handedness on mirrored UV islands.
vec3 mapped_normal_uv(SurfaceMaps mat, vec2 sample_uv, vec3 n, vec3 px, vec3 py, vec2 dx, vec2 dy) {
    uint layer = mat.layers.y & 0x7fffffffu;
    float det = dx.x * dy.y - dy.x * dx.y;
    if (layer == 0u || det == 0.0 || mat.factors.x == 0.0) { return n; }
    vec3 t = (px * dy.y - py * dx.y) * sign(det);
    t -= n * dot(n, t);
    if (dot(t, t) < 1e-30) { return n; }
    t = normalize(t);
    vec3 b = cross(n, t);
    b *= sign(dot(b, (py * dx.x - px * dy.x) * sign(det)));
    vec3 local = normal_sample_uv(layer, sample_uv, dx, dy) * 2.0 - 1.0;
    if ((mat.layers.y >> 31u) != 0u) {
        local.z = sqrt(max(0.0, 1.0 - dot(local.xy, local.xy)));
    }
    vec3 world = (t * local.x + b * local.y) * mat.factors.x + n * local.z;
    return dot(world, world) > 1e-12 ? normalize(world) : n;
}

vec3 mapped_normal(SurfaceMaps mat, vec3 n, vec3 px, vec3 py, vec2 dx, vec2 dy) {
    return mapped_normal_uv(mat, v_uv, n, px, py, dx, dy);
}
#endif
