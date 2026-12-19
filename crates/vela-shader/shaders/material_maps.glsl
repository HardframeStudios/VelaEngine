#if defined(ENTRY_fragment) || defined(ENTRY_coverage) || defined(ENTRY_prepass_fs) || defined(ENTRY_coverage_fs)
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
    vec4 factors; // normal scale, AO strength, opacity, cutoff
};
layout(std430, set = 1, binding = 3) readonly buffer MaterialBuffer {
    SurfaceMaps materials[];
};

#ifdef VELA_BUCKETS
layout(set = 1, binding = 9) uniform texture2DArray base_extra;
#endif

vec4 base_sample(uint word, vec2 dx, vec2 dy) {
    uint layer = word & 0x3fffffffu;
    if (layer == 0u) { return vec4(1.0); }
#ifdef VELA_BUCKETS
    // A virtual layer is a square tile on slice zero. Clamp the bilinear
    // footprint to texel centers; adjacent slots can belong to unrelated maps.
    uint shift = (layer >> 24u) & 31u;
    if (shift != 0u) {
        bool extra = (layer & 0x20000000u) != 0u;
        uvec2 size = uvec2(extra ? textureSize(base_extra, 0).xy : textureSize(base_maps, 0).xy);
        uint tile = (layer & 0x00ffffffu) - 1u;
        uint side = 1u << shift;
        uint cols = max(1u, size.x / side);
        vec2 origin = vec2(uvec2(tile % cols, tile / cols) * side);
        vec2 uv = (origin + clamp(fract(v_uv) * float(side), vec2(0.5), vec2(float(side)-0.5))) / vec2(size);
        if (extra) {
            return textureLod(sampler2DArray(base_extra, base_sampler), vec3(uv, 0.0), 0.0);
        }
        return textureLod(sampler2DArray(base_maps, base_sampler), vec3(uv, 0.0), 0.0);
    }
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(base_extra, base_sampler), vec3(v_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy);
    }
#endif
    return textureGrad(sampler2DArray(base_maps, base_sampler), vec3(v_uv, float(layer - 1u)), dx, dy);
}

float coverage_alpha(SurfaceMaps mat, float alpha) {
    uint mode = mat.layers.x >> 30u;
    float opacity = alpha * mat.factors.z;
    if (mode == 1u && opacity < mat.factors.w) { discard; }
    return mode == 2u ? opacity : 1.0;
}
#endif

#if defined(ENTRY_fragment) || defined(ENTRY_prepass_fs)
layout(set = 1, binding = 4) uniform texture2DArray normal_maps;
layout(set = 1, binding = 5) uniform texture2DArray orm_maps;
layout(set = 1, binding = 6) uniform texture2DArray emissive_maps;
#ifdef VELA_BUCKETS
layout(set = 1, binding = 10) uniform texture2DArray normal_extra;
layout(set = 1, binding = 11) uniform texture2DArray orm_extra;
layout(set = 1, binding = 12) uniform texture2DArray emissive_extra;
#endif

vec3 orm_sample(uint layer, vec2 dx, vec2 dy) {
#ifdef VELA_BUCKETS
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(orm_extra, base_sampler), vec3(v_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy).rgb;
    }
#endif
    return textureGrad(sampler2DArray(orm_maps, base_sampler), vec3(v_uv, float(layer - 1u)), dx, dy).rgb;
}

vec3 emissive_sample(uint layer, vec2 dx, vec2 dy) {
#ifdef VELA_BUCKETS
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(emissive_extra, base_sampler), vec3(v_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy).rgb;
    }
#endif
    return textureGrad(sampler2DArray(emissive_maps, base_sampler), vec3(v_uv, float(layer - 1u)), dx, dy).rgb;
}

vec3 normal_sample(uint layer, vec2 dx, vec2 dy) {
#ifdef VELA_BUCKETS
    if ((layer & 0x20000000u) != 0u) {
        return textureGrad(sampler2DArray(normal_extra, base_sampler), vec3(v_uv, float((layer & 0x1fffffffu) - 1u)), dx, dy).rgb;
    }
#endif
    return textureGrad(sampler2DArray(normal_maps, base_sampler), vec3(v_uv, float(layer - 1u)), dx, dy).rgb;
}

// Differentiate before any discard. Project dP/du onto the interpolated
// tangent plane; use dP/dv to retain handedness on mirrored UV islands.
vec3 mapped_normal(SurfaceMaps mat, vec3 n, vec3 px, vec3 py, vec2 dx, vec2 dy) {
    uint layer = mat.layers.y & 0x7fffffffu;
    float det = dx.x * dy.y - dy.x * dx.y;
    if (layer == 0u || det == 0.0 || mat.factors.x == 0.0) { return n; }
    vec3 t = (px * dy.y - py * dx.y) * sign(det);
    t -= n * dot(n, t);
    if (dot(t, t) < 1e-30) { return n; }
    t = normalize(t);
    vec3 b = cross(n, t);
    b *= sign(dot(b, (py * dx.x - px * dy.x) * sign(det)));
    vec3 local = normal_sample(layer, dx, dy) * 2.0 - 1.0;
    if ((mat.layers.y >> 31u) != 0u) {
        local.z = sqrt(max(0.0, 1.0 - dot(local.xy, local.xy)));
    }
    vec3 world = (t * local.x + b * local.y) * mat.factors.x + n * local.z;
    return dot(world, world) > 1e-12 ? normalize(world) : n;
}
#endif
