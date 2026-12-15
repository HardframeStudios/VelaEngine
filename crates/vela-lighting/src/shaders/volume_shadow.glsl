#pragma once
// The low nibble selects static layers, the high nibble active ones. On a
// cache hit movers still occlude the light, just as in the surface pass.
float volume_shadow(uint cascade, vec3 uvw, uint layers) {
    if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) {
        return 1.0;
    }
    vec4 lookup = vec4(uvw.xy, float(cascade), uvw.z);
    uint bit = 1u << cascade;
    float vis = 1.0;
    if ((layers & bit) != 0u) {
        vis = texture(sampler2DArrayShadow(static_shadow_array, shadow_sampler), lookup);
    }
    if (vis > 0.0 && (layers & (bit << 4u)) != 0u) {
        vis = min(vis, texture(sampler2DArrayShadow(shadow_array, shadow_sampler), lookup));
    }
    return vis;
}
