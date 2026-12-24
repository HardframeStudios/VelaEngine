#pragma once
const uint STATIC_SHADOW_LAYER = 4u;

// The cached page is padded and may use a slightly older sun basis. Always
// project into each depth array with the exact transform used for its draw.
vec3 volume_uvz(mat4 vp, vec3 world_p) {
    vec3 sc = (vp * vec4(world_p, 1.0)).xyz;
    return vec3(sc.xy * vec2(0.5, -0.5) + 0.5, sc.z);
}

bool in_shadow_page(vec3 uvw) {
    return all(greaterThanEqual(uvw, vec3(0.0))) && all(lessThanEqual(uvw, vec3(1.0)));
}

float volume_shadow(uint cascade, vec3 cached, vec3 live, uint layers) {
    uint bit = 1u << cascade;
    float vis = 1.0;
    if ((layers & bit) != 0u && in_shadow_page(cached)) {
        vec4 lookup = vec4(cached.xy, float(cascade + STATIC_SHADOW_LAYER), cached.z);
        vis = texture(sampler2DArrayShadow(shadow_array, shadow_sampler), lookup);
    }
    if (vis > 0.0 && (layers & (bit << 4u)) != 0u && in_shadow_page(live)) {
        vec4 lookup = vec4(live.xy, float(cascade), live.z);
        vis = min(vis, texture(sampler2DArrayShadow(shadow_array, shadow_sampler), lookup));
    }
    return vis;
}
