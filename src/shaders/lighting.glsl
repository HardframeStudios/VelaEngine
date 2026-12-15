#pragma once

// Match the software backend. Work in linear RGB until the sRGB target.
vec3 tonemap(vec3 radiance) {
    vec3 c = max(radiance, vec3(0.0));
    return (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
}

// Karis analytical GGX split-sum directional albedo fit (F0 * ab.x + ab.y).
vec2 env_brdf_approx(float nv, float rough) {
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return clamp(vec2(-1.04, 1.04) * a004 + r.zw, vec2(0.0), vec2(1.0));
}
