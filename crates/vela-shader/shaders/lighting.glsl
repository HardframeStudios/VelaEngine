#pragma once

// Match the software backend. Work in linear RGB until the sRGB target.
vec3 tonemap(vec3 radiance) {
    vec3 c = max(radiance, vec3(0.0));
    return (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
}

// Karis analytical GGX split-sum directional albedo fit (F0 * ab.x + ab.y).
vec2 karis_approx(float nv, float rough) {
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return clamp(vec2(-1.04, 1.04) * a004 + r.zw, vec2(0.0), vec2(1.0));
}

// Single-scatter DFG = F0 * A + B for correlated Smith GGX, alpha = rough^2.
// Fit 1-(A+B) and B separately; see vela-shader/src/ggx.rs for quadrature and fit domain.
vec2 env_brdf_approx(float m, float r) {
    float x = sqrt(m);
    float m2 = m * m;
    float m3 = m2 * m;
    float a = r * r;
    float a2 = a * a;
    float loss_num = m * a2 * (0.0009550482 + x * (0.04361319 + r * (0.02689388 + 0.09557713 * m2))
        + a2 * (0.07216771 + 0.2860915 * x * r + 0.1683745 * a));
    float loss_den = 0.07274718 * x * m3 + a2 * (0.2099944 * x * m
        + a * (0.005873079 + x * (0.1696892 + 0.1063894 * r))
        + a2 * (0.1869936 * m2 + a * (0.02473659 + 0.2234005 * m)));
    float white = 1.0 - loss_num / loss_den;

    float bias_num = m3 * (0.8764366 + m * (-2.12494 + 1.301505 * m))
        + a * m * (-0.0003370932 + m * (0.8049827 - 1.610444 * m2))
        + a2 * (-0.0001906787 + x * (0.02211709 + 3.094427 * m) + m * (1.354526 - 1.13695 * m2)
            + a * (0.1426886 - m * (0.1485345 + 2.746858 * m) + 0.06083396 * a2));
    float bias_den = m3 * (0.8290852 + 1.969716 * m + 2.776591 * m3)
        + a * m2 * (1.137767 + 59.86308 * m3)
        + a2 * (m * (1.888024 + 39.70258 * m)
            + a * (0.1716111 + 20.66135 * m + 496.8107 * m3)
            + a2 * (1.734236 + m * (44.44611 + 323.1017 * m) + 2.477593 * a));
    float bias = clamp((1.0 - m) * bias_num / bias_den, 0.0, white);
    return vec2(white - bias, bias);
}

// A projected GGX slope has CDF 0.5 * (1 + y / sqrt(y^2 + width^2)).
// Broaden the horizon with roughness, then approach cosine weighting as
// the lobe spreads. Horizontal surfaces see exactly one hemisphere.
float specular_sky_weight(float ny, float ry, float rough) {
    float a = rough * rough;
    float width = 1.6 * a;
    float lobe = ry * inversesqrt(ry * ry + width * width);
    // Only bias a tilted mirror near the horizon: far from the limb its
    // reflected direction alone chooses which hemisphere is visible.
    float tilt = min(ny * ny, 1.0);
    float support = tilt * tilt * width * width / (width * width + (1.0 - tilt) * ry * ry);
    return 0.5 + 0.5 * mix(lobe, ny, mix(support, 1.0, a * a));
}

// Turquin multiscatter gain is one for F0=0 and restores the entire
// single-scatter deficit for a white metal. Charge that compensated
// reflectance to the diffuse budget only once, outside the light loop.
struct BrdfEnergy {
    vec3 diffuse;
    vec3 specular;
    vec3 gain;
};

BrdfEnergy brdf_energy(vec3 albedo, vec3 f0, float nv, float rough) {
    vec2 ab = env_brdf_approx(nv, rough);
    vec3 gain = vec3(1.0) + f0 * (1.0 / (ab.x + ab.y) - 1.0);
    vec3 spec = min((f0 * ab.x + vec3(ab.y)) * gain, vec3(1.0));
    return BrdfEnergy(albedo * (vec3(1.0) - spec), spec, gain);
}
