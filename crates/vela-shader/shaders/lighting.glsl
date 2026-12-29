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

// Projected 1D GGX slope CDF: 0.5 * (1 + x / sqrt(x^2 + alpha^2)).
// For reflected-direction elevation (as in `specular_sky_weight`), pass `alpha = 1.6 * rough * rough`.
float ggx_cdf(float x, float alpha) {
    float a = max(alpha, 0.0);
    if (a <= 1.0e-6) {
        return (x > 0.0) ? 1.0 : ((x < 0.0) ? 0.0 : 0.5);
    }
    return 0.5 + 0.5 * (x * inversesqrt(x * x + a * a));
}

// Projected 1D GGX weight integrated over `[center - half_width, center + half_width]`.
// Uses an exact cancellation-free rationalized difference when both endpoints share a sign,
// preserving full FP32 accuracy for sharp specular lobes filtering finite bright windows/mullions.
float ggx_interval(float center, float half_width, float alpha) {
    float h = max(half_width, 0.0);
    if (h <= 0.0) {
        return 0.0;
    }
    float hi = center + h;
    float lo = center - h;
    float a = max(alpha, 0.0);
    float a2 = a * a;
    if (a2 <= 1.0e-12) {
        if (hi > 0.0 && lo < 0.0) {
            return 1.0;
        }
        return (hi == 0.0 || lo == 0.0) ? 0.5 : 0.0;
    }
    float s_hi = sqrt(hi * hi + a2);
    float s_lo = sqrt(lo * lo + a2);
    if (hi * lo > 0.0) {
        float denom = s_hi * s_lo * (abs(hi) * s_lo + abs(lo) * s_hi);
        return clamp((2.0 * a2 * abs(center) * h) / max(denom, 1.0e-30), 0.0, 1.0);
    }
    return clamp(0.5 * (hi / s_hi - lo / s_lo), 0.0, 1.0);
}

// Projected 2D GGX rectangle integral with independently filtered axes `(alpha.x, alpha.y)`.
float ggx_rect_integral(vec2 center, vec2 half_size, vec2 alpha) {
    return ggx_interval(center.x, half_size.x, alpha.x)
        * ggx_interval(center.y, half_size.y, alpha.y);
}

// Projected 2D GGX rectangle minus an inner/negative rectangle (e.g. sash rail / mullion bar),
// intersecting analytically against the outer rectangle before subtraction.
float ggx_rect_subtract(
    vec2 outer_center,
    vec2 outer_half,
    vec2 inner_center,
    vec2 inner_half,
    vec2 alpha
) {
    float outer_w = ggx_rect_integral(outer_center, outer_half, alpha);
    vec2 oh = max(outer_half, vec2(0.0));
    vec2 ih = max(inner_half, vec2(0.0));
    vec2 i_min = max(outer_center - oh, inner_center - ih);
    vec2 i_max = min(outer_center + oh, inner_center + ih);
    vec2 cut_half = max((i_max - i_min) * 0.5, vec2(0.0));
    if (cut_half.x <= 0.0 || cut_half.y <= 0.0) {
        return outer_w;
    }
    vec2 cut_center = (i_min + i_max) * 0.5;
    return max(outer_w - ggx_rect_integral(cut_center, cut_half, alpha), 0.0);
}

// Anti-aliased signed half-plane coverage `[0, 1]` (`signed_dist > 0` inside) over filter width `fw`
// (pass `fwidth(signed_dist)` in fragment shaders). Stage-safe: uses no implicit derivatives.
float signed_coverage(float signed_dist, float filter_width) {
    float fw = max(filter_width, 1.0e-6);
    return clamp(0.5 + signed_dist / fw, 0.0, 1.0);
}

// Exact 1D box-filtered coverage of `[lo_edge, hi_edge]` for subpixel rims, drying fronts, and wet grout.
float signed_interval_coverage(float signed_dist, float lo_edge, float hi_edge, float filter_width) {
    float fw = max(filter_width, 1.0e-6);
    float half_fw = 0.5 * fw;
    float lo = max(lo_edge, signed_dist - half_fw);
    float hi = min(hi_edge, signed_dist + half_fw);
    return max(hi - lo, 0.0) / fw;
}

// Symmetric subpixel rim / grout line coverage centered at `signed_dist == 0` with width `2 * half_width`.
float signed_rim_coverage(float signed_dist, float half_width, float filter_width) {
    float h = max(half_width, 0.0);
    return signed_interval_coverage(signed_dist, -h, h, filter_width);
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
