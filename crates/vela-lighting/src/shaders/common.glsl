#pragma once
// Shared Vela lighting math helpers compiled into GLSL shaders.

#include "../../../../src/shaders/lighting.glsl"

// Separate emitter decay from the smooth range window. Keep this in sync
// with cluster::distance_attenuation for surfaces, froxels and ray marches.
float distance_attenuation(float d2, float ratio2, float decay, float window_exponent) {
    float w = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
    float window = w * w;
    if (window_exponent > 0.0) {
        window = pow(clamp(1.0 - ratio2, 0.0, 1.0), window_exponent);
    }
    float power = d2;
    if (decay != 2.0) {
        power = pow(max(d2, 1e-12), 0.5 * decay);
    }
    return window / max(power, 0.01);
}

// Low-discrepancy spatial hash with temporal phase modulation.
float spatial_noise(vec2 pixel, float frame_phase) {
    vec2 p = pixel + vec2(5.588238 * frame_phase);
    return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}

// Low 26 bits address the retained instance, independent of the LOD draw.
uint instance_row(uint draw) {
    return draw & 0x03FFFFFFu;
}

// Mesh split in bits 0..5, DAG exclusions in bits 8..23. Use the same
// stationary rank on every triangle of an instance, never the draw slot.
uint lod_code(uint draw, uint cluster_flags) {
    uint mask = (draw >> 26u) | ((cluster_flags >> 16u) << 8u);
    return (mask != 0u) ? (mask | (draw << 24u)) : 0u;
}

bool lod_visible(vec2 pixel, uint code) {
    if (code == 0u) {
        return true;
    }
    float seed = float(code >> 24u);
    uint split = code & 31u;
    if (split != 0u) {
        bool low = spatial_noise(pixel, seed) * 32.0 < float(split);
        if (low != ((code & 32u) != 0u)) {
            return false;
        }
    }
    // A second rank lets an authored transition contain a virtual one.
    if ((code & 0x00FFFF00u) != 0u) {
        uint rank = uint(spatial_noise(pixel.yx, seed) * 255.0);
        return rank >= ((code >> 8u) & 255u) && rank < 255u - ((code >> 16u) & 255u);
    }
    return true;
}

// Fast polynomial arccos over [-1, 1] (~9.0e-3 rad peak error).
float acos_fast(float in_x) {
    float x = clamp(in_x, -1.0, 1.0);
    float ax = abs(x);
    float r = (-0.156583 * ax + 1.5707963) * sqrt(max(0.0, 1.0 - ax));
    return (x < 0.0) ? (3.14159265 - r) : r;
}

// Convert Reverse-Z NDC depth (1 = near, 0 = far) to positive linear view depth.
float view_depth_from_ndc(float z_ndc, float near, float far, bool is_ortho) {
    float persp = (near * far) / max(z_ndc * (far - near) + near, 1e-7);
    float ortho = far - z_ndc * (far - near);
    return is_ortho ? ortho : persp;
}

// Reconstruct Vela right-handed view position (+X right, +Y up, -Z forward).
vec3 reconstruct_view_pos(vec2 uv, float view_depth, vec2 inv_focal, bool is_ortho) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float scale = is_ortho ? 1.0 : view_depth;
    return vec3(ndc.x * inv_focal.x * scale, ndc.y * inv_focal.y * scale, -view_depth);
}

// Build orthonormal rotation mapping unit vector `from_dir` to unit vector `to_dir`.
mat3 rotation_between(vec3 from_dir, vec3 to_dir) {
    float e = dot(from_dir, to_dir);
    if (abs(e) > 0.9997) {
        return mat3(
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, (e < 0.0) ? -1.0 : 1.0)
        );
    }
    vec3 v = cross(from_dir, to_dir);
    float h = 1.0 / (1.0 + e);
    float vx = v.x;
    float vy = v.y;
    float vz = v.z;
    return mat3(
        vec3(e + h * vx * vx, h * vx * vy + vz, h * vx * vz - vy),
        vec3(h * vx * vy - vz, e + h * vy * vy, h * vy * vz + vx),
        vec3(h * vx * vz + vy, h * vy * vz - vx, e + h * vz * vz)
    );
}

// Roughness-dependent specular occlusion so glossy surfaces retain grazing reflections.
float specular_ao(float nv, float ao, float rough) {
    return clamp(pow(max(nv + ao, 0.0), exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// Multi-bounce ambient occlusion approximation preserving colored inter-reflection.
vec3 ao_multibounce(float ao, vec3 albedo) {
    vec3 a = 2.0404 * albedo - 0.3324;
    vec3 b = -4.7951 * albedo + 0.6417;
    vec3 c = 2.7552 * albedo + 0.6903;
    return clamp(max(vec3(ao), ao * ((ao * a + b) * ao + c)), vec3(0.0), vec3(1.0));
}

struct BrdfSplit {
    vec3 diffuse;
    vec3 specular;
};

// Height-correlated Smith-GGX BRDF split into diffuse and specular components.
BrdfSplit eval_pbr_split(
    BrdfEnergy energy,
    vec3 f0,
    float rough,
    vec3 n,
    vec3 v,
    vec3 l
) {
    float nl = max(dot(n, l), 0.0);
    if (nl <= 0.0) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }
    vec3 sum_dir = v + l;
    vec3 h = sum_dir * inversesqrt(max(dot(sum_dir, sum_dir), 1e-20));
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float nh = clamp(dot(n, h), 0.0, 1.0);
    float a2 = rough * rough * rough * rough;
    // >= rough^4 (rough >= 0.08); no epsilon on its square: that clips the peak.
    float denom = (1.0 - nh * nh) + nh * nh * a2;
    float d = a2 / (3.14159265 * denom * denom);
    float smith = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2)
        + nv * sqrt(nl * nl * (1.0 - a2) + a2));
    float vh = 1.0 - clamp(dot(v, h), 0.0, 1.0);
    float vh2 = vh * vh;
    vec3 f = f0 + (vec3(1.0) - f0) * (vh2 * vh2 * vh);
    vec3 diff = energy.diffuse * (nl / 3.14159265);
    vec3 spec = f * energy.gain * (d * smith * nl);
    return BrdfSplit(diff, spec);
}

// Branchless octahedral unit-normal encoding to snorm16x2 (Cigolle et al. 2014).
uint pack_oct_normal(vec3 n) {
    float inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-7);
    vec2 oct = n.xy * inv_l1;
    if (n.z < 0.0) {
        oct = (vec2(1.0) - abs(oct.yx)) * vec2(
            (oct.x >= 0.0) ? 1.0 : -1.0,
            (oct.y >= 0.0) ? 1.0 : -1.0
        );
    }
    // The Metal prepass can write zero for packSnorm2x16, collapsing every
    // resolved normal to +Z. Keep the snorm16x2 ABI but pack explicitly.
    ivec2 xy = ivec2(round(oct * 32767.0));
    return (uint(xy.x) & 65535u) | (uint(xy.y) << 16u);
}

// Branchless octahedral unit-normal decoding from snorm16x2 (0 divisions, 1 inversesqrt).
vec3 unpack_oct_normal(uint packed) {
    vec2 oct = unpackSnorm2x16(packed);
    float nz = 1.0 - abs(oct.x) - abs(oct.y);
    float t = max(-nz, 0.0);
    return normalize(vec3(
        oct.x + ((oct.x >= 0.0) ? -t : t),
        oct.y + ((oct.y >= 0.0) ? -t : t),
        nz
    ));
}

struct Barycentrics1Rcp {
    vec3 lambda;
    vec3 ddx;
    vec3 ddy;
};

// Projective cross-product perspective-correct barycentrics & analytic screen-space derivatives
// using ONE single reciprocal (`1 / sum(e)` vs 4 reciprocals in NDC/w division formulations),
// singularity-free across the w = 0 near-clip plane.
Barycentrics1Rcp eval_barycentrics_1rcp(
    vec4 c0,
    vec4 c1,
    vec4 c2,
    vec2 ndc,
    vec2 inv_viewport
) {
    vec3 xc = vec3(c0.x, c1.x, c2.x);
    vec3 yc = vec3(c0.y, c1.y, c2.y);
    vec3 wc = vec3(c0.w, c1.w, c2.w);
    vec3 u = fma(-wc, vec3(ndc.x), xc);
    vec3 v = fma(-wc, vec3(ndc.y), yc);
    vec3 e = cross(u, v);
    float s = e.x + e.y + e.z;
    float inv_s = (abs(s) > 1e-20) ? (1.0 / s) : 0.0;
    vec3 lambda = e * inv_s;
    vec3 ex = -cross(wc, v);
    vec3 ey = cross(wc, u);
    float sx = ex.x + ex.y + ex.z;
    float sy = ey.x + ey.y + ey.z;
    vec3 ddx = (ex - lambda * sx) * (inv_s * 2.0 * inv_viewport.x);
    vec3 ddy = (ey - lambda * sy) * (inv_s * -2.0 * inv_viewport.y);
    return Barycentrics1Rcp(lambda, ddx, ddy);
}
