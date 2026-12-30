#version 450

#ifdef ENTRY_vs
void main() {
    vec2 p = vec2(float((gl_VertexIndex & 1) << 2) - 1.0, float((gl_VertexIndex & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
#endif

#ifdef ENTRY_fs
layout(set = 0, binding = 0) uniform texture2D src_tex;
layout(location = 0) out vec4 o_color;

// 0 = linear box (or hardware sRGB attachment/view)
// 1 = manual sRGB decode -> linear box -> sRGB encode (for UNORM storage with sRGB sampled view)
// 2 = tangent-space normal RGBA (decode *2-1, box, renormalize)
// 3 = tangent-space normal RG (reconstruct +Z, box, renormalize)
// 4 = ORM energy-preserving (AO/metal/height linear, roughness via r^4 variance average)
layout(constant_id = 0) const uint MIP_MODE = 0u;

vec3 srgb_to_linear_vec(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(hi, lo, lessThanEqual(c, vec3(0.04045)));
}

vec3 linear_to_srgb_vec(vec3 c) {
    vec3 cl = clamp(c, vec3(0.0), vec3(1.0));
    vec3 lo = cl * 12.92;
    vec3 hi = 1.055 * pow(max(cl, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, lessThanEqual(cl, vec3(0.0031308)));
}

vec4 decode_tap(vec4 raw) {
    if (MIP_MODE == 1u) {
        return vec4(srgb_to_linear_vec(raw.rgb), raw.a);
    }
    if (MIP_MODE == 2u) {
        vec3 n = raw.rgb * 2.0 - 1.0;
        float len2 = dot(n, n);
        n = (len2 > 1e-12) ? (n * inversesqrt(len2)) : vec3(0.0, 0.0, 1.0);
        return vec4(n, raw.a);
    }
    if (MIP_MODE == 3u) {
        vec2 xy = raw.rg * 2.0 - 1.0;
        float z = sqrt(max(1.0 - dot(xy, xy), 0.0));
        return vec4(xy, z, raw.a);
    }
    if (MIP_MODE == 4u) {
        float r2 = raw.g * raw.g;
        return vec4(raw.r, r2 * r2, raw.b, raw.a);
    }
    return raw;
}

vec4 encode_out(vec4 acc) {
    if (MIP_MODE == 1u) {
        return vec4(linear_to_srgb_vec(acc.rgb), clamp(acc.a, 0.0, 1.0));
    }
    if (MIP_MODE == 2u || MIP_MODE == 3u) {
        float len2 = dot(acc.xyz, acc.xyz);
        vec3 n = (len2 > 1e-12) ? (acc.xyz * inversesqrt(len2)) : vec3(0.0, 0.0, 1.0);
        return vec4(n * 0.5 + 0.5, clamp(acc.a, 0.0, 1.0));
    }
    if (MIP_MODE == 4u) {
        float r = sqrt(sqrt(max(acc.g, 0.0)));
        return clamp(vec4(acc.r, r, acc.b, acc.a), vec4(0.0), vec4(1.0));
    }
    return acc;
}

void main() {
    ivec2 src_size = textureSize(src_tex, 0);
    ivec2 dst_size = max(ivec2(1), src_size >> 1);
    ivec2 dst_px = clamp(ivec2(gl_FragCoord.xy), ivec2(0), dst_size - ivec2(1));
    ivec2 max_src = src_size - ivec2(1);

    // Exact polyphase box weights for both even (2-tap) and odd (3-tap) source extents.
    bool odd_x = (src_size.x > 1) && ((src_size.x & 1) != 0);
    bool odd_y = (src_size.y > 1) && ((src_size.y & 1) != 0);
    float inv_sx = 1.0 / float(src_size.x);
    float inv_sy = 1.0 / float(src_size.y);

    float wx0 = odd_x ? float(dst_size.x - dst_px.x) * inv_sx : ((src_size.x > 1) ? 0.5 : 1.0);
    float wx1 = odd_x ? float(dst_size.x) * inv_sx : ((src_size.x > 1) ? 0.5 : 0.0);
    float wx2 = odd_x ? float(dst_px.x + 1) * inv_sx : 0.0;

    float wy0 = odd_y ? float(dst_size.y - dst_px.y) * inv_sy : ((src_size.y > 1) ? 0.5 : 1.0);
    float wy1 = odd_y ? float(dst_size.y) * inv_sy : ((src_size.y > 1) ? 0.5 : 0.0);
    float wy2 = odd_y ? float(dst_px.y + 1) * inv_sy : 0.0;

    ivec2 base = dst_px * 2;
    int x0 = min(base.x, max_src.x);
    int x1 = min(base.x + 1, max_src.x);
    int x2 = min(base.x + 2, max_src.x);
    int y0 = min(base.y, max_src.y);
    int y1 = min(base.y + 1, max_src.y);
    int y2 = min(base.y + 2, max_src.y);

    vec4 row0 = decode_tap(texelFetch(src_tex, ivec2(x0, y0), 0)) * wx0;
    if (wx1 > 0.0) { row0 += decode_tap(texelFetch(src_tex, ivec2(x1, y0), 0)) * wx1; }
    if (wx2 > 0.0) { row0 += decode_tap(texelFetch(src_tex, ivec2(x2, y0), 0)) * wx2; }

    vec4 acc = row0 * wy0;
    if (wy1 > 0.0) {
        vec4 row1 = decode_tap(texelFetch(src_tex, ivec2(x0, y1), 0)) * wx0;
        if (wx1 > 0.0) { row1 += decode_tap(texelFetch(src_tex, ivec2(x1, y1), 0)) * wx1; }
        if (wx2 > 0.0) { row1 += decode_tap(texelFetch(src_tex, ivec2(x2, y1), 0)) * wx2; }
        acc += row1 * wy1;
    }
    if (wy2 > 0.0) {
        vec4 row2 = decode_tap(texelFetch(src_tex, ivec2(x0, y2), 0)) * wx0;
        if (wx1 > 0.0) { row2 += decode_tap(texelFetch(src_tex, ivec2(x1, y2), 0)) * wx1; }
        if (wx2 > 0.0) { row2 += decode_tap(texelFetch(src_tex, ivec2(x2, y2), 0)) * wx2; }
        acc += row2 * wy2;
    }

    o_color = encode_out(acc);
}
#endif
