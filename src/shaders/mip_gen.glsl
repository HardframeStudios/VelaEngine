#version 450

// Opt-in single-layer GPU mipmap generator (render-pass based, no STORAGE_BINDING required).
// Supports exact area-preserving 2x2 (even) and 3x3 polyphase (odd) downsampling across
// sRGB albedo, tangent-space normal maps (renormalized), and linear ORM(H) with r^4 roughness
// energy preservation.

#ifdef ENTRY_vertex
void main() {
    uint i = uint(gl_VertexIndex);
    vec2 uv = vec2(float((i << 1u) & 2u), float(i & 2u));
    gl_Position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
#endif

#ifdef ENTRY_fragment
layout(set = 0, binding = 0) uniform texture2D src_tex;
layout(constant_id = 0) const uint MIP_MODE = 0u;

layout(location = 0) out vec4 o_color;

float srgb_to_linear_ch(float c) {
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

vec3 srgb_to_linear(vec3 c) {
    return vec3(srgb_to_linear_ch(c.r), srgb_to_linear_ch(c.g), srgb_to_linear_ch(c.b));
}

float linear_to_srgb_ch(float c) {
    float x = clamp(c, 0.0, 1.0);
    return (x <= 0.0031308) ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

vec3 linear_to_srgb(vec3 c) {
    return vec3(linear_to_srgb_ch(c.r), linear_to_srgb_ch(c.g), linear_to_srgb_ch(c.b));
}

// Returns vec4(w0, w1, w2, tap_count) for exact area-preserving 2-tap (even) or 3-tap (odd) downsampling.
vec4 axis_taps(int dst_i, int src_dim) {
    int dst_dim = max(src_dim >> 1, 1);
    if (src_dim <= 1) {
        return vec4(1.0, 0.0, 0.0, 1.0);
    }
    if ((src_dim & 1) == 0) {
        return vec4(0.5, 0.5, 0.0, 2.0);
    }
    float inv = 1.0 / float(src_dim);
    return vec4(
        float(dst_dim - dst_i) * inv,
        float(dst_dim) * inv,
        float(dst_i + 1) * inv,
        3.0
    );
}

float tap_weight(vec4 w, int idx) {
    if (idx == 0) {
        return w.x;
    }
    if (idx == 1) {
        return w.y;
    }
    return w.z;
}

void main() {
    ivec2 src_size = textureSize(src_tex, 0);
    ivec2 dst_px = ivec2(gl_FragCoord.xy);
    int base_x = dst_px.x * 2;
    int base_y = dst_px.y * 2;
    ivec2 max_coord = max(src_size - ivec2(1), ivec2(0));

    vec4 wx = axis_taps(dst_px.x, src_size.x);
    vec4 wy = axis_taps(dst_px.y, src_size.y);
    int nx = int(wx.w);
    int ny = int(wy.w);

    vec4 acc = vec4(0.0);
    float r4_acc = 0.0;
    vec3 n_acc = vec3(0.0);

    for (int iy = 0; iy < ny; iy = iy + 1) {
        int sy = min(base_y + iy, max_coord.y);
        float w_y = tap_weight(wy, iy);
        for (int ix = 0; ix < nx; ix = ix + 1) {
            int sx = min(base_x + ix, max_coord.x);
            float w = tap_weight(wx, ix) * w_y;
            vec4 s = texelFetch(src_tex, ivec2(sx, sy), 0);
            if (MIP_MODE == 1u) {
                acc += vec4(srgb_to_linear(s.rgb), s.a) * w;
            } else if (MIP_MODE == 2u) {
                n_acc += (s.xyz * 2.0 - vec3(1.0)) * w;
                acc.a += s.a * w;
            } else if (MIP_MODE == 4u) {
                float r2 = s.g * s.g;
                r4_acc += (r2 * r2) * w;
                acc += s * w;
            } else {
                acc += s * w;
            }
        }
    }

    if (MIP_MODE == 1u) {
        o_color = vec4(linear_to_srgb(acc.rgb), clamp(acc.a, 0.0, 1.0));
    } else if (MIP_MODE == 2u) {
        float len2 = dot(n_acc, n_acc);
        vec3 n = (len2 > 1.0e-10) ? (n_acc * inversesqrt(len2)) : vec3(0.0, 0.0, 1.0);
        o_color = vec4(n * 0.5 + vec3(0.5), clamp(acc.a, 0.0, 1.0));
    } else if (MIP_MODE == 4u) {
        float r = sqrt(sqrt(max(r4_acc, 0.0)));
        o_color = vec4(acc.r, clamp(r, 0.0, 1.0), acc.b, acc.a);
    } else {
        o_color = acc;
    }
}
#endif
