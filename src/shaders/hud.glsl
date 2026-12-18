#version 450

// Two 32-bit words hold the eight rows of a glyph. Solid masks double as bars.

#ifdef ENTRY_vertex
layout(location = 0) in vec4 i_rect;
layout(location = 1) in vec4 i_color;
layout(location = 2) in uvec2 i_mask;

layout(location = 0) out vec2 v_uv;
layout(location = 1) flat out vec4 v_rgba;
layout(location = 2) flat out uvec2 v_rows;
#ifdef VELA_PANELS
layout(location = 3) flat out uint v_panel;
#endif

void main() {
    uint i = uint(gl_VertexIndex);
    vec2 uv = vec2(float(i & 1u), float(i >> 1u));
#ifdef VELA_PANELS
    v_panel = i_rect.z < 0.0 ? 1u : 0u;
    gl_Position = vec4(i_rect.xy + uv * vec2(abs(i_rect.z), i_rect.w), 0.0, 1.0);
#else
    gl_Position = vec4(i_rect.xy + uv * i_rect.zw, 0.0, 1.0);
#endif
    v_uv = uv;
    v_rgba = i_color;
    v_rows = i_mask;
}
#endif

#ifdef ENTRY_fragment
layout(location = 0) in vec2 v_uv;
layout(location = 1) flat in vec4 v_rgba;
layout(location = 2) flat in uvec2 v_rows;
#ifdef VELA_PANELS
layout(location = 3) flat in uint v_panel;
// Evaluate the 8x8 mask without a texture. At fractional scales each screen
// pixel can straddle a texel boundary on either axis.
float maskAt(uvec2 p) {
    uint bits = (p.y < 4u) ? v_rows.x : v_rows.y;
    return float((bits >> ((p.y & 3u) * 8u + p.x)) & 1u);
}
#endif

layout(location = 0) out vec4 o_color;

void main() {
#ifdef VELA_PANELS
    vec2 pixel = fwidth(v_uv);
    if (v_panel != 0u) {
        vec2 halfSize = 0.5 / max(pixel, vec2(1e-7));
        float radius = min(float(v_rows.x & 65535u) / 16.0, min(halfSize.x, halfSize.y));
        float stroke = float(v_rows.x >> 16u) / 16.0;
        vec2 d = (abs(v_uv * 2.0 - 1.0) - 1.0) * halfSize + radius;
        float dist = length(max(d, vec2(0.0))) + min(max(d.x, d.y), 0.0) - radius;
        if (stroke > 0.0) {
            dist = max(dist, -dist - stroke);
        }
        uint c = v_rows.y;
        vec4 bottom = vec4(uvec4(c, c >> 8u, c >> 16u, c >> 24u) & uvec4(255u)) / 255.0;
        o_color = mix(v_rgba, bottom, v_uv.y);
        o_color.a *= clamp(0.5 - dist, 0.0, 1.0);
        return;
    }
    if (any(notEqual(v_rows, uvec2(0xffffffffu)))) {
        vec2 span = clamp(pixel * 8.0, vec2(1e-6), vec2(1.0));
        vec2 lo = max(v_uv * 8.0 - 0.5 * span, vec2(0.0));
        uvec2 a = min(uvec2(lo), uvec2(7u));
        uvec2 b = min(a + 1u, uvec2(7u));
        vec2 wa = min((1.0 - fract(lo)) / span, vec2(1.0));
        float top = mix(maskAt(uvec2(b.x, a.y)), maskAt(a), wa.x);
        float bottom = mix(maskAt(b), maskAt(uvec2(a.x, b.y)), wa.x);
        o_color = v_rgba;
        o_color.a *= mix(bottom, top, wa.y);
        return;
    }
    o_color = v_rgba;
#else
    uvec2 px = min(uvec2(max(v_uv * 8.0, vec2(0.0))), uvec2(7u));
    uint bits = ((px.y >> 2u) != 0u) ? v_rows.y : v_rows.x;
    uint bit = (px.y & 3u) * 8u + px.x;
    if (((bits >> bit) & 1u) == 0u) {
        discard;
    }
    o_color = v_rgba;
#endif
}
#endif
