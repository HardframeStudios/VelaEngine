#version 450

// Two 32-bit words hold the eight rows of a glyph. Solid masks double as bars.

#ifdef ENTRY_vertex
layout(location = 0) in vec4 i_rect;
layout(location = 1) in vec4 i_color;
layout(location = 2) in uvec2 i_mask;

layout(location = 0) out vec2 v_uv;
layout(location = 1) flat out vec4 v_rgba;
layout(location = 2) flat out uvec2 v_rows;

void main() {
    uint i = uint(gl_VertexIndex);
    vec2 uv = vec2(float(i & 1u), float(i >> 1u));
    gl_Position = vec4(i_rect.xy + uv * i_rect.zw, 0.0, 1.0);
    v_uv = uv;
    v_rgba = i_color;
    v_rows = i_mask;
}
#endif

#ifdef ENTRY_fragment
layout(location = 0) in vec2 v_uv;
layout(location = 1) flat in vec4 v_rgba;
layout(location = 2) flat in uvec2 v_rows;

layout(location = 0) out vec4 o_color;

void main() {
    uvec2 px = min(uvec2(max(v_uv * 8.0, vec2(0.0))), uvec2(7u));
    uint bits = ((px.y >> 2u) != 0u) ? v_rows.y : v_rows.x;
    uint bit = (px.y & 3u) * 8u + px.x;
    if (((bits >> bit) & 1u) == 0u) {
        discard;
    }
    o_color = v_rgba;
}
#endif
