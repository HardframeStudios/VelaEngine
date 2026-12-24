#version 450

// Instanced textured HUD quad with atlas UV sub-rectangle and linear RGBA8 tint.

#ifdef ENTRY_vertex
layout(location = 0) in vec4 i_rect;
layout(location = 1) in vec4 i_uv;
layout(location = 2) in vec4 i_tint;

layout(location = 0) out vec2 v_uv;
layout(location = 1) flat out vec4 v_tint;

void main() {
    uint i = uint(gl_VertexIndex);
    vec2 corner = vec2(float(i & 1u), float(i >> 1u));
    gl_Position = vec4(i_rect.xy + corner * i_rect.zw, 0.0, 1.0);
    v_uv = i_uv.xy + corner * i_uv.zw;
    v_tint = i_tint;
}
#endif

#ifdef ENTRY_fragment
layout(set = 0, binding = 0) uniform texture2D hud_tex;
layout(set = 0, binding = 1) uniform sampler hud_sampler;

layout(location = 0) in vec2 v_uv;
layout(location = 1) flat in vec4 v_tint;

layout(location = 0) out vec4 o_color;

void main() {
    o_color = texture(sampler2D(hud_tex, hud_sampler), v_uv) * v_tint;
}
#endif
