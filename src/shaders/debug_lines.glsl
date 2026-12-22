#version 450
// Lightweight 3D wireframe debug gizmo overlay (`debug-draw` feature).
layout(std140, set = 0, binding = 0) uniform DebugLinesUniform {
    mat4 clip;
} debug_u;

#ifdef ENTRY_vs
layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_color;

layout(location = 0) out vec4 v_color;

void main() {
    v_color = a_color;
    gl_Position = debug_u.clip * vec4(a_pos.xyz, 1.0);
}
#endif

#ifdef ENTRY_fs
layout(location = 0) in vec4 v_color;
layout(location = 0) out vec4 o_color;

void main() {
    o_color = v_color;
}
#endif
