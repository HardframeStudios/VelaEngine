#ifdef VELA_VERTEX_COLORS
#if defined(ENTRY_vertex) || defined(ENTRY_vertex_virtual) || defined(ENTRY_prepass_vs) || defined(ENTRY_prepass_vs_virtual)
layout(std430, set = 3, binding = 0) readonly buffer VertexColors {
    uint vertex_colors[];
};
layout(location = 9) out vec3 v_tint;

vec3 vertex_tint(uint index) {
    vec3 c = unpackUnorm4x8(vertex_colors[index]).rgb;
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
#elif defined(ENTRY_fragment) || defined(ENTRY_prepass_fs)
layout(location = 9) in vec3 v_tint;
#endif
#endif
