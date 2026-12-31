#version 450
#ifdef ENTRY_resolve_vs
layout(location = 0) out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    uv = vec2(p.x, 1.0 - p.y);
}
#endif
#ifdef ENTRY_resolve_fs
layout(location = 0) in vec2 uv;
layout(set = 0, binding = 0) uniform texture2D scene_rgb;
layout(set = 0, binding = 1) uniform sampler scene_sampler;
layout(location = 0) out vec4 color;
void main() {
    // Tighten bilinear weights near texel centres. One filtered tap, with no
    // negative lobes or overshoot along high-contrast branches against sky.
    vec2 size = vec2(textureSize(scene_rgb, 0));
    vec2 f = fract(uv * size - 0.5);
    vec2 adjusted = uv + (smoothstep(vec2(0.0), vec2(1.0), f) - f) * 0.65 / size;
    color = textureLod(sampler2D(scene_rgb, scene_sampler), adjusted, 0.0);
}
#endif
