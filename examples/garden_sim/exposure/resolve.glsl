#version 450
#ifdef ENTRY_resolve_vs
void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
#endif
#ifdef ENTRY_resolve_fs
layout(set = 0, binding = 0) uniform texture2D frame_rgb;
layout(set = 0, binding = 1) uniform sampler linear_sampler;
layout(set = 0, binding = 2) uniform texture2D light;
layout(set = 0, binding = 3) uniform texture2D depth_tex;
layout(std140, set = 0, binding = 4) uniform History { mat4 prev_from_current; } warp;
layout(location = 0) out vec4 color;

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(frame_rgb, 0));
    vec3 rgb = texelFetch(frame_rgb, ivec2(gl_FragCoord.xy), 0).rgb;
    float depth = texelFetch(depth_tex, ivec2(gl_FragCoord.xy), 0).r;
    vec2 ndc = (uv - 0.5) * vec2(2.0, -2.0);
    vec4 prev = warp.prev_from_current * vec4(ndc, depth, 1.0);
    vec2 lookup = (prev.xy / max(prev.w, 0.00001)) * vec2(0.5, -0.5) + 0.5;
    vec3 illumination = textureLod(sampler2D(light, linear_sampler), lookup, 0.0).rgb;
    vec3 enhanced = rgb / clamp(rgb + illumination, vec3(0.0001), vec3(1.0));
    float luma = dot(rgb, vec3(0.299, 0.587, 0.114));
    float weight = 0.35 * clamp((0.58 - luma) / 0.42, 0.0, 1.0);
    // Reject newly uncovered borders instead of dragging the last texel.
    bool valid = prev.w > 0.0 && all(lessThanEqual(abs(lookup - 0.5), vec2(0.5)));
    vec3 mapped = mix(rgb, enhanced, valid ? weight : 0.0);
    // The output attachment performs the sRGB encoding after the blend.
    vec3 linear = mix(pow((mapped + 0.055) / 1.055, vec3(2.4)), mapped / 12.92,
                      lessThanEqual(mapped, vec3(0.04045)));
    color = vec4(linear, 1.0);
}
#endif
