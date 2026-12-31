#version 450
// Four bilinear samples average a 4x4 block at 720p. The view is raw
// display RGB, not linear HDR: this is the domain of the trained network.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D frame_rgb;
layout(set = 0, binding = 1) uniform sampler linear_sampler;
layout(rgba8, set = 0, binding = 2) uniform writeonly image2D reduced;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(reduced);
    if (any(greaterThanEqual(p, size))) return;
    vec2 uv = (vec2(p) + 0.5) / vec2(size);
    vec2 delta = vec2(0.25) / vec2(size);
    vec3 color = vec3(0.0);
    for (int y = -1; y <= 1; y += 2) {
        for (int x = -1; x <= 1; x += 2) {
            color += textureLod(sampler2D(frame_rgb, linear_sampler), uv + delta * vec2(x, y), 0.0).rgb;
        }
    }
    imageStore(reduced, p, vec4(color * 0.25, 1.0));
}
