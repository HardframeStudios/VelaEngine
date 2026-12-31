#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer Mask { uint data[]; };
layout(rgba8, set = 0, binding = 1) uniform writeonly image2D contact_out;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy) * ivec2(2, 1);
    ivec2 size = imageSize(contact_out);
    if (any(greaterThanEqual(p, size))) return;
    vec2 vis = vec2(1.0) - unpackHalf2x16(data[(p.y * size.x + p.x) / 2]);
    imageStore(contact_out, p, vec4(vis.x));
    imageStore(contact_out, p + ivec2(1, 0), vec4(vis.y));
}
