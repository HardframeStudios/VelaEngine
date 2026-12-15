#version 450
// Reverse-Z depth pyramid: every target texel keeps the farthest (smallest)
// depth of the source texels it covers. An odd source has one more row or
// column than twice the target, so its last texels cover three.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform texture2D src;
layout(r32f, set = 0, binding = 1) uniform writeonly image2D dst;

void main() {
    uvec2 id = gl_GlobalInvocationID.xy;
    uvec2 dst_size = uvec2(imageSize(dst));
    if (any(greaterThanEqual(id, dst_size))) {
        return;
    }
    uvec2 src_size = uvec2(textureSize(src, 0));
    uvec2 last = src_size - uvec2(1u);
    uvec2 base = id * 2u;
    bvec2 odd = equal(src_size & uvec2(1u), uvec2(1u));
    bvec2 edge = equal(id, dst_size - uvec2(1u));
    uvec2 reach = uvec2(2u) + uvec2(
        (odd.x && edge.x) ? 1u : 0u,
        (odd.y && edge.y) ? 1u : 0u
    );
    float far = 1.0;
    for (uint y = 0u; y < reach.y; y++) {
        for (uint x = 0u; x < reach.x; x++) {
            far = min(far, texelFetch(src, ivec2(min(base + uvec2(x, y), last)), 0).r);
        }
    }
    imageStore(dst, ivec2(id), vec4(far, 0.0, 0.0, 1.0));
}
