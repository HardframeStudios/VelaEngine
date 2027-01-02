#version 450
// Reverse-Z depth pyramid: every target texel keeps the farthest (smallest)
// depth of the source texels it covers. An odd source has one more row or
// column than twice the target, so its last texels cover three. A source of the
// size of the target is copied.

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
    if (all(equal(src_size, dst_size))) {
        imageStore(dst, ivec2(id), vec4(texelFetch(src, ivec2(id), 0).r, 0.0, 0.0, 1.0));
        return;
    }
    uvec2 last = src_size - uvec2(1u);
    uvec2 base = id * 2u;
    // Issue the common four reads together. A one-texel axis repeats its
    // only sample; an odd edge folds in the remaining row or column.
    uvec2 next = min(base + uvec2(1u), last);
    float far = min(
        min(texelFetch(src, ivec2(base), 0).r, texelFetch(src, ivec2(next.x, base.y), 0).r),
        min(texelFetch(src, ivec2(base.x, next.y), 0).r, texelFetch(src, ivec2(next), 0).r)
    );
    bool extra_x = base.x + 2u == last.x;
    bool extra_y = base.y + 2u == last.y;
    if (extra_x) {
        far = min(far, min(texelFetch(src, ivec2(last.x, base.y), 0).r,
                           texelFetch(src, ivec2(last.x, next.y), 0).r));
    }
    if (extra_y) {
        far = min(far, min(texelFetch(src, ivec2(base.x, last.y), 0).r,
                           texelFetch(src, ivec2(next.x, last.y), 0).r));
        if (extra_x) { far = min(far, texelFetch(src, ivec2(last), 0).r); }
    }
    imageStore(dst, ivec2(id), vec4(far, 0.0, 0.0, 1.0));
}
