#version 450
// One invocation owns a quarter-resolution pixel and all its half-resolution
// children. `mip_blur_cs` keeps coverage premultiplied across both reductions
// for distance blur; `mip_blur_linear_cs` averages raw linear HDR RGB without
// alpha weighting so custom linear-HDR passes writing alpha < 1 never darken mips.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D src;
layout(rgba16f, set = 0, binding = 1) uniform writeonly image2D level1;
layout(rgba16f, set = 0, binding = 2) uniform writeonly image2D level2;

vec4 weighted(ivec2 p) {
    vec4 c = texelFetch(src, p, 0);
#ifdef ENTRY_mip_blur_linear_cs
    return vec4(c.rgb, 1.0);
#else
    return vec4(c.rgb, 1.0) * min(c.a, 1.0);
#endif
}

// Include the last odd row/column instead of leaving a sharp border.
vec4 reduce(ivec2 p, ivec2 size) {
    ivec2 a = p * 2;
    vec4 sum = weighted(a) + weighted(a + ivec2(1, 0))
             + weighted(a + ivec2(0, 1)) + weighted(a + ivec2(1));
    bool right = a.x + 3 == size.x;
    bool bottom = a.y + 3 == size.y;
    if (right) { sum += weighted(a + ivec2(2, 0)) + weighted(a + ivec2(2, 1)); }
    if (bottom) { sum += weighted(a + ivec2(0, 2)) + weighted(a + ivec2(1, 2)); }
    if (bottom && right) { sum += weighted(a + ivec2(2)); }
    return sum / ((right ? 3.0 : 2.0) * (bottom ? 3.0 : 2.0));
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 dst = imageSize(level2);
    if (any(greaterThanEqual(p, dst))) { return; }
    ivec2 size = textureSize(src, 0);
    ivec2 limit = min(p * 2 + ivec2(2), imageSize(level1));
    if (p.x + 1 == dst.x) { limit.x = imageSize(level1).x; }
    if (p.y + 1 == dst.y) { limit.y = imageSize(level1).y; }
    vec4 sum = vec4(0.0);
    for (int y = p.y * 2; y < limit.y; ++y) {
        for (int x = p.x * 2; x < limit.x; ++x) {
            ivec2 child = ivec2(x, y);
            vec4 c = reduce(child, size);
            imageStore(level1, child, c);
            sum += c;
        }
    }
    ivec2 count = limit - p * 2;
    imageStore(level2, p, sum / float(count.x * count.y));
}
