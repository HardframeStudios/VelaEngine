#version 450
// FP16 [1,1,H,W] occlusion. Outside the screen = no blocker, like ONNX zero padding.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D contact_tex;
layout(std430, set = 0, binding = 1) buffer Mask { uint data[]; };
layout(std430, set = 0, binding = 2) readonly buffer Kernel { vec2 weights; };

float occlusion(ivec2 p, ivec2 size) {
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size))) return 0.0;
    return 1.0 - texelFetch(contact_tex, p, 0).r;
}

float sample_mask(ivec2 p, ivec2 size) {
    float v = occlusion(p, size);
    if (weights.y == 0.0) return v;
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            if (i != 0 || j != 0) sum += occlusion(p + ivec2(i, j), size);
        }
    }
    return weights.x * v + weights.y * sum;
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy) * ivec2(2, 1);
    ivec2 size = textureSize(contact_tex, 0);
    if (any(greaterThanEqual(p, size))) return;
    data[(p.y * size.x + p.x) / 2] = packHalf2x16(vec2(
        sample_mask(p, size), sample_mask(p + ivec2(1, 0), size)));
}
