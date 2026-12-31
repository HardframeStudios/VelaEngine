#version 450
// GPU-only control for the same three SCI layers as the FP16 ONNX model.
// 9 input locations x 3 RGB columns; bias.w encodes the layer index.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D source;
layout(std140, set = 0, binding = 1) uniform Weights { vec4 cols[27]; vec4 bias; } kernel;
layout(rgba16f, set = 0, binding = 2) uniform writeonly image2D dest;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(dest);
    if (any(greaterThanEqual(p, size))) return;
    vec3 sum = kernel.bias.rgb;
    for (int i = 0; i < 9; ++i) {
        ivec2 q = p + ivec2(i % 3, i / 3) - ivec2(1);
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) continue;
        vec3 v = texelFetch(source, q, 0).rgb;
        sum += v.x * kernel.cols[i*3].rgb + v.y * kernel.cols[i*3+1].rgb + v.z * kernel.cols[i*3+2].rgb;
    }
    vec3 value = max(sum, vec3(0.0));
    if (kernel.bias.w == 1.0) value += texelFetch(source, p, 0).rgb;
    if (kernel.bias.w == 2.0) value = vec3(1.0) / (vec3(1.0) + exp(-sum));
    imageStore(dest, p, vec4(value, 1.0));
}
