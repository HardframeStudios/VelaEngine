#version 450
// Constant-neighbourhood approximation, not a full-frame prediction.
// The texels are network responses at regularly spaced RGB knots (including 0 and 1).
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D source;
layout(set = 0, binding = 1) uniform texture3D response;
layout(set = 0, binding = 2) uniform sampler trilinear;
layout(rgba16f, set = 0, binding = 3) uniform writeonly image2D dest;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, imageSize(dest)))) return;
    vec3 rgb = texelFetch(source, p, 0).rgb;
    vec3 n = vec3(textureSize(response, 0));
    vec3 uvw = (rgb * (n - 1.0) + 0.5) / n;
    imageStore(dest, p, textureLod(sampler3D(response, trilinear), uvw, 0.0));
}
