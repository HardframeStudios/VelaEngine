#version 450
// No motion/previous-pose consumer in this benchmark. The batched compute
// control and the ONNX path publish the same six FP32 floats per vertex.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std140, set = 0, binding = 0) uniform Shape { uvec4 size; } shape;
layout(std430, set = 0, binding = 1) readonly buffer BindPose { vec4 source[]; };
layout(std430, set = 0, binding = 2) readonly buffer Input { uint payload[]; };
layout(std430, set = 0, binding = 3) buffer Pool { float vertices[]; };
layout(std430, set = 0, binding = 4) readonly buffer Basis { uint basis[]; };

void store_pose(uint actor, uint vertex, vec3 p, vec3 normal) {
    uint base = (actor * shape.size.x + vertex) * 6u;
    vec3 n = dot(normal, normal) > 0.0 ? normalize(normal) : vec3(0.0, 1.0, 0.0);
    vertices[base] = p.x;
    vertices[base + 1u] = p.y;
    vertices[base + 2u] = p.z;
    vertices[base + 3u] = n.x;
    vertices[base + 4u] = n.y;
    vertices[base + 5u] = n.z;
}

#if defined(ENTRY_morph_batch_cs) || defined(ENTRY_morph_packed_cs)
// Four independent instances reuse every pair of source reads. This is a
// stronger control than simply comparing against one GpuSkin dispatch per rig.
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= shape.size.x) return;
    uint first = gl_GlobalInvocationID.y * 4u;
    vec3 p = source[4u * i].xyz;
    vec3 n = source[4u * i + 1u].xyz;
    vec4 px = vec4(p.x), py = vec4(p.y), pz = vec4(p.z);
    vec4 nx = vec4(n.x), ny = vec4(n.y), nz = vec4(n.z);
    for (uint k = 0u; k < shape.size.z; ++k) {
        uint offset = first * shape.size.z + k;
        vec4 w = uintBitsToFloat(uvec4(payload[offset], payload[offset + shape.size.z],
            payload[offset + 2u * shape.size.z], payload[offset + 3u * shape.size.z]));
        if (all(equal(w, vec4(0.0)))) continue;
#ifdef ENTRY_morph_packed_cs
        uint j = (k * shape.size.x + i) * 3u;
        vec2 xy = unpackHalf2x16(basis[j]);
        vec2 zx = unpackHalf2x16(basis[j + 1u]);
        vec2 yz = unpackHalf2x16(basis[j + 2u]);
        vec3 dp = vec3(xy, zx.x);
        vec3 dn = vec3(zx.y, yz);
#else
        uint j = (4u + 2u * k) * shape.size.x + i * 2u;
        vec3 dp = source[j].xyz;
        vec3 dn = source[j + 1u].xyz;
#endif
        px += dp.x * w;
        py += dp.y * w;
        pz += dp.z * w;
        nx += dn.x * w;
        ny += dn.y * w;
        nz += dn.z * w;
    }
    for (uint a = 0u; a < 4u && first + a < shape.size.y; ++a) {
        store_pose(first + a, i, vec3(px[a], py[a], pz[a]), vec3(nx[a], ny[a], nz[a]));
    }
}
#endif

#ifdef ENTRY_morph_sparse_cs
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= shape.size.x) return;
    uint actor = gl_GlobalInvocationID.y;
    uint offset = actor * payload[0] * 2u;
    uint end = offset + payload[offset + 1u] * 2u;
    vec3 p = source[4u * i].xyz;
    vec3 n = source[4u * i + 1u].xyz;
    for (uint k = offset + 2u; k < end; k += 2u) {
        uint j = (4u + 2u * payload[k]) * shape.size.x + i * 2u;
        float w = uintBitsToFloat(payload[k + 1u]);
        p += source[j].xyz * w;
        n += source[j + 1u].xyz * w;
    }
    store_pose(actor, i, p, n);
}
#endif

#ifdef ENTRY_morph_unpack_cs
// ONNX returns channel-major deltas, not absolute coordinates. Each fetch
// serves two actors without requiring SHADER_F16 or vendor-specific interop.
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= shape.size.x) return;
    uint pair = gl_GlobalInvocationID.y;
    uint stride = shape.size.w / 2u;
    vec2 d[6];
    for (uint c = 0u; c < 6u; ++c) {
        d[c] = unpackHalf2x16(payload[(6u * i + c) * stride + pair]);
    }
    vec3 p = source[4u * i].xyz;
    vec3 n = source[4u * i + 1u].xyz;
    for (uint a = 0u; a < 2u && 2u * pair + a < shape.size.y; ++a) {
        store_pose(2u * pair + a, i, p + vec3(d[0][a], d[1][a], d[2][a]),
            n + vec3(d[3][a], d[4][a], d[5][a]));
    }
}
#endif
