#version 450

// GPU scatter-upload compute shader for sparse per-frame `Instance` updates.
//
// Packed 16-byte-aligned SoA layout of `src` (84 B/row instead of 96 B/row):
//   src[0].x                       = number of scattered `Instance` records (`count`)
//   src[0].y                       = uvec4 offset of packed `Instance` array (`1 + ceil(count / 4)`)
//   src[1 .. 1 + ceil(count / 4)]  = packed `uint` destination row indices (4 per uvec4)
//   src[src[0].y + i*5 .. +5]      = 5 x uvec4 (`Instance`, 80 B)
// `dst` is `InstanceBuffer::buffer` viewed as `uvec4[]` (5 x uvec4 per row).

#include "dispatch.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer SrcBuf {
    uvec4 src[];
};
layout(std430, set = 0, binding = 1) buffer DstBuf {
    uvec4 dst[];
};

void main() {
    uint idx = row_thread(gl_GlobalInvocationID);
    uvec4 hdr = src[0u];
    if (idx >= hdr.x) {
        return;
    }
    uvec4 rv = src[1u + (idx >> 2u)];
    uint lane = idx & 3u;
    uint lo = ((lane & 1u) != 0u) ? rv.y : rv.x;
    uint hi = ((lane & 1u) != 0u) ? rv.w : rv.z;
    uint dst_base = (((lane & 2u) != 0u) ? hi : lo) * 5u;
    uint base = hdr.y + idx * 5u;
    dst[dst_base] = src[base];
    dst[dst_base + 1u] = src[base + 1u];
    dst[dst_base + 2u] = src[base + 2u];
    dst[dst_base + 3u] = src[base + 3u];
    dst[dst_base + 4u] = src[base + 4u];
}
