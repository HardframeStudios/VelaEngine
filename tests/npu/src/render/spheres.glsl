#version 450
// Same ordered sphere test as the SIMD control. One group per active cell,
// 32 adjacent lights per lane. No GPU readback or ORT in this control.
layout(std430, set = 0, binding = 0) readonly buffer Cells { vec4 cells[]; };
layout(std430, set = 0, binding = 1) readonly buffer Lights { vec4 lights[]; };
layout(std430, set = 0, binding = 2) buffer Headers { uvec2 headers[]; };
layout(std430, set = 0, binding = 3) buffer Indices { uint indices[]; };
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
shared uint offsets[64];

void main() {
    uint row = gl_WorkGroupID.x;
    uint lane = gl_LocalInvocationID.x;
    vec4 cell = cells[2u * row];
    uint slot = uint(cells[2u * row + 1u].x);
    uint start = row * uint(lights[0].y);
    uint first = lane * 32u;
    uint end = min(first + 32u, uint(lights[0].x));
    uint mask = 0u;
    uint count = 0u;
    for (uint id = first; id < end; ++id) {
        vec4 light = lights[1u + id];
        vec3 d = light.xyz - cell.xyz;
        float r = light.w + cell.w;
        if (dot(d, d) <= r * r) {
            mask |= 1u << (id - first);
            count += 1u;
        }
    }
    offsets[lane] = count;
    barrier();
    if (lane == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < 64u; ++i) {
            uint size = offsets[i];
            offsets[i] = start + total;
            total += size;
        }
        headers[slot] = uvec2(total, start);
    }
    barrier();
    uint dst = offsets[lane];
    for (uint id = first; id < end && mask != 0u; ++id) {
        if ((mask & 1u) != 0u) {
            indices[dst++] = id;
        }
        mask >>= 1u;
    }
}
