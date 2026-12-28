#version 450
// Occlusion test of draw candidates against the reverse-Z depth pyramid.
// Every candidate is an indirect draw with the world box of what it draws.
// The result keeps the draw (instance count 1) or disables it (instance count 0).
//
// Two phases make the test exact. Early: boxes hidden behind the previous
// frame's depth, seen from the previous camera, are held back. Late: what was
// held back is tested again against this frame's depth and drawn if it shows.

#include "dispatch.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std140, set = 0, binding = 0) uniform Params {
    mat4 clip;
    // Depth size in texels, number of pyramid levels, unused.
    vec4 size;
    // Candidate count, 1 in the late phase, 1 when the pyramid holds a depth, unused.
    uvec4 state;
} params;

struct Box {
    vec4 center;
    vec4 half_ext;
};

// `DrawIndexedIndirectArgs`, tightly packed (20 bytes).
struct Draw {
    uint index_count;
    uint instance_count;
    uint first_index;
    uint base_vertex;
    uint first_instance;
};

layout(std430, set = 0, binding = 1) readonly buffer BoxesBuf {
    Box boxes[];
};
layout(std430, set = 0, binding = 2) readonly buffer SourceBuf {
    Draw source[];
};
layout(std430, set = 0, binding = 3) readonly buffer EarlierBuf {
    Draw earlier[];
};
layout(std430, set = 0, binding = 4) buffer ResultBuf {
    Draw result[];
};
layout(set = 0, binding = 5) uniform texture2D pyramid;
// Per-phase count of drawn candidates: [early_drawn, late_drawn].
layout(std430, set = 0, binding = 6) buffer CountsBuf {
    uint counts[2];
};

shared uint wg_shown;

// Whether the whole box lies behind the farthest depth over its footprint.
bool hidden(Box b) {
    vec2 lo = vec2(1e30);
    vec2 hi = vec2(-1e30);
    float nearest = 0.0;
    for (uint corner = 0u; corner < 8u; corner++) {
        vec3 corner_sign = vec3(uvec3(corner, corner >> 1u, corner >> 2u) & uvec3(1u)) * 2.0 - 1.0;
        vec4 p = params.clip * vec4(b.center.xyz + b.half_ext.xyz * corner_sign, 1.0);
        // A box that reaches the eye plane has no bounded footprint.
        if (p.w <= 1e-4) {
            return false;
        }
        vec3 ndc = p.xyz / p.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    vec2 size = params.size.xy;
    vec2 first = (vec2(lo.x, -hi.y) * 0.5 + 0.5) * size;
    vec2 last = (vec2(hi.x, -lo.y) * 0.5 + 0.5) * size;
    // Off-screen boxes are the frustum test's business.
    if (any(lessThan(last, vec2(0.0))) || any(greaterThanEqual(first, size))) {
        return false;
    }
    uvec2 p0 = uvec2(clamp(floor(first), vec2(0.0), size - 1.0));
    uvec2 p1 = uvec2(clamp(floor(last), vec2(0.0), size - 1.0));
    // Level 0 halves the depth: texel of a depth pixel at a level is `pixel >> (level + 1)`,
    // and the last texel of a level also covers what halving left over.
    uint levels = uint(params.size.z);
    uint level = 0u;
    while (
        level + 1u < levels
        && any(greaterThan((p1 >> uvec2(level + 1u)) - (p0 >> uvec2(level + 1u)), uvec2(1u)))
    ) {
        level++;
    }
    int ilevel = int(level);
    // Not `textureSize`: Mesa's llvmpipe before 25.3 gives every invocation the size of one level.
    uvec2 edge = max(uvec2(size) >> uvec2(level + 1u), uvec2(1u)) - uvec2(1u);
    ivec2 t0 = ivec2(min(p0 >> uvec2(level + 1u), edge));
    ivec2 t1 = ivec2(min(p1 >> uvec2(level + 1u), edge));
    float farthest = min(
        min(
            texelFetch(pyramid, t0, ilevel).r,
            texelFetch(pyramid, ivec2(t1.x, t0.y), ilevel).r
        ),
        min(
            texelFetch(pyramid, ivec2(t0.x, t1.y), ilevel).r,
            texelFetch(pyramid, t1, ilevel).r
        )
    );
    return nearest < farthest;
}

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) {
        wg_shown = 0u;
    }
    barrier();
    uint i = row_thread(gl_GlobalInvocationID);
    if (i < params.state.x) {
        Draw draw = source[i];
        bool shown = true;
        if (params.state.y == 1u && earlier[i].instance_count != 0u) {
            // Drawn in the early phase already.
            shown = false;
        } else if (params.state.z == 1u && hidden(boxes[i])) {
            shown = false;
        }
        draw.instance_count = shown ? 1u : 0u;
        result[i] = draw;
        if (shown) {
            atomicAdd(wg_shown, 1u);
        }
    }
    barrier();
    if (lid == 0u) {
        uint shown_count = wg_shown;
        if (shown_count > 0u) {
            atomicAdd(counts[params.state.y], shown_count);
        }
    }
}
