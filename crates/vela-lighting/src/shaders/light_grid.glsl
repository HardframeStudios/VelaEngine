#version 450
// One workgroup per XY column. All lanes cull lights against its four side
// planes once, then each depth slice consumes just the compacted candidates.
#include "common.glsl"

layout(std140, set = 0, binding = 0) uniform GridUniform {
    vec4 view_rot_x;
    vec4 view_rot_y;
    vec4 view_rot_z;
    vec4 proj_params; // inv_fx, inv_fy, near, far
    vec4 viewport;    // width, height, inv_w, inv_h
    vec4 z_params;    // b, o, s, is_ortho
    uvec4 grid_dims;  // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 counts;     // num_lights, max_per_cell, max_entries, 0
} g;

struct GpuLocalLight {
    vec4 world_pos_radius; // xyz = world pos, w = radius
    vec4 color_falloff;    // xyz = linear intensity, w = falloff exponent
    vec4 spot_dir_cos;     // xyz = world spot axis, w = cos(outer), -2 for point
    vec4 attenuation; // x = distance power, w = inv_cos_diff
};

layout(std430, set = 0, binding = 1) readonly buffer LightsBuf {
    GpuLocalLight lights[];
};
layout(std430, set = 0, binding = 2) buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
layout(std430, set = 0, binding = 3) buffer CellIndicesBuf {
    uint cell_indices[];
};
layout(std430, set = 0, binding = 4) buffer AllocatorBuf {
    uint allocator[];
};

#ifdef ENTRY_light_grid_reset_cs
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    allocator[0] = 0u;
    allocator[1] = 0u;
}
#endif

#ifdef ENTRY_light_grid_injection_cs
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

shared uint wg_count;
shared vec4 wg_spheres[256];
shared uint wg_items[256];

float depth_for_slice(uint slice) {
    if (slice == 0u) {
        return g.proj_params.z;
    }
    if (slice >= g.grid_dims.z) {
        return g.proj_params.w;
    }
    return (exp2(float(slice) / max(g.z_params.z, 1e-4)) - g.z_params.y) / max(g.z_params.x, 1e-7);
}

float sq_dist_point_aabb(vec3 p, vec3 center, vec3 extent) {
    vec3 q = max(abs(p - center) - extent, vec3(0.0));
    return dot(q, q);
}

vec3 world_dir_to_posz_view(vec3 d) {
    return vec3(
        dot(g.view_rot_x.xyz, d),
        dot(g.view_rot_y.xyz, d),
        -dot(g.view_rot_z.xyz, d)
    );
}

// Conservative sphere-vs-cone rejection for spotlight bounds using pure dot products
// (no cross-product singularities when the cell center lies directly on the cone axis).
bool sphere_overlaps_cone(
    vec3 apex,
    vec3 axis,
    float range,
    float cos_outer,
    vec3 center,
    float sphere_r
) {
    vec3 v = center - apex;
    float proj = dot(v, axis);
    if (proj < -sphere_r || proj > range + sphere_r) {
        return false;
    }
    float v_len2 = dot(v, v);
    float perp2 = max(v_len2 - proj * proj, 0.0);
    float sin_outer = sqrt(max(1.0 - cos_outer * cos_outer, 0.0));
    float closest = cos_outer * sqrt(perp2) - sin_outer * proj;
    return closest <= sphere_r;
}

vec4 view_sphere(uint id) {
    vec4 sphere = lights[id].world_pos_radius;
    vec4 p = vec4(sphere.xyz, 1.0);
    return vec4(dot(g.view_rot_x, p), dot(g.view_rot_y, p), -dot(g.view_rot_z, p), sphere.w);
}

bool overlaps_cell(uint id, vec4 sphere, vec3 center, vec3 extent) {
    if (sq_dist_point_aabb(sphere.xyz, center, extent) >= sphere.w * sphere.w) {
        return false;
    }
    vec4 cone = lights[id].spot_dir_cos;
    if (cone.w < -2.5) {
        // One-sided rectangular emitter: reject cells strictly behind the emitter plane.
        vec3 axis = world_dir_to_posz_view(cone.xyz);
        float max_proj = dot(center - sphere.xyz, axis) + dot(abs(axis), extent);
        return max_proj >= -1e-4;
    }
    if (cone.w <= -1.5) {
        return true;
    }
    return sphere_overlaps_cone(sphere.xyz, world_dir_to_posz_view(cone.xyz),
        sphere.w, cone.w, center, length(extent));
}

// Only used for oversubscribed cells. Keep the highest peak RGB irradiance
// estimates, with stable index tie-breaking instead of atomic arrival order.
float priority(uint id, vec3 center, vec3 extent) {
    vec4 sphere = view_sphere(id);
    float d2 = sq_dist_point_aabb(sphere.xyz, center, extent);
    vec4 c = lights[id].color_falloff;
    vec4 a = lights[id].attenuation;
    float peak = max(max(c.x, c.y), c.z);
    float decay = a.x;
    if (lights[id].spot_dir_cos.w < -2.5) {
        peak = peak * (4.0 * a.x * a.z);
        decay = 2.0;
    }
    return peak * distance_attenuation(d2, d2 / (sphere.w * sphere.w), decay, c.w);
}

bool weaker(uint a, uint b, vec3 center, vec3 extent) {
    float pa = priority(a, center, extent);
    float pb = priority(b, center, extent);
    return pa < pb || (pa == pb && a > b);
}

// One invocation owns this whole range. Maintaining a min-heap in its final
// destination avoids a large per-lane scratch array for the dense case.
void sift_down(uint start, uint size, uint root, uint item, vec3 center, vec3 extent) {
    uint pos = root;
    while (pos * 2u + 1u < size) {
        uint child = pos * 2u + 1u;
        // Do not depend on GLSL short-circuit lowering for a buffer bound.
        if (child + 1u < size) {
            if (weaker(cell_indices[start + child + 1u], cell_indices[start + child], center, extent)) {
                child += 1u;
            }
        }
        uint next = cell_indices[start + child];
        if (!weaker(next, item, center, extent)) {
            break;
        }
        cell_indices[start + pos] = next;
        pos = child;
    }
    cell_indices[start + pos] = item;
}

void main() {
    uvec2 tile = gl_WorkGroupID.xy;
    uint lane = gl_LocalInvocationIndex;
    if (lane == 0u) {
        wg_count = 0u;
    }
    barrier();
    vec2 step_xy = vec2(2.0, -2.0) * (float(1u << g.grid_dims.w) * g.viewport.zw);
    vec2 a = vec2(-1.0, 1.0) + vec2(tile) * step_xy;
    vec2 b = a + step_xy;
    vec2 lo = min(a, b) * g.proj_params.xy;
    vec2 hi = max(a, b) * g.proj_params.xy;
    bool ortho = g.z_params.w > 0.5;
    vec2 lo_norm = ortho ? vec2(1.0) : sqrt(vec2(1.0) + lo * lo);
    vec2 hi_norm = ortho ? vec2(1.0) : sqrt(vec2(1.0) + hi * hi);
    for (uint id = lane; id < g.counts.x; id += 64u) {
        vec4 sphere = view_sphere(id);
        float z = ortho ? 1.0 : sphere.z;
        if (all(greaterThanEqual(sphere.xy, lo * z - sphere.w * lo_norm)) &&
            all(lessThanEqual(sphere.xy, hi * z + sphere.w * hi_norm))) {
            uint slot = atomicAdd(wg_count, 1u);
            if (slot < 256u) {
                wg_items[slot] = id;
                wg_spheres[slot] = sphere;
            }
        }
    }
    barrier();
    if (lane >= g.grid_dims.z) {
        return;
    }
    uint cell = (lane * g.grid_dims.y + tile.y) * g.grid_dims.x + tile.x;
    float near_z = depth_for_slice(lane);
    float far_z = depth_for_slice(lane + 1u);
    vec3 lower = vec3(ortho ? lo : min(lo * near_z, lo * far_z), near_z);
    vec3 upper = vec3(ortho ? hi : max(hi * near_z, hi * far_z), far_z);
    vec3 center = 0.5 * (lower + upper);
    vec3 extent = 0.5 * (upper - lower);

    // A dense column must not truncate lights that only overlap its far cells.
    // Fall back to the full input only for these columns.
    bool dense = wg_count > 256u;
    uint candidates = dense ? g.counts.x : wg_count;
    uint count = 0u;
    uint mask = 0u;
    for (uint k = 0u; k < candidates; k += 1u) {
        uint id = dense ? k : wg_items[k & 255u];
        vec4 sphere = dense ? view_sphere(id) : wg_spheres[k & 255u];
        if (overlaps_cell(id, sphere, center, extent)) {
            mask |= 1u << (k & 31u);
            count += 1u;
        }
    }
    if (count == 0u) {
        cell_headers[cell] = uvec2(0u);
        return;
    }
    // Respect the requested brightest-N limit; only global pool exhaustion
    // requires the conservative fallback below.
    uint needed = min(count, g.counts.y);
    uint start = atomicAdd(allocator[0], needed);
    uint size = min(needed, g.counts.z - min(start, g.counts.z));
    if (size < needed) {
        atomicAdd(allocator[1], 1u);
        // The pool is a performance budget, not a visibility limit. A
        // saturated cell can still evaluate the lights' exact falloffs.
        cell_headers[cell] = uvec2(g.counts.x, 0xffffffffu);
        return;
    }
    cell_headers[cell] = uvec2(size, start);
    if (size == 0u) {
        return;
    }
    uint written = 0u;
    for (uint k = 0u; k < candidates; k += 1u) {
        if ((mask & (1u << (k & 31u))) == 0u) {
            continue;
        }
        uint id = dense ? k : wg_items[k & 255u];
        if (candidates > 32u) {
            vec4 sphere = dense ? view_sphere(id) : wg_spheres[k & 255u];
            if (!overlaps_cell(id, sphere, center, extent)) {
                continue;
            }
        }
        if (written < size) {
            cell_indices[start + written] = id;
            written += 1u;
            if (written == size) {
                if (size == count) {
                    break;
                }
                for (uint h = size / 2u; h > 0u; h -= 1u) {
                    sift_down(start, size, h - 1u, cell_indices[start + h - 1u], center, extent);
                }
            }
        } else if (weaker(cell_indices[start], id, center, extent)) {
            sift_down(start, size, 0u, id, center, extent);
        }
    }
}
#endif
