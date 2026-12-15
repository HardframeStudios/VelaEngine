#version 450
// Stage 6 — Zero-contention 64-lane cooperative Forward+ 3D froxel light culling.
// Each workgroup owns one froxel cell, tests 64 local lights per SIMD wave against
// the cell's positive-Z view-space AABB + acute spot cone, and skips global atomic
// allocation completely for empty cells.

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
    vec4 view_pos_inv_cos; // xyz = pos-Z view pos (vx, vy, -vz), w = inv_cos_diff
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
shared uint wg_start;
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

void main() {
    uvec3 wgid = gl_WorkGroupID;
    uint lane = gl_LocalInvocationIndex;

    if (any(greaterThanEqual(wgid, g.grid_dims.xyz))) {
        return;
    }

    if (lane == 0u) {
        wg_count = 0u;
        wg_start = 0u;
    }
    barrier();

    uint cell_index = (wgid.z * g.grid_dims.y + wgid.y) * g.grid_dims.x + wgid.x;
    float min_z = depth_for_slice(wgid.z);
    float max_z = depth_for_slice(wgid.z + 1u);

    float tile_px = float(1u << g.grid_dims.w);
    vec2 ndc_step = vec2(2.0, -2.0) * (tile_px * g.viewport.zw);
    vec2 tile_ndc_a = vec2(-1.0, 1.0) + vec2(wgid.xy) * ndc_step;
    vec2 tile_ndc_b = tile_ndc_a + ndc_step;
    vec2 ndc_lo = min(tile_ndc_a, tile_ndc_b);
    vec2 ndc_hi = max(tile_ndc_a, tile_ndc_b);

    bool is_ortho = g.z_params.w > 0.5;
    float s_near = is_ortho ? 1.0 : min_z;
    float s_far = is_ortho ? 1.0 : max_z;

    vec2 lo_near = ndc_lo * g.proj_params.xy * s_near;
    vec2 hi_near = ndc_hi * g.proj_params.xy * s_near;
    vec2 lo_far = ndc_lo * g.proj_params.xy * s_far;
    vec2 hi_far = ndc_hi * g.proj_params.xy * s_far;

    vec3 aabb_min = vec3(min(lo_near, lo_far), min_z);
    vec3 aabb_max = vec3(max(hi_near, hi_far), max_z);
    vec3 cell_center = (aabb_min + aabb_max) * 0.5;
    vec3 cell_extent = (aabb_max - aabb_min) * 0.5;
    float cell_sphere_r = length(cell_extent);

    uint num_lights = g.counts.x;
    uint cap = min(g.counts.y, 256u);

    for (uint base = 0u; base < num_lights; base = base + 64u) {
        uint idx = base + lane;
        if (idx < num_lights) {
            GpuLocalLight light = lights[idx];
            vec3 lpos = light.view_pos_inv_cos.xyz;
            float rad = light.world_pos_radius.w;
            if (sq_dist_point_aabb(lpos, cell_center, cell_extent) < rad * rad) {
                bool overlaps = true;
                float cos_outer = light.spot_dir_cos.w;
                if (cos_outer > -1.5) {
                    vec3 axis_v = normalize(world_dir_to_posz_view(light.spot_dir_cos.xyz));
                    overlaps = sphere_overlaps_cone(
                        lpos,
                        axis_v,
                        rad,
                        cos_outer,
                        cell_center,
                        cell_sphere_r
                    );
                }
                if (overlaps) {
                    uint slot = atomicAdd(wg_count, 1u);
                    if (slot < cap) {
                        wg_items[slot] = idx;
                    }
                }
            }
        }
    }

    barrier();

    uint total_found = min(wg_count, cap);
    if (lane == 0u) {
        if (total_found == 0u) {
            cell_headers[cell_index] = uvec2(0u, 0u);
        } else {
            uint offset = atomicAdd(allocator[0], total_found);
            uint max_entries = g.counts.z;
            if (offset < max_entries) {
                uint writable = min(total_found, max_entries - offset);
                wg_start = offset;
                cell_headers[cell_index] = uvec2(writable, offset);
            } else {
                atomicAdd(allocator[1], 1u);
                wg_start = max_entries;
                cell_headers[cell_index] = uvec2(0u, 0u);
            }
        }
    }

    barrier();

    uint start = wg_start;
    uint max_entries = g.counts.z;
    if (start < max_entries) {
        uint writable = min(total_found, max_entries - start);
        for (uint k = lane; k < writable; k = k + 64u) {
            cell_indices[start + k] = wg_items[k];
        }
    }
}
#endif
