// Stage 6 — Zero-contention 64-lane cooperative Forward+ 3D froxel light culling.
// Each workgroup owns one froxel cell, tests 64 local lights per SIMD wave against
// the cell's positive-Z view-space AABB + acute spot cone, and skips global atomic
// allocation completely for empty cells.

struct GridUniform {
    view_rot_x: vec4f,
    view_rot_y: vec4f,
    view_rot_z: vec4f,
    proj_params: vec4f, // inv_fx, inv_fy, near, far
    viewport: vec4f,    // width, height, inv_w, inv_h
    z_params: vec4f,    // b, o, s, is_ortho
    grid_dims: vec4u,   // tiles_x, tiles_y, z_slices, pixel_shift
    counts: vec4u,      // num_lights, max_per_cell, max_entries, 0
}

struct GpuLocalLight {
    world_pos_radius: vec4f, // xyz = world pos, w = radius
    color_falloff: vec4f,    // xyz = linear intensity, w = falloff exponent
    spot_dir_cos: vec4f,     // xyz = world spot axis, w = cos(outer), -2 for point
    view_pos_inv_cos: vec4f, // xyz = pos-Z view pos (vx, vy, -vz), w = inv_cos_diff
}

@group(0) @binding(0) var<uniform> g: GridUniform;
@group(0) @binding(1) var<storage, read> lights: array<GpuLocalLight>;
@group(0) @binding(2) var<storage, read_write> cell_headers: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> cell_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> allocator: array<atomic<u32>>;

var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_start: u32;
var<workgroup> wg_items: array<u32, 256>;

fn depth_for_slice(slice: u32) -> f32 {
    if slice == 0u {
        return g.proj_params.z;
    }
    if slice >= g.grid_dims.z {
        return g.proj_params.w;
    }
    return (exp2(f32(slice) / max(g.z_params.z, 1e-4)) - g.z_params.y) / max(g.z_params.x, 1e-7);
}

fn sq_dist_point_aabb(p: vec3f, center: vec3f, extent: vec3f) -> f32 {
    let q = max(abs(p - center) - extent, vec3f(0.0));
    return dot(q, q);
}

fn world_dir_to_posz_view(d: vec3f) -> vec3f {
    return vec3f(
        dot(g.view_rot_x.xyz, d),
        dot(g.view_rot_y.xyz, d),
        -dot(g.view_rot_z.xyz, d),
    );
}

// Conservative sphere-vs-cone rejection for spotlight bounds using pure dot products
// (no cross-product singularities when the cell center lies directly on the cone axis).
fn sphere_overlaps_cone(
    apex: vec3f,
    axis: vec3f,
    range: f32,
    cos_outer: f32,
    center: vec3f,
    sphere_r: f32,
) -> bool {
    let v = center - apex;
    let proj = dot(v, axis);
    if proj < -sphere_r || proj > range + sphere_r {
        return false;
    }
    let v_len2 = dot(v, v);
    let perp2 = max(v_len2 - proj * proj, 0.0);
    let sin_outer = sqrt(max(1.0 - cos_outer * cos_outer, 0.0));
    let closest = cos_outer * sqrt(perp2) - sin_outer * proj;
    return closest <= sphere_r;
}

@compute @workgroup_size(1, 1, 1)
fn light_grid_reset_cs() {
    atomicStore(&allocator[0], 0u);
    atomicStore(&allocator[1], 0u);
}

@compute @workgroup_size(64, 1, 1)
fn light_grid_injection_cs(
    @builtin(workgroup_id) wgid: vec3u,
    @builtin(local_invocation_index) lane: u32,
) {
    if any(wgid >= g.grid_dims.xyz) {
        return;
    }

    if lane == 0u {
        atomicStore(&wg_count, 0u);
        wg_start = 0u;
    }
    workgroupBarrier();

    let cell_index = (wgid.z * g.grid_dims.y + wgid.y) * g.grid_dims.x + wgid.x;
    let min_z = depth_for_slice(wgid.z);
    let max_z = depth_for_slice(wgid.z + 1u);

    let tile_px = f32(1u << g.grid_dims.w);
    let ndc_step = vec2f(2.0, -2.0) * (tile_px * g.viewport.zw);
    let tile_ndc_a = vec2f(-1.0, 1.0) + vec2f(wgid.xy) * ndc_step;
    let tile_ndc_b = tile_ndc_a + ndc_step;
    let ndc_lo = min(tile_ndc_a, tile_ndc_b);
    let ndc_hi = max(tile_ndc_a, tile_ndc_b);

    let is_ortho = g.z_params.w > 0.5;
    let s_near = select(min_z, 1.0, is_ortho);
    let s_far = select(max_z, 1.0, is_ortho);

    let lo_near = ndc_lo * g.proj_params.xy * s_near;
    let hi_near = ndc_hi * g.proj_params.xy * s_near;
    let lo_far = ndc_lo * g.proj_params.xy * s_far;
    let hi_far = ndc_hi * g.proj_params.xy * s_far;

    let aabb_min = vec3f(min(lo_near, lo_far), min_z);
    let aabb_max = vec3f(max(hi_near, hi_far), max_z);
    let cell_center = (aabb_min + aabb_max) * 0.5;
    let cell_extent = (aabb_max - aabb_min) * 0.5;
    let cell_sphere_r = length(cell_extent);

    let num_lights = g.counts.x;
    let cap = min(g.counts.y, 256u);

    for (var base = 0u; base < num_lights; base = base + 64u) {
        let idx = base + lane;
        if idx < num_lights {
            let light = lights[idx];
            let lpos = light.view_pos_inv_cos.xyz;
            let rad = light.world_pos_radius.w;
            if sq_dist_point_aabb(lpos, cell_center, cell_extent) < rad * rad {
                var overlaps = true;
                let cos_outer = light.spot_dir_cos.w;
                if cos_outer > -1.5 {
                    let axis_v = normalize(world_dir_to_posz_view(light.spot_dir_cos.xyz));
                    overlaps = sphere_overlaps_cone(
                        lpos,
                        axis_v,
                        rad,
                        cos_outer,
                        cell_center,
                        cell_sphere_r,
                    );
                }
                if overlaps {
                    let slot = atomicAdd(&wg_count, 1u);
                    if slot < cap {
                        wg_items[slot] = idx;
                    }
                }
            }
        }
    }

    workgroupBarrier();

    let total_found = min(atomicLoad(&wg_count), cap);
    if lane == 0u {
        if total_found == 0u {
            cell_headers[cell_index] = vec2u(0u, 0u);
        } else {
            let offset = atomicAdd(&allocator[0], total_found);
            let max_entries = g.counts.z;
            if offset < max_entries {
                let writable = min(total_found, max_entries - offset);
                wg_start = offset;
                cell_headers[cell_index] = vec2u(writable, offset);
            } else {
                atomicAdd(&allocator[1], 1u);
                wg_start = max_entries;
                cell_headers[cell_index] = vec2u(0u, 0u);
            }
        }
    }

    workgroupBarrier();

    let start = wg_start;
    let max_entries = g.counts.z;
    if start < max_entries {
        let writable = min(total_found, max_entries - start);
        for (var k = lane; k < writable; k = k + 64u) {
            cell_indices[start + k] = wg_items[k];
        }
    }
}
