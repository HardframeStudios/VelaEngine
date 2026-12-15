#version 450
// Implementation 5 (Pass 2/2): Energy-Conserving Front-to-Back Froxel Ray Integration
// (Hillaire, Frostbite SIGGRAPH 2015) using removable-singularity phi1(-u) and corner-FOV
// Euclidean step lengths ds_k = dz_k / |v_z|.

#include "fog_common.glsl"

layout(std140, set = 0, binding = 0) uniform FroxelUniform {
    mat4 inv_clip_rel;
    mat4 prev_clip_rel;
    mat4 cascade_vp[4];
    mat4 movable_vp[4];
    vec4 cascade_end;
    vec4 view_z_row;
    vec4 eye_and_near;
    vec4 sun_dir_max;
    vec4 sun_rad_hist;
    vec4 sky_ambient;
    vec4 ground_ambient;
    vec4 froxel_z_params;
    vec4 light_z_params;
    vec4 jitter_and_ms;
    vec4 ms_params;
    vec4 layer0;
    vec4 layer1;
    vec4 inscatter_and_sun;
    vec4 phase_a;
    vec4 phase_b;
    uvec4 froxel_dims;
    uvec4 light_grid_dims;
    uvec4 lfv_dims;
    uvec4 flags;
    vec4 camera_depth;
} fx;

layout(set = 0, binding = 1) uniform texture3D scatter_in;
layout(set = 0, binding = 2, rgba16f) uniform writeonly image3D integrated_out;

layout(set = 0, binding = 3) uniform texture3D history_tex;
layout(set = 0, binding = 4) uniform sampler linear_sampler;
layout(set = 0, binding = 5, rgba16f) uniform writeonly image3D history_out;

float froxel_depth_edge(float slice) {
    return max(exp2(slice / fx.froxel_z_params.z) - fx.froxel_z_params.y, 0.0) / max(fx.froxel_z_params.x, 1e-12);
}

// Scatter has finished on the whole grid. Read the six axial neighbours
// from this frame, including across workgroup boundaries, never from history.
vec4 resolve_scatter(ivec3 cell, vec3 center_rel) {
    vec4 raw = texelFetch(scatter_in, cell, 0);
    vec4 curr = vec4(raw.xyz, abs(raw.w));
    if ((fx.flags.w & 256u) == 0u || raw.w <= 0.0) { return curr; }
    vec4 prev = fx.prev_clip_rel * vec4(center_rel, 1.0);
    if (prev.w <= 1e-4) { return curr; }
    vec2 uv = vec2(0.5) + vec2(0.5, -0.5) * (prev.xy / prev.w);
    float depth = (fx.camera_depth.z > 0.5) ? mix(fx.camera_depth.y, fx.camera_depth.x, prev.z / prev.w) : prev.w;
    vec4 zp = fx.froxel_z_params;
    float w = log2(max(depth * zp.x + zp.y, 1.0)) * zp.z * zp.w;
    vec3 uvw = vec3(uv, w);
    if (any(lessThanEqual(uvw, vec3(0.0))) || any(greaterThanEqual(uvw, vec3(1.0)))) { return curr; }
    vec4 history = textureLod(sampler3D(history_tex, linear_sampler), uvw, 0.0);
    vec4 lo = curr;
    vec4 hi = curr;
    ivec3 last = ivec3(fx.froxel_dims.xyz) - ivec3(1);
    for (int axis = 0; axis < 3; axis = axis + 1) {
        ivec3 delta = ivec3(0);
        delta[axis] = 1;
        vec4 a = abs(texelFetch(scatter_in, max(cell - delta, ivec3(0)), 0));
        vec4 b = abs(texelFetch(scatter_in, min(cell + delta, last), 0));
        lo = min(lo, min(a, b));
        hi = max(hi, max(a, b));
    }
    // Reject disocclusions and large lighting steps even on a high-contrast edge.
    vec4 difference = abs(curr - history);
    if (any(greaterThan(difference, max(curr, history) * 0.5))) { return curr; }
    return mix(curr, clamp(history, lo, hi), fx.sun_rad_hist.w);
}

#ifdef ENTRY_froxel_integrate_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= fx.froxel_dims.x || gid.y >= fx.froxel_dims.y) {
        return;
    }

    vec2 uv = (vec2(gid) + vec2(0.5)) / vec2(fx.froxel_dims.xy);
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 h = fx.inv_clip_rel * vec4(ndc.x, ndc.y, 0.0, 1.0);
    float wh = (abs(h.w) < 1e-18) ? ((h.w < 0.0) ? -1e-18 : 1e-18) : h.w;
    vec3 offset;
    vec3 ray_dir = volume_ray(h.xyz / wh, fx.view_z_row.xyz, fx.camera_depth.z > 0.5, offset);
    float inv_cos = 1.0 / axial_rate(fx.view_z_row.xyz, ray_dir);

    vec3 accum_l = vec3(0.0);
    float accum_t = 1.0;
    float z_prev = froxel_depth_edge(0.0);
    uint nz = fx.froxel_dims.z;

    for (uint z = 0u; z < nz; z = z + 1u) {
        float z_next = froxel_depth_edge(float(z + 1u));
        float ds = max(z_next - z_prev, 1e-5) * inv_cos;
        z_prev = z_next;

        ivec3 cell = ivec3(gid.x, gid.y, z);
        float center = froxel_depth_edge(float(z) + 0.5);
        vec4 s_ext = resolve_scatter(cell, offset + ray_dir * (center * inv_cos));
        imageStore(history_out, cell, s_ext);
        float sigma_t = max(s_ext.w, 0.0);
        float u = sigma_t * ds;
        float t_slice = exp(-u);
        vec3 step_l = s_ext.rgb * (ds * phi1_neg(u));

        accum_l = accum_l + accum_t * step_l;
        accum_t = accum_t * t_slice;
        imageStore(integrated_out, cell, sanitize_positive_finite(vec4(accum_l, accum_t)));
    }
}
#endif
