#version 450
// Implementation 5 (Pass 2/2): Energy-Conserving Front-to-Back Froxel Ray Integration
// (Hillaire, Frostbite SIGGRAPH 2015) using removable-singularity phi1(-u) and corner-FOV
// Euclidean step lengths ds_k = dz_k / |v_z|.

#include "fog_common.glsl"

layout(std140, set = 0, binding = 0) uniform FroxelUniform {
    mat4 inv_clip_rel;
    mat4 prev_clip_rel;
    mat4 cascade_vp[4];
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

float froxel_depth_edge(float slice) {
    return max(exp2(slice / fx.froxel_z_params.z) - fx.froxel_z_params.y, 0.0) / max(fx.froxel_z_params.x, 1e-6);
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
    vec3 ray_dir = normalize(h.xyz / wh);
    float inv_cos = clamp(1.0 / max(dot(fx.view_z_row.xyz, ray_dir), 0.15), 1.0, 3.5);

    vec3 accum_l = vec3(0.0);
    float accum_t = 1.0;
    float z_prev = froxel_depth_edge(0.0);
    uint nz = fx.froxel_dims.z;

    for (uint z = 0u; z < nz; z = z + 1u) {
        float z_next = froxel_depth_edge(float(z + 1u));
        float ds = max(z_next - z_prev, 1e-5) * inv_cos;
        z_prev = z_next;

        vec4 s_ext = texelFetch(scatter_in, ivec3(gid.x, gid.y, z), 0);
        float sigma_t = max(s_ext.w, 0.0);
        float u = sigma_t * ds;
        float t_slice = exp(-u);
        vec3 step_l = s_ext.rgb * (ds * phi1_neg(u));

        accum_l = accum_l + accum_t * step_l;
        accum_t = accum_t * t_slice;
        imageStore(integrated_out, ivec3(gid.x, gid.y, z), vec4(accum_l, accum_t));
    }
}
#endif
