#version 450
// Stage 4 — Cosine-domain horizon GTAO + analytical world Bent Normals + cross-bilateral filter.
// Inner marching loop tracks raw elevation cosines with zero `acos` calls; polynomial `acos_fast`
// runs only twice per slice after the loop finishes.

#include "common.glsl"

layout(std140, set = 0, binding = 0) uniform GtaoUniform {
    vec4 view_rot_x;
    vec4 view_rot_y;
    vec4 view_rot_z;
    vec4 inv_view_x;
    vec4 inv_view_y;
    vec4 inv_view_z;
    vec4 proj_params; // inv_fx, inv_fy, near, far
    vec4 viewport;    // full_w, full_h, out_w, out_h
    vec4 tuning;      // max_screen_frac, thickness_frac, reject_power, is_ortho
    uvec4 counts;     // slice_count, steps_per_slice, downsample, frame_mod8
} u;

layout(set = 0, binding = 1) uniform texture2D depth_tex;
layout(set = 0, binding = 2) uniform utexture2D vis_tex;
layout(rgba8, set = 0, binding = 3) uniform writeonly image2D out_tex;

#ifdef ENTRY_gtao_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

vec3 to_posz_view_dir(vec3 w) {
    float vx = dot(u.view_rot_x.xyz, w);
    float vy = dot(u.view_rot_y.xyz, w);
    float vz = dot(u.view_rot_z.xyz, w);
    return vec3(vx, vy, -vz);
}

vec3 from_posz_view_dir(vec3 v) {
    vec3 vela_v = vec3(v.x, v.y, -v.z);
    return vec3(
        dot(u.inv_view_x.xyz, vela_v),
        dot(u.inv_view_y.xyz, vela_v),
        dot(u.inv_view_z.xyz, vela_v)
    );
}

float load_depth_clamped(vec2 uv) {
    ivec2 max_coord = ivec2(int(u.viewport.x) - 1, int(u.viewport.y) - 1);
    ivec2 px = clamp(ivec2(uv * u.viewport.xy), ivec2(0), max_coord);
    return texelFetch(depth_tex, px, 0).r;
}

vec3 uv_to_posz_view(vec2 uv, float z_ndc) {
    bool is_ortho = u.tuning.w > 0.5;
    float d = view_depth_from_ndc(z_ndc, u.proj_params.z, u.proj_params.w, is_ortho);
    vec3 p = reconstruct_view_pos(uv, d, u.proj_params.xy, is_ortho);
    return vec3(p.x, p.y, -p.z);
}

void main() {
    uvec3 gid = gl_GlobalInvocationID;
    uvec2 out_size = uvec2(uint(u.viewport.z), uint(u.viewport.w));
    if (gid.x >= out_size.x || gid.y >= out_size.y) {
        return;
    }

    ivec2 full_size = ivec2(int(u.viewport.x), int(u.viewport.y));
    ivec2 src_px = min(ivec2(gid.xy * u.counts.z + (u.counts.z >> 1u)), full_size - ivec2(1));
    float z_ndc = texelFetch(depth_tex, src_px, 0).r;
    if (z_ndc <= 0.0) {
        imageStore(out_tex, ivec2(gid.xy), vec4(0.5, 1.0, 0.5, 1.0));
        return;
    }

    vec2 uv = (vec2(src_px) + vec2(0.5)) / u.viewport.xy;
    vec3 world_n = unpack_oct_normal(texelFetch(vis_tex, src_px, 0).y);
    vec3 pos_v = uv_to_posz_view(uv, z_ndc);
    float view_depth = pos_v.z;
    vec3 view_vec = normalize(-pos_v);
    vec3 view_n = normalize(to_posz_view_dir(world_n));

    float inv_thickness = 1.0 / max(view_depth * u.tuning.y, 0.05);
    float reject_pow = u.tuning.z;
    bool pow_is_two = abs(reject_pow - 2.0) < 1e-3;
    uint slices = max(u.counts.x, 1u);
    uint steps = max(u.counts.y, 1u);
    float step_norm = 1.0 / float(steps);
    vec2 max_rad_uv = vec2(u.tuning.x, u.tuning.x * (u.viewport.x / max(u.viewport.y, 1.0)));
    vec2 texel_uv = vec2(1.0) / u.viewport.xy;

    float r0 = spatial_noise(vec2(gid.xy), float(u.counts.w));
    float r1 = spatial_noise(vec2(gid.yx) + vec2(17.0, 31.0), float(u.counts.w));

    float vis_acc = 0.0;
    float norm_acc = 0.0;
    vec3 bent_view = vec3(0.0);

    for (uint s = 0u; s < slices; s = s + 1u) {
        float phi = ((float(s) + r0) / float(slices)) * 3.14159265;
        float cphi = cos(phi);
        float sphi = sin(phi);
        vec3 slice_dir = vec3(cphi, sphi, 0.0);
        vec2 uv_dir = vec2(cphi, -sphi);

        vec3 ortho_dir = slice_dir - dot(slice_dir, view_vec) * view_vec;
        vec3 axis = normalize(cross(slice_dir, view_vec));
        vec3 proj_n = view_n - axis * dot(view_n, axis);
        float proj_len = max(length(proj_n), 1e-4);
        float cos_n = clamp(dot(proj_n, view_vec) / proj_len, 0.0, 1.0);
        float sign_n = (dot(ortho_dir, proj_n) >= 0.0) ? 1.0 : -1.0;
        float n_angle = sign_n * acos_fast(cos_n);
        float sin_n = sign_n * sqrt(max(0.0, 1.0 - cos_n * cos_n));

        norm_acc = norm_acc + proj_len * (n_angle * sin_n + cos_n);

        float low_h0 = -sin_n;
        float low_h1 = sin_n;
        float cos_h0 = low_h0;
        float cos_h1 = low_h1;

        for (uint k = 0u; k < steps; k = k + 1u) {
            float frac = (float(k) + r1) * step_norm;
            vec2 rad_uv = (frac * frac) * max_rad_uv + texel_uv * 1.5;
            vec2 duv = rad_uv * uv_dir;

            vec2 uv0 = uv + duv;
            if (all(greaterThan(uv0, vec2(0.0))) && all(lessThan(uv0, vec2(1.0)))) {
                float d0 = load_depth_clamped(uv0);
                if (d0 > 0.0) {
                    vec3 delta0 = uv_to_posz_view(uv0, d0) - pos_v;
                    float d2_0 = dot(delta0, delta0);
                    if (d2_0 > 1e-8) {
                        float raw_c0 = dot(delta0, view_vec) * inversesqrt(d2_0);
                        float t0 = abs(delta0.z) * inv_thickness;
                        float atten0 = clamp(pow_is_two ? (t0 * t0) : pow(t0, reject_pow), 0.0, 1.0);
                        cos_h0 = max(cos_h0, mix(raw_c0, low_h0, atten0));
                    }
                }
            }

            vec2 uv1 = uv - duv;
            if (all(greaterThan(uv1, vec2(0.0))) && all(lessThan(uv1, vec2(1.0)))) {
                float d1 = load_depth_clamped(uv1);
                if (d1 > 0.0) {
                    vec3 delta1 = uv_to_posz_view(uv1, d1) - pos_v;
                    float d2_1 = dot(delta1, delta1);
                    if (d2_1 > 1e-8) {
                        float raw_c1 = dot(delta1, view_vec) * inversesqrt(d2_1);
                        float t1 = abs(delta1.z) * inv_thickness;
                        float atten1 = clamp(pow_is_two ? (t1 * t1) : pow(t1, reject_pow), 0.0, 1.0);
                        cos_h1 = max(cos_h1, mix(raw_c1, low_h1, atten1));
                    }
                }
            }
        }

        float h0 = -acos_fast(cos_h1);
        float h1 = acos_fast(cos_h0);
        float arc0 = (cos_n + 2.0 * h0 * sin_n - cos(2.0 * h0 - n_angle)) * 0.25;
        float arc1 = (cos_n + 2.0 * h1 * sin_n - cos(2.0 * h1 - n_angle)) * 0.25;
        vis_acc = vis_acc + proj_len * (arc0 + arc1);

        float t0 = (6.0 * sin(h0 - n_angle) - sin(3.0 * h0 - n_angle)
            + 6.0 * sin(h1 - n_angle) - sin(3.0 * h1 - n_angle)
            + 16.0 * sin_n - 3.0 * (sin(h0 + n_angle) + sin(h1 + n_angle))) / 12.0;
        float t1 = (-cos(3.0 * h0 - n_angle) - cos(3.0 * h1 - n_angle)
            + 8.0 * cos_n - 3.0 * (cos(h0 + n_angle) + cos(h1 + n_angle))) / 12.0;
        vec3 local_bn = vec3(slice_dir.x * t0, slice_dir.y * t0, -t1);
        mat3 rot = rotation_between(vec3(0.0, 0.0, -1.0), view_vec);
        bent_view = bent_view + (rot * local_bn) * proj_len;
    }

    float visibility = clamp(vis_acc / max(norm_acc, 1e-4), 0.04, 1.0);
    float bent_len = length(bent_view);
    vec3 world_bent = (bent_len > 1e-4)
        ? normalize(from_posz_view_dir(bent_view / max(bent_len, 1e-5)))
        : world_n;
    imageStore(out_tex, ivec2(gid.xy), vec4(world_bent * 0.5 + vec3(0.5), visibility));
}
#endif

#ifdef ENTRY_gtao_filter_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 4) uniform texture2D raw_gtao;

// One invocation filters the block of pixels around one traced sample. All of
// them read the same 3x3 samples, and neighbouring blocks share most of those.
const int TILE = 10;
shared vec4 tile_geometry[100]; // normal, view depth (negative = no surface)
shared vec4 tile_trace[100];

void main() {
    ivec2 full_size = ivec2(int(u.viewport.x), int(u.viewport.y));
    ivec2 raw_size = ivec2(int(u.viewport.z), int(u.viewport.w));
    int ds = max(int(u.counts.z), 1);
    bool is_ortho = u.tuning.w > 0.5;
    ivec2 corner = ivec2(gl_WorkGroupID.xy) * 8 - ivec2(1);
    for (int i = int(gl_LocalInvocationIndex); i < TILE * TILE; i = i + 64) {
        ivec2 p = clamp(corner + ivec2(i % TILE, i / TILE), ivec2(0), raw_size - ivec2(1));
        ivec2 fpx = min(p * ds + ivec2(ds >> 1), full_size - ivec2(1));
        float sz = texelFetch(depth_tex, fpx, 0).r;
        float sd = (sz > 0.0) ? view_depth_from_ndc(sz, u.proj_params.z, u.proj_params.w, is_ortho) : -1.0;
        tile_geometry[i] = vec4(unpack_oct_normal(texelFetch(vis_tex, fpx, 0).y), sd);
        tile_trace[i] = texelFetch(raw_gtao, p, 0);
    }
    barrier();

    ivec2 block = ivec2(gl_GlobalInvocationID.xy);
    ivec2 local = ivec2(gl_LocalInvocationID.xy);
    float inv_sigma2 = 0.72134752 / max(float(ds) * float(ds) * 2.25, 1.0);
    for (int k = 0; k < ds * ds; k = k + 1) {
        ivec2 center_px = block * ds + ivec2(k % ds, k / ds);
        if (center_px.x >= full_size.x || center_px.y >= full_size.y) {
            continue;
        }
        float center_z = texelFetch(depth_tex, center_px, 0).r;
        if (center_z <= 0.0) {
            imageStore(out_tex, center_px, vec4(0.5, 1.0, 0.5, 1.0));
            continue;
        }
        float center_d = view_depth_from_ndc(center_z, u.proj_params.z, u.proj_params.w, is_ortho);
        vec3 center_n = unpack_oct_normal(texelFetch(vis_tex, center_px, 0).y);
        float depth_scale = 1.44269504 / max(center_d * 0.06, 0.03);

        vec3 sum_bn = vec3(0.0);
        float sum_ao = 0.0;
        float w_sum = 0.0;
        for (int dy = 0; dy < 3; dy = dy + 1) {
            for (int dx = 0; dx < 3; dx = dx + 1) {
                int i = (local.y + dy) * TILE + local.x + dx;
                vec4 geometry = tile_geometry[i];
                if (geometry.w < 0.0) {
                    continue;
                }
                ivec2 p = clamp(block + ivec2(dx, dy) - ivec2(1), ivec2(0), raw_size - ivec2(1));
                ivec2 fpx = min(p * ds + ivec2(ds >> 1), full_size - ivec2(1));
                float nd = max(dot(center_n, geometry.xyz), 0.0);
                float nd2 = nd * nd;
                float nd4 = nd2 * nd2;
                float w_n = nd4 * nd4;
                vec2 dxy = vec2(fpx - center_px);
                // Depth and distance falloff share one exponential.
                float w = w_n * exp2(-(abs(geometry.w - center_d) * depth_scale + dot(dxy, dxy) * inv_sigma2));
                vec4 raw_sample = tile_trace[i];
                sum_bn = sum_bn + (raw_sample.rgb * 2.0 - vec3(1.0)) * w;
                sum_ao = sum_ao + raw_sample.a * w;
                w_sum = w_sum + w;
            }
        }

        bool valid = w_sum > 1e-4;
        float final_ao = valid ? clamp(sum_ao / max(w_sum, 1e-4), 0.04, 1.0) : 1.0;
        float bn_len = length(sum_bn);
        vec3 final_bn = (valid && bn_len > 1e-4) ? (sum_bn / max(bn_len, 1e-5)) : center_n;
        imageStore(out_tex, center_px, vec4(final_bn * 0.5 + vec3(0.5), final_ao));
    }
}
#endif
