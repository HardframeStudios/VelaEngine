// Stage 4 — Cosine-domain horizon GTAO + analytical world Bent Normals + cross-bilateral filter.
// Inner marching loop tracks raw elevation cosines with zero `acos` calls; polynomial `acos_fast`
// runs only twice per slice after the loop finishes.

import package::common::{
    acos_fast,
    reconstruct_view_pos,
    rotation_between,
    spatial_noise,
    unpack_oct_normal,
    view_depth_from_ndc,
};

struct GtaoUniform {
    view_rot_x: vec4f,
    view_rot_y: vec4f,
    view_rot_z: vec4f,
    inv_view_x: vec4f,
    inv_view_y: vec4f,
    inv_view_z: vec4f,
    proj_params: vec4f, // inv_fx, inv_fy, near, far
    viewport: vec4f,    // full_w, full_h, out_w, out_h
    tuning: vec4f,      // max_screen_frac, thickness_frac, reject_power, is_ortho
    counts: vec4u,      // slice_count, steps_per_slice, downsample, frame_mod8
}

@group(0) @binding(0) var<uniform> u: GtaoUniform;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var vis_tex: texture_2d<u32>;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var raw_gtao: texture_2d<f32>;

fn to_posz_view_dir(w: vec3f) -> vec3f {
    let vx = dot(u.view_rot_x.xyz, w);
    let vy = dot(u.view_rot_y.xyz, w);
    let vz = dot(u.view_rot_z.xyz, w);
    return vec3f(vx, vy, -vz);
}

fn from_posz_view_dir(v: vec3f) -> vec3f {
    let vela_v = vec3f(v.x, v.y, -v.z);
    return vec3f(
        dot(u.inv_view_x.xyz, vela_v),
        dot(u.inv_view_y.xyz, vela_v),
        dot(u.inv_view_z.xyz, vela_v),
    );
}

fn load_depth_clamped(uv: vec2f) -> f32 {
    let max_coord = vec2i(i32(u.viewport.x) - 1, i32(u.viewport.y) - 1);
    let px = clamp(vec2i(uv * u.viewport.xy), vec2i(0), max_coord);
    return textureLoad(depth_tex, px, 0).r;
}

fn uv_to_posz_view(uv: vec2f, z_ndc: f32) -> vec3f {
    let is_ortho = u.tuning.w > 0.5;
    let d = view_depth_from_ndc(z_ndc, u.proj_params.z, u.proj_params.w, is_ortho);
    let p = reconstruct_view_pos(uv, d, u.proj_params.xy, is_ortho);
    return vec3f(p.x, p.y, -p.z);
}

@compute @workgroup_size(8, 8, 1)
fn gtao_cs(@builtin(global_invocation_id) gid: vec3u) {
    let out_size = vec2u(u32(u.viewport.z), u32(u.viewport.w));
    if gid.x >= out_size.x || gid.y >= out_size.y {
        return;
    }

    let full_size = vec2i(i32(u.viewport.x), i32(u.viewport.y));
    let src_px = min(vec2i(gid.xy * u.counts.z + (u.counts.z >> 1u)), full_size - vec2i(1));
    let z_ndc = textureLoad(depth_tex, src_px, 0).r;
    if z_ndc <= 0.0 {
        textureStore(out_tex, vec2i(gid.xy), vec4f(0.5, 1.0, 0.5, 1.0));
        return;
    }

    let uv = (vec2f(src_px) + vec2f(0.5)) / u.viewport.xy;
    let world_n = unpack_oct_normal(textureLoad(vis_tex, src_px, 0).y);
    let pos_v = uv_to_posz_view(uv, z_ndc);
    let view_depth = pos_v.z;
    let view_vec = normalize(-pos_v);
    let view_n = normalize(to_posz_view_dir(world_n));

    let inv_thickness = 1.0 / max(view_depth * u.tuning.y, 0.05);
    let reject_pow = u.tuning.z;
    let pow_is_two = abs(reject_pow - 2.0) < 1e-3;
    let slices = max(u.counts.x, 1u);
    let steps = max(u.counts.y, 1u);
    let step_norm = 1.0 / f32(steps);
    let max_rad_uv = vec2f(u.tuning.x, u.tuning.x * (u.viewport.x / max(u.viewport.y, 1.0)));
    let texel_uv = vec2f(1.0) / u.viewport.xy;

    let r0 = spatial_noise(vec2f(gid.xy), f32(u.counts.w));
    let r1 = spatial_noise(vec2f(gid.yx) + vec2f(17.0, 31.0), f32(u.counts.w));

    var vis_acc = 0.0;
    var norm_acc = 0.0;
    var bent_view = vec3f(0.0);

    for (var s = 0u; s < slices; s = s + 1u) {
        let phi = ((f32(s) + r0) / f32(slices)) * 3.14159265;
        let cphi = cos(phi);
        let sphi = sin(phi);
        let slice_dir = vec3f(cphi, sphi, 0.0);
        let uv_dir = vec2f(cphi, -sphi);

        let ortho_dir = slice_dir - dot(slice_dir, view_vec) * view_vec;
        let axis = normalize(cross(slice_dir, view_vec));
        let proj_n = view_n - axis * dot(view_n, axis);
        let proj_len = max(length(proj_n), 1e-4);
        let cos_n = clamp(dot(proj_n, view_vec) / proj_len, 0.0, 1.0);
        let sign_n = select(-1.0, 1.0, dot(ortho_dir, proj_n) >= 0.0);
        let n_angle = sign_n * acos_fast(cos_n);
        let sin_n = sign_n * sqrt(max(0.0, 1.0 - cos_n * cos_n));

        norm_acc = norm_acc + proj_len * (n_angle * sin_n + cos_n);

        let low_h0 = -sin_n;
        let low_h1 = sin_n;
        var cos_h0 = low_h0;
        var cos_h1 = low_h1;

        for (var k = 0u; k < steps; k = k + 1u) {
            let frac = (f32(k) + r1) * step_norm;
            let rad_uv = (frac * frac) * max_rad_uv + texel_uv * 1.5;
            let duv = rad_uv * uv_dir;

            let uv0 = uv + duv;
            if all(uv0 > vec2f(0.0)) && all(uv0 < vec2f(1.0)) {
                let d0 = load_depth_clamped(uv0);
                if d0 > 0.0 {
                    let delta0 = uv_to_posz_view(uv0, d0) - pos_v;
                    let d2_0 = dot(delta0, delta0);
                    if d2_0 > 1e-8 {
                        let raw_c0 = dot(delta0, view_vec) * inverseSqrt(d2_0);
                        let t0 = abs(delta0.z) * inv_thickness;
                        let atten0 = clamp(select(pow(t0, reject_pow), t0 * t0, pow_is_two), 0.0, 1.0);
                        cos_h0 = max(cos_h0, mix(raw_c0, low_h0, atten0));
                    }
                }
            }

            let uv1 = uv - duv;
            if all(uv1 > vec2f(0.0)) && all(uv1 < vec2f(1.0)) {
                let d1 = load_depth_clamped(uv1);
                if d1 > 0.0 {
                    let delta1 = uv_to_posz_view(uv1, d1) - pos_v;
                    let d2_1 = dot(delta1, delta1);
                    if d2_1 > 1e-8 {
                        let raw_c1 = dot(delta1, view_vec) * inverseSqrt(d2_1);
                        let t1 = abs(delta1.z) * inv_thickness;
                        let atten1 = clamp(select(pow(t1, reject_pow), t1 * t1, pow_is_two), 0.0, 1.0);
                        cos_h1 = max(cos_h1, mix(raw_c1, low_h1, atten1));
                    }
                }
            }
        }

        let h0 = -acos_fast(cos_h1);
        let h1 = acos_fast(cos_h0);
        let arc0 = (cos_n + 2.0 * h0 * sin_n - cos(2.0 * h0 - n_angle)) * 0.25;
        let arc1 = (cos_n + 2.0 * h1 * sin_n - cos(2.0 * h1 - n_angle)) * 0.25;
        vis_acc = vis_acc + proj_len * (arc0 + arc1);

        let t0 = (6.0 * sin(h0 - n_angle) - sin(3.0 * h0 - n_angle)
            + 6.0 * sin(h1 - n_angle) - sin(3.0 * h1 - n_angle)
            + 16.0 * sin_n - 3.0 * (sin(h0 + n_angle) + sin(h1 + n_angle))) / 12.0;
        let t1 = (-cos(3.0 * h0 - n_angle) - cos(3.0 * h1 - n_angle)
            + 8.0 * cos_n - 3.0 * (cos(h0 + n_angle) + cos(h1 + n_angle))) / 12.0;
        let local_bn = vec3f(slice_dir.x * t0, slice_dir.y * t0, -t1);
        let rot = rotation_between(vec3f(0.0, 0.0, -1.0), view_vec);
        bent_view = bent_view + (rot * local_bn) * proj_len;
    }

    let visibility = clamp(vis_acc / max(norm_acc, 1e-4), 0.04, 1.0);
    let bent_len = length(bent_view);
    let world_bent = select(
        world_n,
        normalize(from_posz_view_dir(bent_view / max(bent_len, 1e-5))),
        bent_len > 1e-4,
    );
    textureStore(out_tex, vec2i(gid.xy), vec4f(world_bent * 0.5 + vec3f(0.5), visibility));
}

@compute @workgroup_size(8, 8, 1)
fn gtao_filter_cs(@builtin(global_invocation_id) gid: vec3u) {
    let full_size = vec2i(i32(u.viewport.x), i32(u.viewport.y));
    let center_px = vec2i(gid.xy);
    if center_px.x >= full_size.x || center_px.y >= full_size.y {
        return;
    }
    let center_z = textureLoad(depth_tex, center_px, 0).r;
    if center_z <= 0.0 {
        textureStore(out_tex, center_px, vec4f(0.5, 1.0, 0.5, 1.0));
        return;
    }
    let raw_size = vec2i(i32(u.viewport.z), i32(u.viewport.w));
    let ds = max(i32(u.counts.z), 1);
    let is_ortho = u.tuning.w > 0.5;
    let center_d = view_depth_from_ndc(center_z, u.proj_params.z, u.proj_params.w, is_ortho);
    let center_n = unpack_oct_normal(textureLoad(vis_tex, center_px, 0).y);
    let depth_scale = 1.44269504 / max(center_d * 0.06, 0.03);
    let base_p = clamp(center_px / ds, vec2i(0), raw_size - vec2i(1));
    let inv_sigma2 = 0.72134752 / max(f32(ds) * f32(ds) * 2.25, 1.0);

    var sum_bn = vec3f(0.0);
    var sum_ao = 0.0;
    var w_sum = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let p = clamp(base_p + vec2i(dx, dy), vec2i(0), raw_size - vec2i(1));
            let fpx = min(p * ds + vec2i(ds >> 1), full_size - vec2i(1));
            let sz = textureLoad(depth_tex, fpx, 0).r;
            if sz <= 0.0 {
                continue;
            }
            let sd = view_depth_from_ndc(sz, u.proj_params.z, u.proj_params.w, is_ortho);
            let sn = unpack_oct_normal(textureLoad(vis_tex, fpx, 0).y);
            let w_d = exp2(-abs(sd - center_d) * depth_scale);
            let nd = max(dot(center_n, sn), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            let w_n = nd4 * nd4;
            let dxy = vec2f(fpx - center_px);
            let w_s = exp2(-dot(dxy, dxy) * inv_sigma2);
            let w = w_d * w_n * w_s;
            let sample = textureLoad(raw_gtao, p, 0);
            sum_bn = sum_bn + (sample.rgb * 2.0 - vec3f(1.0)) * w;
            sum_ao = sum_ao + sample.a * w;
            w_sum = w_sum + w;
        }
    }

    let valid = w_sum > 1e-4;
    let final_ao = select(1.0, clamp(sum_ao / max(w_sum, 1e-4), 0.04, 1.0), valid);
    let bn_len = length(sum_bn);
    let final_bn = select(center_n, sum_bn / max(bn_len, 1e-5), valid && bn_len > 1e-4);
    textureStore(out_tex, center_px, vec4f(final_bn * 0.5 + vec3f(0.5), final_ao));
}
