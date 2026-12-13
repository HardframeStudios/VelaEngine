// QAVR v3 Render Stage:
// 1. Exact Mara-McGuire Ray-Sphere Macro Quads (`TriangleStrip`, exact round silhouette + frag_depth)
// 2. Zero-Indirection RGB565 + 16-bit IEEE Reverse-Z Micro-Splat Fullscreen Resolve

import package::lighting::tonemap;

struct CloudFrame {
    view: mat4x4f,
    inv_view: mat4x4f,
    proj_params: vec4f,   // fx, fy, proj_z, proj_w
    viewport: vec4f,      // width, height, near, far
    sun_view: vec4f,
    radiance: vec4f,
    sky: vec4f,
    ground: vec4f,
    config: vec4u,        // width_u, height_u, max_tiles, max_macro
    batch_u: vec4u,
    batch_bounds: vec4f,
    tuning: vec4f,        // split_px, lod_density, time_seconds, ortho_flag
}

struct Sphere {
    center_radius: vec4f,
    albedo_roughness: u32,
    emission_rg: u32,
    emission_b_metallic: u32,
    orbital: u32,
}

@group(0) @binding(0) var<uniform> frame: CloudFrame;
@group(0) @binding(1) var<storage, read> macro_spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> micro_vis: array<u32>;

fn axis_bounds(ca: f32, cz: f32, r: f32, near_z: f32) -> vec2f {
    let d2 = ca * ca + cz * cz;
    let r2 = r * r;
    if d2 <= r2 {
        return vec2f(-1e4, 1e4);
    }
    let t = sqrt(d2 - r2);
    let inv_d2 = 1.0 / d2;
    let near_dz = cz - near_z;
    let h = sqrt(max(0.0, r2 - near_dz * near_dz));

    let dx_l = (ca * t - cz * r) * inv_d2;
    let dz_l = (cz * t + ca * r) * inv_d2;
    let lo = select((ca - h) / near_z, dx_l / dz_l, t * dz_l > near_z);

    let dx_r = (ca * t + cz * r) * inv_d2;
    let dz_r = (cz * t - ca * r) * inv_d2;
    let hi = select((ca + h) / near_z, dx_r / dz_r, t * dz_r > near_z);
    return vec2f(lo, hi);
}

fn shade_sphere(s: Sphere, n_view: vec3f, v_view: vec3f) -> vec3f {
    let ar = unpack4x8unorm(s.albedo_roughness);
    let erg = unpack2x16float(s.emission_rg);
    let ebm = unpack2x16float(s.emission_b_metallic);
    let base = ar.rgb;
    let rough = max(ar.w, 0.08);
    let emission = vec3f(erg.x, erg.y, ebm.x);
    let metal = clamp(ebm.y, 0.0, 1.0);

    let l = frame.sun_view.xyz;
    let h = normalize(v_view + l);
    let nl = max(dot(n_view, l), 0.0);
    let nv = max(dot(n_view, v_view), 0.001);
    let nh = max(dot(n_view, h), 0.0);
    let a = rough * rough;
    let cr = cross(n_view, h);
    let nh_a = nh * a;
    let k = min(a / max(dot(cr, cr) + nh_a * nh_a, 1e-6), 453.5);
    let d_ggx = (k * k) / 3.14159265;
    let smith = 0.5 / max(mix(2.0 * nl * nv, nl + nv, a), 1e-5);
    let f0 = mix(vec3f(0.04), base, metal);
    let vh = 1.0 - clamp(dot(v_view, h), 0.0, 1.0);
    let vh2 = vh * vh;
    let f = f0 + (vec3f(1.0) - f0) * (vh2 * vh2 * vh);
    let albedo = base * (1.0 - metal);
    let direct = (albedo * (1.0 - f) / 3.14159265 + f * d_ggx * smith) * frame.radiance.rgb * nl;

    let n_world_y = (frame.inv_view * vec4f(n_view, 0.0)).y;
    let hemi = mix(frame.ground.rgb, frame.sky.rgb, n_world_y * 0.5 + 0.5);
    let rim = pow(1.0 - nv, 3.0);
    let ao = 0.55 + 0.45 * nv;
    let ambient = hemi * (albedo * (1.0 - f0) + f0 * (1.0 - 0.5 * rough)) * ao;
    return tonemap(emission + ambient + direct + (base * 0.20 + emission * 0.45) * rim);
}

fn unpack_rgb565(p: u32) -> vec3f {
    let r = f32((p >> 11u) & 31u) * (1.0 / 31.0);
    let g = f32((p >> 5u) & 63u) * (1.0 / 63.0);
    let b = f32(p & 31u) * (1.0 / 31.0);
    let s = vec3f(r, g, b);
    return s * s;
}

struct MacroIn {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) c_view: vec3f,
    @location(1) @interpolate(flat) radius: f32,
    @location(2) @interpolate(flat) macro_idx: u32,
}

struct DepthFragOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

@vertex fn macro_vs(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> MacroIn {
    if iid >= frame.config.w {
        return MacroIn(vec4f(2.0, 2.0, 0.0, 1.0), vec3f(0.0), 0.0, 0u);
    }
    let s = macro_spheres[iid];
    let c_view = (frame.view * vec4f(s.center_radius.xyz, 1.0)).xyz;
    let r = s.center_radius.w;
    let cz = -c_view.z;
    let near_z = frame.viewport.z;
    let is_ortho = frame.tuning.w > 0.5;
    let bx = select(
        axis_bounds(c_view.x, cz, r, near_z) * frame.proj_params.x,
        vec2f(c_view.x - r, c_view.x + r) * frame.proj_params.x,
        is_ortho,
    );
    let by = select(
        axis_bounds(c_view.y, cz, r, near_z) * frame.proj_params.y,
        vec2f(c_view.y - r, c_view.y + r) * frame.proj_params.y,
        is_ortho,
    );
    let pad_x = 1.0 / frame.viewport.x;
    let pad_y = 1.0 / frame.viewport.y;
    let x = select(bx.x - pad_x, bx.y + pad_x, (vid & 1u) != 0u);
    let y = select(by.x - pad_y, by.y + pad_y, (vid & 2u) != 0u);
    let front_z = max(cz - r, near_z);
    let rev_z = select(
        -frame.proj_params.z + frame.proj_params.w / front_z,
        frame.proj_params.z * (-front_z) + frame.proj_params.w,
        is_ortho,
    );
    return MacroIn(vec4f(x, y, clamp(rev_z, 0.0, 1.0), 1.0), c_view, r, iid);
}

@fragment fn macro_fs(i: MacroIn) -> DepthFragOut {
    let ndc_x = (i.clip.x / frame.viewport.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (i.clip.y / frame.viewport.y) * 2.0;
    let is_ortho = frame.tuning.w > 0.5;
    var n_view: vec3f;
    var v_view: vec3f;
    var rev_z: f32;

    if is_ortho {
        let ox = ndc_x / frame.proj_params.x;
        let oy = ndc_y / frame.proj_params.y;
        let dx = ox - i.c_view.x;
        let dy = oy - i.c_view.y;
        let discrim = i.radius * i.radius - (dx * dx + dy * dy);
        if discrim < 0.0 {
            discard;
        }
        let dz = sqrt(discrim);
        let z_hit = i.c_view.z + dz;
        if -z_hit < frame.viewport.z {
            discard;
        }
        rev_z = clamp(frame.proj_params.z * z_hit + frame.proj_params.w, 0.0, 1.0);
        n_view = normalize(vec3f(dx, dy, dz));
        v_view = vec3f(0.0, 0.0, 1.0);
    } else {
        let d = normalize(vec3f(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, -1.0));
        let b = dot(i.c_view, d);
        let o_perp = i.c_view - b * d;
        let discrim = i.radius * i.radius - dot(o_perp, o_perp);
        if discrim < 0.0 {
            discard;
        }
        let t = b - sqrt(discrim);
        let p_view = t * d;
        let z_dist = -p_view.z;
        if z_dist < frame.viewport.z {
            discard;
        }
        rev_z = clamp(-frame.proj_params.z + frame.proj_params.w / z_dist, 0.0, 1.0);
        let n_raw = p_view - i.c_view;
        n_view = select(-d, normalize(n_raw), dot(n_raw, n_raw) > 1e-10);
        v_view = -d;
    }

    let s = macro_spheres[i.macro_idx];
    return DepthFragOut(vec4f(shade_sphere(s, n_view, v_view), 1.0), rev_z);
}

@vertex fn micro_vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    return vec4f(x, y, 0.0, 1.0);
}

@fragment fn micro_fs(@builtin(position) pos: vec4f) -> DepthFragOut {
    let px = u32(pos.x);
    let py = u32(pos.y);
    let mv = micro_vis[py * frame.config.x + px];
    if mv == 0u {
        discard;
    }
    let rev_z = clamp(bitcast<f32>((mv >> 16u) << 14u), 0.0, 1.0);
    let rgb = unpack_rgb565(mv & 0xFFFFu);
    return DepthFragOut(vec4f(rgb, 1.0), rev_z);
}
