// QAVR v3 Render Stage:
// 1. Exact Mara-McGuire Ray-Sphere Macro Quads (`TriangleStrip`, exact round silhouette + frag_depth)
// 2. Zero-Indirection RGB555 + 17-bit rounded IEEE Reverse-Z Micro-Splat Fullscreen Resolve
// 3. Additive Analytical GTO / Volumetric Orbital Glow Quads (Early-Z `GreaterEqual`, depth write off)

import package::cloud_common::{
    CloudFrame,
    Sphere,
    axis_bounds,
    eval_orbital_glow,
    shade_pbr,
    unpack_micro_depth,
    unpack_rgb555,
};
import package::lighting::tonemap;

@group(0) @binding(0) var<uniform> frame: CloudFrame;
@group(0) @binding(1) var<storage, read> macro_spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> micro_vis: array<u32>;
@group(0) @binding(3) var<storage, read> orbital_spheres: array<Sphere>;

fn shade_sphere(s: Sphere, n_view: vec3f, v_view: vec3f) -> vec3f {
    let ar = unpack4x8unorm(s.albedo_roughness);
    let erg = unpack2x16float(s.emission_rg);
    let ebm = unpack2x16float(s.emission_b_metallic);
    return shade_pbr(
        frame.sun_view.xyz,
        frame.radiance.rgb,
        frame.sky.rgb,
        frame.ground.rgb,
        frame.inv_view,
        ar.rgb,
        max(ar.w, 0.08),
        vec3f(erg.x, erg.y, ebm.x),
        clamp(ebm.y, 0.0, 1.0),
        n_view,
        v_view,
    );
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
    let near_z = frame.viewport.z;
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
        let z0 = i.c_view.z + dz;
        let z1 = i.c_view.z - dz;
        if -z0 >= near_z {
            rev_z = clamp(frame.proj_params.z * z0 + frame.proj_params.w, 0.0, 1.0);
            n_view = normalize(vec3f(dx, dy, dz));
        } else if -z1 >= near_z {
            rev_z = clamp(frame.proj_params.z * z1 + frame.proj_params.w, 0.0, 1.0);
            n_view = normalize(vec3f(-dx, -dy, dz));
        } else {
            discard;
        }
        v_view = vec3f(0.0, 0.0, 1.0);
    } else {
        let d = normalize(vec3f(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, -1.0));
        let b = dot(i.c_view, d);
        let o_perp = i.c_view - b * d;
        let discrim = i.radius * i.radius - dot(o_perp, o_perp);
        if discrim < 0.0 {
            discard;
        }
        let s = sqrt(discrim);
        let p0 = (b - s) * d;
        let z0 = -p0.z;
        var p_view = p0;
        var z_dist = z0;
        var inside = false;
        if z0 < near_z {
            let p1 = (b + s) * d;
            let z1 = -p1.z;
            if z1 < near_z {
                discard;
            }
            p_view = p1;
            z_dist = z1;
            inside = true;
        }
        rev_z = clamp(-frame.proj_params.z + frame.proj_params.w / z_dist, 0.0, 1.0);
        let n_raw = select(p_view - i.c_view, i.c_view - p_view, inside);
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
    if px >= frame.config.x || py >= frame.config.y {
        discard;
    }
    let mv = micro_vis[py * frame.config.x + px];
    if mv == 0u {
        discard;
    }
    let rev_z = unpack_micro_depth(mv);
    let rgb = unpack_rgb555(mv & 0x7FFFu);
    return DepthFragOut(vec4f(rgb, 1.0), rev_z);
}

@vertex fn orbital_vs(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> MacroIn {
    if iid >= frame.extra_u.x {
        return MacroIn(vec4f(2.0, 2.0, 0.0, 1.0), vec3f(0.0), 0.0, 0u);
    }
    let s = orbital_spheres[iid];
    let c_view = (frame.view * vec4f(s.center_radius.xyz, 1.0)).xyz;
    let r = s.center_radius.w;
    let cz = -c_view.z;
    let near_z = frame.viewport.z;
    let bx = axis_bounds(c_view.x, cz, r, near_z) * frame.proj_params.x;
    let by = axis_bounds(c_view.y, cz, r, near_z) * frame.proj_params.y;
    let pad_x = 1.0 / frame.viewport.x;
    let pad_y = 1.0 / frame.viewport.y;
    let x = select(bx.x - pad_x, bx.y + pad_x, (vid & 1u) != 0u);
    let y = select(by.x - pad_y, by.y + pad_y, (vid & 2u) != 0u);
    let front_z = max(cz - r, near_z);
    let rev_z = clamp(-frame.proj_params.z + frame.proj_params.w / front_z, 0.0, 1.0);
    return MacroIn(vec4f(x, y, rev_z, 1.0), c_view, r, iid);
}

@fragment fn orbital_fs(i: MacroIn) -> @location(0) vec4f {
    let ndc_x = (i.clip.x / frame.viewport.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (i.clip.y / frame.viewport.y) * 2.0;
    let d = normalize(vec3f(ndc_x / frame.proj_params.x, ndc_y / frame.proj_params.y, -1.0));
    let s = orbital_spheres[i.macro_idx];
    let glow = eval_orbital_glow(s.orbital, i.radius, i.c_view, d, frame.inv_view, frame.tuning.z);
    if dot(glow, glow) <= 1e-7 {
        discard;
    }
    return vec4f(tonemap(glow), 1.0);
}
