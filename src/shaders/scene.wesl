import package::lighting::{env_brdf_approx, tonemap};

struct Frame {
    clip: mat4x4f,
    shadow: mat4x4f,
    eye: vec4f,
    parallel: vec4f,
    sun: vec4f,
    radiance: vec4f,
    sky: vec4f,
    ground: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

// One record per mesh row: three affine rows, base color + metalness, emission + signed roughness.
struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}
@group(0) @binding(3) var<storage, read> instances: array<Instance>;

struct Input {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) row: u32,
}
struct Fragment {
    @builtin(position) clip: vec4f,
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) @interpolate(flat) base: vec4f,
    @location(3) @interpolate(flat) glow: vec4f,
    @location(4) @interpolate(flat) draw: u32,
}
fn world(i: Input, inst: Instance) -> vec3f {
    let p = vec4f(i.p, 1.0);
    return vec3f(dot(inst.a,p), dot(inst.b,p), dot(inst.c,p));
}
@vertex fn depth(i: Input) -> @builtin(position) vec4f {
    return frame.shadow * vec4f(world(i, instances[i.row & 0x03ffffffu]), 1.0);
}
@vertex fn vertex(i: Input) -> Fragment {
    let inst = instances[i.row & 0x03ffffffu];
    let p = world(i, inst);
    // Rows of the cofactor matrix; the sign also handles reflected transforms.
    let x = cross(inst.b.xyz, inst.c.xyz);
    let y = cross(inst.c.xyz, inst.a.xyz);
    let z = cross(inst.a.xyz, inst.b.xyz);
    let n = normalize(vec3f(dot(x,i.n),dot(y,i.n),dot(z,i.n))) * sign(dot(x,inst.a.xyz));
    return Fragment(frame.clip * vec4f(p,1.0), p, n, inst.base, inst.glow, i.row);
}
fn visibility(p: vec3f, n: vec3f, nl: f32) -> f32 {
    // radiance.w enables shadows; sky.w stores world shadow texel scale per light clip w.
    if frame.radiance.w == 0.0 { return 1.0; }
    let l = frame.sun.xyz;
    let perp = n - l * dot(n, l);
    let perp_len = length(perp);
    let n_perp = select(n, perp / max(perp_len, 1e-5), perp_len > 1e-4);
    let q0 = frame.shadow * vec4f(p, 1.0);
    let texel_world = frame.sky.w * max(abs(q0.w), 1e-5);
    let offset = max(0.0002, texel_world * 1.35) * sqrt(max(1.0 - nl * nl, 0.0));
    let q = frame.shadow * vec4f(p + n_perp * offset, 1.0);
    let ndc = q.xyz / q.w;
    if any(abs(ndc.xy) > vec2f(1.0)) || ndc.z < 0.0 || ndc.z > 1.0 { return 1.0; }
    let uv = ndc.xy * vec2f(0.5,-0.5) + 0.5;
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, min(ndc.z + frame.sun.w * 0.5, 1.0));
}
@fragment fn fragment(i: Fragment) -> @location(0) vec4f {
    let metal = i.base.w;
    // The sign carries the contact-shadow flag of the instance table.
    let rough = abs(i.glow.w);
    let v = normalize(select(frame.eye.xyz - i.p, frame.parallel.xyz, frame.parallel.w > 0.0));
    let front = normalize(i.n);
    let raw_ng = cross(dpdx(i.p), dpdy(i.p));
    // Same complementary ranks as the lighting visibility prepass.
    let split = (i.draw >> 26u) & 31u;
    if split != 0u {
        let p = i.clip.xy + vec2f(5.588238 * f32(i.draw & 255u));
        let rank = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
        if (rank * 32.0 < f32(split)) != ((i.draw >> 31u) != 0u) { discard; }
    }
    let ng = select(raw_ng, -raw_ng, dot(raw_ng, v) < 0.0);
    let flip = select(dot(front, v) < 0.0, dot(front, ng) < 0.0, dot(ng, ng) > 1e-20);
    let n = select(front, -front, flip);
    let l = frame.sun.xyz;
    let h = normalize(v + l);
    let nl = max(dot(n,l), 0.0);
    let nv = max(dot(n,v), 0.001);
    let nh = max(dot(n,h), 0.0);
    let a2 = rough * rough * rough * rough;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (3.14159265 * denom * denom);
    let smith = 0.5 / max(nl * sqrt(nv*nv*(1.0-a2)+a2) + nv * sqrt(nl*nl*(1.0-a2)+a2),0.00001);
    let f0 = mix(vec3f(0.04), i.base.rgb, metal);
    let f = mix(f0,vec3f(1.0),pow(1.0-clamp(dot(v,h),0.0,1.0),5.0));
    let albedo = i.base.rgb * (1.0-metal);
    let diffuse = albedo * (1.0-f);
    let direct = (diffuse/3.14159265 + f*d*smith) * frame.radiance.rgb * nl * visibility(i.p,n,nl);
    let ab = env_brdf_approx(nv, rough);
    let f_env = clamp(f0 * ab.x + vec3f(ab.y), vec3f(0.0), vec3f(1.0));
    let r_dir = reflect(-v, n);
    let hemi_diff = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    let hemi_spec = mix(frame.ground.rgb, frame.sky.rgb, r_dir.y * 0.5 + 0.5);
    let ambient = hemi_diff * albedo * (vec3f(1.0) - f_env) + hemi_spec * f_env;
    return vec4f(tonemap(i.glow.rgb + ambient + direct), 1.0);
}
