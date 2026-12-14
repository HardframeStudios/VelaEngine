// Stage 3 — Fast Reverse-Z Depth + World-Normal/Roughness/ContactMask prepass.

struct PrepassUniform {
    clip: mat4x4f,
    eye: vec4f,
    parallel: vec4f,
}

@group(0) @binding(0) var<uniform> prepass: PrepassUniform;

struct Input {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) a: vec4f,
    @location(3) b: vec4f,
    @location(4) c: vec4f,
    @location(5) base: vec4f,
    @location(6) glow: vec4f,
}

struct PrepassVsOut {
    @invariant @builtin(position) clip: vec4f,
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) @interpolate(flat) rough_signed: f32,
}

struct PrepassFsIn {
    @builtin(position) clip: vec4f,
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) @interpolate(flat) rough_signed: f32,
}

@vertex fn prepass_vs(i: Input) -> PrepassVsOut {
    let p4 = vec4f(i.p, 1.0);
    let world = vec3f(dot(i.a, p4), dot(i.b, p4), dot(i.c, p4));
    let x = cross(i.b.xyz, i.c.xyz);
    let y = cross(i.c.xyz, i.a.xyz);
    let z = cross(i.a.xyz, i.b.xyz);
    let n = normalize(vec3f(dot(x, i.n), dot(y, i.n), dot(z, i.n))) * sign(dot(x, i.a.xyz));
    return PrepassVsOut(prepass.clip * vec4f(world, 1.0), world, n, i.glow.w);
}

@fragment fn prepass_fs(i: PrepassFsIn) -> @location(0) vec4f {
    let v = normalize(select(prepass.eye.xyz - i.p, prepass.parallel.xyz, prepass.parallel.w > 0.0));
    let front = normalize(i.n);
    let raw_ng = cross(dpdx(i.p), dpdy(i.p));
    let ng = select(raw_ng, -raw_ng, dot(raw_ng, v) < 0.0);
    let flip_n = select(dot(front, v) < 0.0, dot(front, ng) < 0.0, dot(ng, ng) > 1e-20);
    let n = select(front, -front, flip_n);
    return vec4f(n * 0.5 + vec3f(0.5), select(0.0, 1.0, i.rough_signed >= 0.0));
}
