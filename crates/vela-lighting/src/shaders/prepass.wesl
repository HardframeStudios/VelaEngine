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

struct Varying {
    @builtin(position) clip: vec4f,
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) @interpolate(flat) rough_signed: f32,
}

@vertex fn prepass_vs(i: Input) -> Varying {
    let p4 = vec4f(i.p, 1.0);
    let world = vec3f(dot(i.a, p4), dot(i.b, p4), dot(i.c, p4));
    let x = cross(i.b.xyz, i.c.xyz);
    let y = cross(i.c.xyz, i.a.xyz);
    let z = cross(i.a.xyz, i.b.xyz);
    let n = normalize(vec3f(dot(x, i.n), dot(y, i.n), dot(z, i.n))) * sign(dot(x, i.a.xyz));
    return Varying(prepass.clip * vec4f(world, 1.0), world, n, i.glow.w);
}

@fragment fn prepass_fs(i: Varying) -> @location(0) vec4f {
    let v = normalize(select(prepass.eye.xyz - i.p, prepass.parallel.xyz, prepass.parallel.w > 0.0));
    let front = normalize(i.n);
    let n = select(front, -front, dot(front, v) < 0.0);
    return vec4f(n, i.rough_signed);
}
