// Stage 1/2 — Ultra-lean depth-only cascade shadow vertex shader.

struct ShadowView {
    clip: mat4x4f,
}

@group(0) @binding(0) var<uniform> shadow_view: ShadowView;

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}
@group(1) @binding(0) var<storage, read> instances: array<Instance>;

struct Input {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) row: u32,
}

@vertex fn depth(i: Input) -> @builtin(position) vec4f {
    let inst = instances[i.row];
    let p = vec4f(i.p, 1.0);
    let world = vec3f(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
    return shadow_view.clip * vec4f(world, 1.0);
}
