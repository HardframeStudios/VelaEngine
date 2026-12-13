// Stage 1/2 — Ultra-lean depth-only cascade shadow vertex shader.

struct ShadowView {
    clip: mat4x4f,
}

@group(0) @binding(0) var<uniform> shadow_view: ShadowView;

struct Input {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) a: vec4f,
    @location(3) b: vec4f,
    @location(4) c: vec4f,
    @location(5) base: vec4f,
    @location(6) glow: vec4f,
}

@vertex fn depth(i: Input) -> @builtin(position) vec4f {
    let p = vec4f(i.p, 1.0);
    let world = vec3f(dot(i.a, p), dot(i.b, p), dot(i.c, p));
    return shadow_view.clip * vec4f(world, 1.0);
}
