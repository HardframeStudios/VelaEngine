// Stage 3 — Fast Reverse-Z Depth + World-Normal/Roughness/ContactMask prepass.

struct PrepassUniform {
    clip: mat4x4f,
    eye: vec4f,
    parallel: vec4f,
}

@group(0) @binding(0) var<uniform> prepass: PrepassUniform;

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}
@group(1) @binding(0) var<storage, read> instances: array<Instance>;

@group(2) @binding(0) var<storage, read> v_pool_verts: array<f32>;
@group(2) @binding(1) var<storage, read> v_cluster_verts: array<u32>;
@group(2) @binding(2) var<storage, read> v_vis_clusters: array<vec4u>;

struct Input {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) row: u32,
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
    let inst = instances[i.row];
    let p4 = vec4f(i.p, 1.0);
    let world = vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    let x = cross(inst.b.xyz, inst.c.xyz);
    let y = cross(inst.c.xyz, inst.a.xyz);
    let z = cross(inst.a.xyz, inst.b.xyz);
    let n = normalize(vec3f(dot(x, i.n), dot(y, i.n), dot(z, i.n))) * sign(dot(x, inst.a.xyz));
    return PrepassVsOut(prepass.clip * vec4f(world, 1.0), world, n, inst.glow.w);
}

@vertex fn prepass_vs_virtual(@builtin(vertex_index) vid: u32) -> PrepassVsOut {
    let vis = v_vis_clusters[vid >> 9u];
    let gv = v_cluster_verts[vis.y + (vid & 511u)] * 6u;
    let vp = vec3f(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
    let vn = vec3f(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
    let inst = instances[vis.x];
    let p4 = vec4f(vp, 1.0);
    let world = vec3f(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    let x = cross(inst.b.xyz, inst.c.xyz);
    let y = cross(inst.c.xyz, inst.a.xyz);
    let z = cross(inst.a.xyz, inst.b.xyz);
    let n = normalize(vec3f(dot(x, vn), dot(y, vn), dot(z, vn))) * sign(dot(x, inst.a.xyz));
    return PrepassVsOut(prepass.clip * vec4f(world, 1.0), world, n, inst.glow.w);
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
