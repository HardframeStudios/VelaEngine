// Depth-only outside transition bands. Blended casters use the same
// complementary mesh and DAG ranks as the visibility prepass.
import package::common::{instance_row, lod_code, lod_visible};

struct ShadowView {
    clip: mat4x4f,
    origin: vec4u,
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

@group(2) @binding(0) var<storage, read> v_pool_verts: array<f32>;
@group(2) @binding(1) var<storage, read> v_cluster_verts: array<u32>;
@group(2) @binding(2) var<storage, read> v_vis_clusters: array<vec4u>;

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

struct ShadowVertex {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) coverage: u32,
}

@vertex fn depth_masked(i: Input) -> ShadowVertex {
    let inst = instances[instance_row(i.row)];
    let p = vec4f(i.p, 1.0);
    let world = vec3f(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
    return ShadowVertex(shadow_view.clip * vec4f(world, 1.0), lod_code(i.row, 0u));
}

@fragment fn coverage_fs(i: ShadowVertex) {
    // Undo page and texel snapping so a cache recenter never reshuffles
    // the mask over stationary leaves. Keep the hash input small and exact.
    let grid = (vec2u(i.clip.xy) + shadow_view.origin.xy) & vec2u(255u);
    if !lod_visible(vec2f(grid) + vec2f(0.5), i.coverage) { discard; }
}

@vertex fn depth_virtual(@builtin(vertex_index) vid: u32) -> ShadowVertex {
    let vis = v_vis_clusters[vid >> 9u];
    let local_v = vid & 511u;
    var vp: vec3f;
    if (vis.y & 0x80000000u) != 0u {
        let qoff = vis.y & 0x7FFFFFFFu;
        let ox = bitcast<f32>(v_cluster_verts[qoff]);
        let oy = bitcast<f32>(v_cluster_verts[qoff + 1u]);
        let oz = bitcast<f32>(v_cluster_verts[qoff + 2u]);
        let q = bitcast<f32>(v_cluster_verts[qoff + 3u]);
        let pv = qoff + 4u + local_v * 3u;
        let w0 = v_cluster_verts[pv];
        let w1 = v_cluster_verts[pv + 1u];
        let dx = f32(w0 & 0x1FFFFFu);
        let dy = f32((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        let dz = f32((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3f(dx, dy, dz), vec3f(q), vec3f(ox, oy, oz));
    } else {
        let gv = v_cluster_verts[vis.y + local_v] * 6u;
        vp = vec3f(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
    }
    let inst = instances[instance_row(vis.x)];
    let p = vec4f(vp, 1.0);
    let world = vec3f(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
    return ShadowVertex(shadow_view.clip * vec4f(world, 1.0), lod_code(vis.x, vis.w));
}
