// Occlusion test of draw candidates against the reverse-Z depth pyramid.
// Every candidate is an indirect draw with the world box of what it draws.
// The result keeps the draw (instance count 1) or disables it (instance count 0).
//
// Two phases make the test exact. Early: boxes hidden behind the previous
// frame's depth, seen from the previous camera, are held back. Late: what was
// held back is tested again against this frame's depth and drawn if it shows.

struct Params {
    clip: mat4x4f,
    // Depth size in texels, number of pyramid levels, unused.
    size: vec4f,
    // Candidate count, 1 in the late phase, 1 when the pyramid holds a depth, unused.
    state: vec4u,
}
struct Box {
    center: vec4f,
    half: vec4f,
}
// `DrawIndexedIndirectArgs`, tightly packed.
struct Draw {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> boxes: array<Box>;
@group(0) @binding(2) var<storage, read> source: array<Draw>;
@group(0) @binding(3) var<storage, read> earlier: array<Draw>;
@group(0) @binding(4) var<storage, read_write> result: array<Draw>;
@group(0) @binding(5) var pyramid: texture_2d<f32>;
// Per-phase count of drawn candidates: [early_drawn, late_drawn].
@group(0) @binding(6) var<storage, read_write> counts: array<atomic<u32>, 2>;
var<workgroup> wg_shown: atomic<u32>;

// Whether the whole box lies behind the farthest depth over its footprint.
fn hidden(box: Box) -> bool {
    var lo = vec2f(1e30);
    var hi = vec2f(-1e30);
    var nearest = 0.0;
    for (var corner = 0u; corner < 8u; corner++) {
        let sign = vec3f(vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u)) * 2.0 - 1.0;
        let p = params.clip * vec4f(box.center.xyz + box.half.xyz * sign, 1.0);
        // A box that reaches the eye plane has no bounded footprint.
        if p.w <= 1e-4 {
            return false;
        }
        let ndc = p.xyz / p.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    let size = params.size.xy;
    let first = (vec2f(lo.x, -hi.y) * 0.5 + 0.5) * size;
    let last = (vec2f(hi.x, -lo.y) * 0.5 + 0.5) * size;
    // Off-screen boxes are the frustum test's business.
    if any(last < vec2f(0.0)) || any(first >= size) {
        return false;
    }
    let p0 = vec2u(clamp(floor(first), vec2f(0.0), size - 1.0));
    let p1 = vec2u(clamp(floor(last), vec2f(0.0), size - 1.0));
    // Level 0 halves the depth: texel of a depth pixel at a level is `pixel >> (level + 1)`,
    // and the last texel of a level also covers what halving left over.
    let levels = u32(params.size.z);
    var level = 0u;
    while level + 1u < levels && any(((p1 >> vec2u(level + 1u)) - (p0 >> vec2u(level + 1u))) > vec2u(1u)) {
        level++;
    }
    let edge = textureDimensions(pyramid, level) - vec2u(1u);
    let t0 = min(p0 >> vec2u(level + 1u), edge);
    let t1 = min(p1 >> vec2u(level + 1u), edge);
    let farthest = min(
        min(textureLoad(pyramid, t0, level).r, textureLoad(pyramid, vec2u(t1.x, t0.y), level).r),
        min(textureLoad(pyramid, vec2u(t0.x, t1.y), level).r, textureLoad(pyramid, t1, level).r),
    );
    return nearest < farthest;
}

@compute @workgroup_size(64)
fn cull(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    if lid == 0u {
        atomicStore(&wg_shown, 0u);
    }
    workgroupBarrier();
    let i = id.x;
    if i < params.state.x {
        var draw = source[i];
        var shown = true;
        if params.state.y == 1u && earlier[i].instance_count != 0u {
            // Drawn in the early phase already.
            shown = false;
        } else if params.state.z == 1u && hidden(boxes[i]) {
            shown = false;
        }
        draw.instance_count = select(0u, 1u, shown);
        result[i] = draw;
        if shown {
            atomicAdd(&wg_shown, 1u);
        }
    }
    workgroupBarrier();
    if lid == 0u {
        let shown_count = atomicLoad(&wg_shown);
        if shown_count > 0u {
            atomicAdd(&counts[params.state.y], shown_count);
        }
    }
}
