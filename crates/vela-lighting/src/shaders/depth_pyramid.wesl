// Reverse-Z depth pyramid: every target texel keeps the farthest (smallest)
// depth of the source texels it covers. An odd source has one more row or
// column than twice the target, so its last texels cover three.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
    let dst_size = textureDimensions(dst);
    if any(id.xy >= dst_size) {
        return;
    }
    let src_size = textureDimensions(src);
    let last = src_size - vec2u(1u);
    let base = id.xy * 2u;
    let odd = (src_size & vec2u(1u)) == vec2u(1u);
    let edge = id.xy == dst_size - vec2u(1u);
    let reach = vec2u(2u) + vec2u(select(vec2u(0u), vec2u(1u), odd & edge));
    var far = 1.0;
    for (var y = 0u; y < reach.y; y++) {
        for (var x = 0u; x < reach.x; x++) {
            far = min(far, textureLoad(src, min(base + vec2u(x, y), last), 0).r);
        }
    }
    textureStore(dst, id.xy, vec4f(far, 0.0, 0.0, 1.0));
}
