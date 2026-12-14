// GPU scatter-upload compute shader for sparse per-frame `Instance` updates.
//
// Layout of `src`:
//   src[0].x          = number of scattered `Instance` records (`count`)
//   src[1 + i*6 + 0].x = destination row index in `dst`
//   src[1 + i*6 + 1..6] = 5 x vec4u (`Instance`, 80 B)
// `dst` is `InstanceBuffer::buffer` viewed as `array<vec4u>` (5 x vec4u per row).
@group(0) @binding(0) var<storage, read> src: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4u>;

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let count = src[0].x;
    if (idx >= count) {
        return;
    }
    let base = 1u + idx * 6u;
    let dst_base = src[base].x * 5u;
    dst[dst_base] = src[base + 1u];
    dst[dst_base + 1u] = src[base + 2u];
    dst[dst_base + 2u] = src[base + 3u];
    dst[dst_base + 3u] = src[base + 4u];
    dst[dst_base + 4u] = src[base + 5u];
}
