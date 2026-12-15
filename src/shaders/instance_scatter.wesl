// GPU scatter-upload compute shader for sparse per-frame `Instance` updates.
//
// Packed 16-byte-aligned SoA layout of `src` (84 B/row instead of 96 B/row):
//   src[0].x                       = number of scattered `Instance` records (`count`)
//   src[0].y                       = vec4u offset of packed `Instance` array (`1 + ceil(count / 4)`)
//   src[1 .. 1 + ceil(count / 4)]  = packed `u32` destination row indices (4 per vec4u)
//   src[src[0].y + i*5 .. +5]      = 5 x vec4u (`Instance`, 80 B)
// `dst` is `InstanceBuffer::buffer` viewed as `array<vec4u>` (5 x vec4u per row).
@group(0) @binding(0) var<storage, read> src: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4u>;

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let hdr = src[0];
    if (idx >= hdr.x) {
        return;
    }
    let rv = src[1u + (idx >> 2u)];
    let lane = idx & 3u;
    let lo = select(rv.x, rv.y, (lane & 1u) != 0u);
    let hi = select(rv.z, rv.w, (lane & 1u) != 0u);
    let dst_base = select(lo, hi, (lane & 2u) != 0u) * 5u;
    let base = hdr.y + idx * 5u;
    dst[dst_base] = src[base];
    dst[dst_base + 1u] = src[base + 1u];
    dst[dst_base + 2u] = src[base + 2u];
    dst[dst_base + 3u] = src[base + 3u];
    dst[dst_base + 4u] = src[base + 4u];
}
