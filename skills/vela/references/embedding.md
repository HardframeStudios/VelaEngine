# Custom Passes (`render_captured_with_effects`), `ScreenTargets` & Standalone `wgpu`

Features: `gpu`+`hdr` (`ScreenTargets`), `advanced-lighting` (`surface_view`), `post` (standalone `PostProcessor`).

## `ScreenTargets` (`pipe.renderer.screen`)

| Field | Format | Contract / Notes |
| --- | --- | --- |
| `width`, `height`, `generation` | `u32`, `u64` | Rebuild `depth`/`vis`/`surface` bind groups when `generation` changes |
| `depth_texture`, `depth_view` | `Depth32Float` | Reverse-Z (`1` near → `0` far); bind as `.texture_2d(..., false)` for `texelFetch` |
| `vis_texture`, `vis_view` (`hdr`) | `Rg32Uint` | `utexture2D`: `vis.x == 0u` sky; `row = (vis.x & 0x7FFFFFFFu) - 1u`; `vis.y` = oct normal |
| `surface_view` (`advanced-lighting`) | `Rgba32Uint` | `utexture2D` (no `surface_texture`): `.x`=[ao,r,m], `.y/.z/.w`=half2x16 base+emissive |
| `hdr_texture`, `hdr_view`, `hdr_generation` | `Rgba16Float` | Linear HDR (`RENDER_ATTACHMENT\|TEXTURE_BINDING\|COPY_SRC`); rebuild bind groups on `hdr_generation` |

## Shadow maps and binding limits

- `pipe.renderer.shadow_targets`: one `Depth32Float` array. Layer `cascade` is drawn every frame, layer `STATIC_SHADOW_LAYER + cascade` (`4..8`, `shadow-cache`) is the static cache. `array_view` binds both; in GLSL `shadow_array` compares, `shadow_blockers` (the same view, unfilterable float) fetches depth.
- A device limits bindings per shader stage and counts the whole pipeline layout, read or not. `gpu::required_resources()` is the most any pass of the enabled features binds; `gpu::device_limits(&offered)` asks for at least that, so a weak device is refused by name in `request_device`.
- Your own pass: `contract.resources()` against `device.limits()`. Reusing group 0 costs 7 sampled textures, `ibl` +1, `local-shadows` +1, `spot-cookies` +1. `baked-light` adds 2 sampled textures and 1 storage buffer to the resolve, in a group of its own (3), and 1 of each to transparent surfaces.
- Transparent surfaces (`hdr-transparency`) have a group 0 of their own, `prepare_blend()` with `blend_lit_bgl`: `lit_bg` without `gtao_tex` and `contact_tex` (bindings 3 and 4), which they do not read.

## Custom HDR Pass in `render_captured_with_effects`

```rust
// Effects hook runs AFTER transparents, BEFORE post (and before `hdr_blur_mips` when `settings.hdr.hdr_blur_mips_after_effects = true`). Built-in HDR passes: `pipe.draw_crawlers_hdr(...)` (`gpu-crawlers`), `pipe.draw_water_hdr(...)` (`hdr-water`), `pipe.encode_hdr_blur_mips(enc)` (`mip-blur`). `list.clip` is TAA-jittered (upload `list.clip.to_cols_array_2d()`).
// Pipeline target: `Rgba16Float`, depth: `DEPTH_FORMAT` (`Depth32Float`), `GreaterEqual`, `depth_write_enabled: false`.
pipe.capture_view(&mut scene, camera, &target)?;
pipe.render_captured_with_effects(&queue, &mut scene, camera, &target, (
    |_pipe, _enc| Ok(()), // compute hook: BEFORE geometry (no RenderList)
    |pipe, list, enc| {
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("hdr_fx"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &pipe.renderer.screen.hdr_view, depth_slice: None, resolve_target: None,
                ops: w::Operations { load: w::LoadOp::Load, store: w::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &pipe.renderer.screen.depth_view, depth_ops: None, stencil_ops: None,
            }),
            ..Default::default()
        });
        let _ = (&mut pass, list.clip, list.eye);
    },
), |_enc| {})?; // overlay hook: AFTER post onto final `target`
```

## Visibility / Surface / Depth GLSL 450 Decode

```glsl
vec3 unpack_oct_normal(uint p) {
    vec2 o = unpackSnorm2x16(p); float nz = 1.0 - abs(o.x) - abs(o.y); float t = max(-nz, 0.0);
    return normalize(vec3(o.x + (o.x >= 0.0 ? -t : t), o.y + (o.y >= 0.0 ? -t : t), nz));
}
// Bind vis_view=.utexture_2d, depth_view=.texture_2d(...,false), surface_view=.utexture_2d
uvec4 vis = texelFetch(vis_tex, px, 0);
if (vis.x != 0u) {
    uint row = (vis.x & 0x7FFFFFFFu) - 1u;
    vec3 n = unpack_oct_normal(vis.y);
    float z = texelFetch(depth_tex, px, 0).r; // world: h = inv_clip_rel * vec4(uv*2-1, 1-uv.y*2 -> ndc, z, 1); p = eye + h.xyz/h.w
    uvec4 s = texelFetch(surface_tex, px, 0);
    vec3 orm = unpackUnorm4x8(s.x).rgb; vec2 be = unpackHalf2x16(s.z);
    vec3 base = vec3(unpackHalf2x16(s.y), be.x), emit = vec3(be.y, unpackHalf2x16(s.w));
}
```

- **Standalone `wgpu`:** Reuse `Scene`/`RenderList`, `ShaderContract`, `PostProcessor`, `Hud`, `Inspector`, `FramePacer`, `physics`, `audio` independently. Camera matrices without `Mat4::look_at_rh`/`perspective_rh`: `let mut t = Transform::from_xyz(x,y,z); t.look_at(target, Vec3::Y); let view = t.affine().inverse(); let proj = Camera::perspective(fov, n, f).projection_matrix(aspect)?;`.
