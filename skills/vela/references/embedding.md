# Custom Passes (`render_captured_with_effects`), `ScreenTargets` & Standalone `wgpu`

Features: `gpu`+`hdr` (`ScreenTargets`), `advanced-lighting` (`surface_view`), `post` (standalone `PostProcessor`).

## `ScreenTargets` (`pipe.renderer.screen`)

| Field | Format | Contract / Notes |
| --- | --- | --- |
| `width`, `height`, `generation` | `u32`, `u64` | Rebuild `depth`/`vis`/`surface` bind groups when `generation` changes |
| `depth_texture`, `depth_view` | `Depth32Float` | Reverse-Z (`1` near → `0` far); bind as `.texture_2d(..., false)` for `texelFetch` |
| `vis_texture`, `vis_view` (`hdr`) | `Rg32Uint` | `utexture2D`: `vis.x == 0u` sky; `row = (vis.x & 0x7FFFFFFFu) - 1u`; `vis.y` = oct normal |
| `surface_view` (`advanced-lighting`) | `Rgba32Uint` | `utexture2D` (no `surface_texture`): `.x`=[ao, r, m], `.y/.z/.w`=half2x16 base + emissive |
| `hdr_texture`, `hdr_view`, `hdr_generation` | `Rgba16Float` | Linear HDR (`RENDER_ATTACHMENT\|TEXTURE_BINDING\|COPY_SRC`); rebuild bind groups on `hdr_generation` |
| `gtao_raw_view`, `gtao_filtered_view` (`gtao`), `contact_view` (`contact-shadows`) | `AO_FORMAT` | 1x1 while the stage is off; `set_gtao` / `set_contact` size them in the frame that runs it and return true when bind groups need the new views |
| `hdr_pyramid_view`, `hdr_blur_view` (`mip-blur`) | `Rgba16Float` | 5-level HDR pyramid (`hdr_blur_view` = disjoint mips `1..N`, safe to sample while writing mip 0 `hdr_view`) |
| `baked_view` (`baked-light`) | `R32Uint` | `None` until a frame sees baked light |
| `pyramid` | `R32Float` mips | Farthest depth, level 0 at half size; `None` until occlusion culling or fog needs it. `renderer.depth_pyramid()` makes it |
| `fog.god_rays`, `fog.froxels` | `Rgba16Float` | Half-size shafts; froxel grid with its history. `None` until a frame with that stage |

## A Second Picture per Frame (mirror, portal, scope)

Everything of the size of a screen lives in `ScreenTargets`, so give each picture targets of its own. Two sizes on one `ScreenTargets` make every texture anew twice a frame.

```rust
let mut own = ScreenTargets::new(&device, w, h, 1); // once, `lighting::gpu_targets`
// Every frame:
std::mem::swap(&mut pipe.renderer.screen, &mut own);
pipe.capture_extent_at(&scene, camera, mirrored_world, [w, h])?;
pipe.render_captured_hdr(&queue, &mut scene, camera, [w, h], |_| {})?; // picture: `renderer.screen.hdr_view`
std::mem::swap(&mut pipe.renderer.screen, &mut own);
```

- The size passed to `render_*` must be that of the targets, else they are replaced.
- Nothing else to call: the frame binds the targets it finds, and each `ScreenTargets` keeps its own fog history and depth pyramid. After the first frame no texture is made anew.
- Without `post` in the second picture, `std::mem::take` `pipe.post`, `pipe.post_camera` and `pipe.motion` before it and put them back after, or the TAA history of the first starts over in every frame. With `post` in both, swap the three with a set of its own: one `PostProcessor` for two sizes makes its targets anew twice a frame.
- In a browser call `own.retire()` before you drop the targets.

## Shadow Maps & Binding Limits

- `pipe.renderer.shadow_targets`: one `Depth32Float` array. Layer `cascade` draws every frame; layer `STATIC_SHADOW_LAYER + cascade` (`4..8`, `shadow-cache`) holds the static cache. `array_view` binds both: in GLSL `shadow_array` compares, `shadow_blockers` (same view, unfilterable float) fetches depth.
- Device limits apply per shader stage across the **whole pipeline layout** (read or not). `gpu::required_resources()` reports the maximum bindings of enabled features; `gpu::device_limits(&offered)` requests at least that so under-spec devices fail cleanly in `request_device`.
- For custom passes, check `contract.resources()` against `device.limits()`. Reusing Group 0 costs **7** sampled textures, plus `ibl` (+1), `local-shadows` (+1), `spot-cookies` (+1). `baked-light` adds 2 sampled textures + 1 storage buffer in Group 3 for resolve, and 1 sampled texture + 2 storage buffers in layout (`baked_records` vertex/fragment + `baked_vertices` vertex) for transparents.
- Transparent surfaces (`hdr-transparency`) use their own Group 0 (`prepare_blend()` / `blend_lit_bgl`): `lit_bg` without `gtao_tex` and `contact_tex` (bindings 3 and 4).

## Custom HDR Pass in `render_captured_with_effects`

```rust
// Effects hook runs AFTER transparents, BEFORE post (and before HDR blur mips when
// `settings.hdr.blur_mips = Some(HdrBlurMips::AfterEffects)`). Built-in HDR passes:
// `pipe.draw_crawlers_hdr(...)` (`gpu-crawlers`), `pipe.draw_water_hdr(...)` (`hdr-water`),
// `pipe.draw_decals_hdr(...)` (`decals`), `pipe.draw_liquid_hdr(...)` (`hdr-liquid`),
// `pipe.encode_hdr_blur_mips(enc)` (`mip-blur`). `list.clip` is TAA-jittered (upload `list.clip.to_cols_array_2d()`).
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
    float z = texelFetch(depth_tex, px, 0).r; // world: h = inv_clip_rel * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0); p = eye + h.xyz/h.w
    uvec4 s = texelFetch(surface_tex, px, 0);
    vec3 orm = unpackUnorm4x8(s.x).rgb; vec2 be = unpackHalf2x16(s.z);
    vec3 base = vec3(unpackHalf2x16(s.y), be.x), emit = vec3(be.y, unpackHalf2x16(s.w));
}
```

- **Standalone `wgpu`:** reuse `Scene`/`RenderList`, `ShaderContract`, `PostProcessor`, `Hud`, `Inspector`, `FramePacer`, `physics`, and `audio` independently. Camera matrices (`glam 0.34`): `vela::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y)` (or `let mut t = Transform::from_xyz(x, y, z); t.look_at(target, Vec3::Y); let view = t.affine().inverse();`) + reverse-Z `Camera::perspective(fov, n, f).projection_matrix(aspect)?`.
