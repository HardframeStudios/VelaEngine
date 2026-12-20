# Dynamic texture arrays and material IDs

`devtools,lighting,advanced-lighting,texture-rgba8`. Start with the [single table](materials.md). For baked `.vela` content see [ResidencyManager](streaming.md). For generated images the engine supplies `Texture`, `TextureLayout` and `MaterialTable`; the application assigns stable indices and decides when to replace storage.

## Follow one sample

`Mesh.material_id = Some(7)` selects `table.entries[7]`. If its `base_map = Some(2)` and `orm_map = Some(0)`, the shader samples **layer 2 of base** and **layer 0 of ORM** at the same UV. Zero is valid. `None` means no map. The mesh's linear factors still multiply the samples: a metalness factor of zero suppresses a metallic map.

- Keep a material key → entry index map and separate image key → layer maps for each semantic. Reuse indices when editing records. Reordering a vector changes the meaning of every live index; leave holes until no mesh references them or remap all consumers together.
- Include dimensions, encoding and baked variation in image identity. Track image and material revisions independently. Changing pixels need not change a record. If two entries share a layer, updating it changes both; allocate a separate layer for a private edit.
- All layers of one `Texture` share extent, format and mip count. All maps in the table share the base sampler. For a repeating atlas, isolate tiles and pad borders at each mip; array layers avoid cross-tile filtering.

## Supply the mip chain

`Texture::upload` accepts one byte slice per mip, **largest first, all layers together**: `[mip0(layer0, layer1, …), mip1(layer0, layer1, …), …]`. No automatic mips. A full chain has `1 + max(width,height).ilog2()` levels. `layout.level(mip)?.check(data.len() as u64)?` validates byte count, not channel meaning.

| Map | RGBA8 format | Downsample each layer independently |
| --- | --- | --- |
| Base, emissive | `Rgba8UnormSrgb` | Decode RGB to linear, filter, encode again. Equal black and white average to about **188**, not 128. Alpha is linear. |
| ORM | `Rgba8Unorm` | `pack_orm` stores AO, roughness, metalness, 255. Filter as data, not color. |
| Tangent normal | `Rgba8Unorm` | Decode to signed vectors, average and normalize; use +Z if degenerate. Encode again. Reconstruct positive Z first for XY inputs. |

For straight alpha, weight RGB by alpha when filtering and unpremultiply the result. Verify mask coverage at a distance. `Blend` and `Mask` have different depth/shadow behavior; see [transparency gates](materials.md).

## Replace pixels or append extra layers without repacking

`Texture::write` writes one whole level across all layers; `Texture::write_layer(&queue, layer, &levels)?` and `Texture::write_layers_at(&queue, first_layer, count, &levels)?` validate every mip (including compressed block-rounded mip tails) before writing directly at `origin.z = first_layer`. To append per-layer mip slices to a baked array without copying existing payloads into staging vectors, use `Texture::upload_with_extra` / `Texture::upload_per_layer`, or `Asset::upload_materials_with_extra(&device, &queue, &[ExtraLayer::new(slot, w, h, format, &levels)])?` (inspect existing bucket layouts first via `asset.slot_layouts(slot)?`; returned map IDs already carry the bucket bit when placed in the secondary bucket).

Manual low-level `wgpu` equivalent for reference:

```rust
use vela::{gpu::wgpu as w, texture::{Texture, TextureError, TextureLayout}};

fn write_layer(queue: &w::Queue, map: &Texture, layer: u32, levels: &[&[u8]])
    -> Result<(), TextureError>
{
    let raw = &map.texture;
    if layer >= raw.size().depth_or_array_layers {
        return Err(TextureError::InvalidSize);
    }
    let layout = TextureLayout {
        size: w::Extent3d { depth_or_array_layers: 1, ..raw.size() },
        format: raw.format(),
        mip_count: raw.mip_level_count(),
    };
    if levels.len() != layout.mip_count as usize {
        return Err(TextureError::InvalidMipCount);
    }
    for (mip, data) in (0..layout.mip_count).zip(levels) {
        layout.level(mip)?.check(data.len() as u64)?;
    }
    for (mip, data) in (0..layout.mip_count).zip(levels) {
        let level = layout.level(mip)?;
        let mut dst = raw.as_image_copy();
        dst.mip_level = mip;
        dst.origin.z = layer;
        queue.write_texture(dst, data, w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(level.bytes_per_row),
            rows_per_image: Some(level.rows_per_image),
        }, level.physical);
    }
    Ok(())
}
```

Queue writes accept tight rows; [buffer readback](capture.md) has different alignment. Queue writes targeting the same texture are visible through its existing bindings on the next submission. For changed **mask coverage**, refresh cached shadows by reinstalling the table.

## Allocate or grow

1. Choose capacities within `device.limits().max_texture_array_layers`. Reserve any fallback or palette layers explicitly in **each** affected array. Retain their source data too.
2. To grow, create a new layout with larger `depth_or_array_layers`. `Texture::allocate` creates new storage; cloning a texture shares the old storage. Neither resizes it. Refill every live and reserved layer, all mips, at the same indices. Alternatively copy compatible subresources from a `COPY_SRC` texture (`texture-streaming` enables copy-source support).
3. Update the affected table fields and records, then `pipe.set_materials(table)?` **before extraction**. This replaces bindings and invalidates shadow caches. Do it after a record or texture replacement, not unconditionally each frame. Commit the new slot maps only after success.
4. Test with two distinguishable layers. Change only one, force growth, then reuse a freed slot. Check the untouched layer, reserved entries including emissive, a distant mip and a masked shadow. Wrong colors without validation errors? Check the live entry → map → layer chain first.

Sources: `crates/vela-texture/src/{lib,gpu,pbr}.rs`, `src/lighting_materials.rs`.
