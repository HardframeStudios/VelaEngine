# Material arrays and extra layers

`asset` + `pbr` expose `vela::asset::ExtraLayer`. Enable formats used by both the baked and extra maps. The example uses `texture-rgba8` (not included in `profile-bc`); no BC encoder is needed for prebuilt mip bytes. Installing the table on `LightingPipeline` needs `advanced-lighting`.

## Add maps

Each material slot has one array, two with `texture-buckets`, four with `texture-buckets-4`. Layers in an array share width, height, format and mip count. An extra layer reuses a matching bucket, otherwise the first empty one. This allows RGBA8 alongside baked BC7.

```rust
use vela::{asset::{ExtraLayer, Slot}, texture::{PbrMaterial, TextureFormat}};

let extra = [
    ExtraLayer::new(Slot::Base, 256, 256, TextureFormat::Rgba8UnormSrgb, &base_mips),
    ExtraLayer::new(Slot::Orm, 256, 256, TextureFormat::Rgba8Unorm, &orm_mips),
];
let (mut table, ids) = asset.upload_materials_with_extra(&device, &queue, &extra)?;
let mat_id = table.entries.len() as u32;
table.entries.push(PbrMaterial {
    base_map: Some(ids[0]), orm_map: Some(ids[1]), ..Default::default()
});
pipe.set_materials(table)?;
mesh.material_id = Some(mat_id);
```

- `ids` are bucket-encoded **map IDs** in input order. `mat_id` indexes `table.entries`. Layer count per array is at most `min(max_texture_array_layers, BUCKET_LIMIT)`; `BUCKET_LIMIT = 1 << 28`.
- `asset.slot_layouts(slot)?` returns two options, `slot_bucket_layouts` four. `slot_layout_entries` iterates occupied `(binding, TextureLayout)` on `Asset` or `CachedAsset`. `Slot::Environment` is not a material slot.
- With no free bucket, equal dimensions but different format gives `TextureError::UnsupportedFormat`; a mip-count mismatch alone gives `InvalidSize`. Normal and ORM need linear formats with at least two and three channels respectively.

## Mips, alpha and height

- `texture-encode-bc` adds `vela::asset::OwnedExtraLayer::from_rgba8` (assumes `Opaque`). For cutout or translucent layers use `from_rgba8_with_alpha(..., mode)`. Borrow with `let levels = owned.level_slices(); let extra = owned.as_extra(&levels);`.
- `Blend` and `Mask` weight color by alpha. `Mask` also preserves coverage at `cutoff / opacity`. Mixed cutoffs or mask plus blend on one layer fall back to blend. ORM shared across different normals gets no Toksvig correction.
- `pack_ormh` (`pbr`) stores height in ORM alpha. Bake with `--preserve-orm-height`; set `PbrMaterial::parallax_scale`. Enable `pbr-parallax` for the forward renderer, `parallax` for lit rendering.

## Update or render into an array

Select the texture for the map's bucket. `write_layer` takes the **local layer**, not the encoded ID. Supply all mips. Pixel edits do not require reinstalling a table for ordinary sampling; refresh cached derived data separately.

```rust
let layer = ids[0] & !vela::asset::BUCKET_MASK;
maps.write_layer(&queue, layer, &base_mips)?;
```

`Texture::write_layers_at` updates consecutive layers. `Texture::upload_with_extra` appends to a base array; `upload_per_layer` builds one from individual mip chains.

`texture-render-target` adds renderable arrays. Request a compatible sampled format for a second view of the same storage, e.g. RGBA8 unorm storage with sRGB sampling. A per-layer `D2` view can be a render target or HUD image.

```rust
use vela::texture::{RenderableArrayOptions, Texture, TextureFormat};
let opts = RenderableArrayOptions::default().with_sampled_format(TextureFormat::Rgba8UnormSrgb);
let base = Texture::allocate_renderable(&device, unorm_layout, opts)?;
let rt = base.layer_view(layer, mip)?;
let hud = base.layer_view_with_format(layer, 0, TextureFormat::Rgba8UnormSrgb)?;
```
