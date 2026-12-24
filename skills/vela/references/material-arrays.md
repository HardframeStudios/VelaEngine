# Dynamic Material Arrays, Extra Layers & Buckets

POM marches along `−uv_step` for increasing depth. Clamp the refined hit to the bracketing steps; for positive height residual move farther along the ray.

**One set of mip rules (`vela::texture::mips`)** serves the size cap, the baked mips and the mips built while loading; only the filter kernel differs. `MapKind::{Color { srgb, alpha }, Normal { stored_z }, Orm { energy }}` decides the space texels are averaged in:
- Colour: linear light. `AlphaMode::Blend` / `Mask(cutoff)` weight it by alpha, `c = Σcᵢaᵢ / Σaᵢ`; footprints without a visible texel take the plain mean. `Opaque` never reads alpha, which may hold anything.
- Cut-outs: alpha is scaled per level so the share of texels passing the cutoff holds, up or down (`coverage_scale`). Texels of equal alpha pass together, so a level may keep more, up to all of them. The cutoff is in units of the map: `cutoff / opacity`.
- Normals: averaged as vectors, normalised per level. Two-channel formats rebuild Z from XY first and never read B.
- ORM: independent linear channels; the height in alpha weights nothing. `energy` averages roughness as r⁴.

A layer shared by materials: `OPAQUE` has no say, one cutoff is kept, different cutoffs or `MASK` + `BLEND` fall back to `Blend` (weighted, not rescaled).

Runtime mips include odd edges: for 2n+1 → n, output i weights input 2i..=2i+2 by (n−i, n, i+1). `OwnedExtraLayer::from_rgba8` takes the material for opaque; blended and cut-out layers need `from_rgba8_with_alpha(.., AlphaMode)`.

Toksvig: an ORM texel takes the normal variance of the level that covers the same area, `lod = mip + ½·log₂(normal texels / ORM texels)`, including what `max_texture_size` removed from the normal map, and adds `α² += toksvig_strength · 2/κ`. Variance is shared by reference; a shared ORM with conflicting normals gets no variance correction.

Where the proportions of the two maps differ, the axis with the larger ratio sets that level: `lod = mip + log₂ max(nw / w, nh / h)`. No bumps are lost; some from beside the texel may count.

Features: `textures`, `pbr`, `advanced-lighting`, `texture-buckets` (2 buckets/slot, `BUCKET = 1 << 29`), `texture-buckets-4` (4 buckets/slot, `BUCKET_FLAGS`), `parallax` (POM via `orm.a` + `PbrMaterial::parallax_scale` + `pack_ormh`), `texture-encode-bc` (SIMD BC1/BC4/BC5/BC7 + `OwnedExtraLayer::from_rgba8`).

## Mixed-Format Extra Layers (No Runtime BC7 Needed!)

With **`texture-buckets`**, `Asset::upload_materials_with_extra(&device, &queue, &extra)` matches `(width, height, format, mip_count)` against `[slot, slot + 5]`; if neither matches and **bucket 1 (`slot + 5`) is empty**, it allocates bucket 1 in your `ExtraLayer`'s format/size (e.g. `Rgba8UnormSrgb` alongside baked `Bc7`) and returns `layer_idx | BUCKET`. If both buckets are occupied with incompatible shape/format → `TextureError::UnsupportedFormat` (same size) or `InvalidSize`.

```rust
// MipLayout { mip: u32, physical: Extent3d, bytes_per_row: u32, rows_per_image: u32, bytes: usize } = layout.level(mip)?
// ExtraLayer::new(slot: Slot, width, height, format, levels: &[&[u8]]) // depth=1, mip_count=levels.len()
use vela::{asset::{Asset, ExtraLayer, OwnedExtraLayer, Slot}, prelude::*, texture::{SamplerConfig, TextureFormat}};

let layouts = asset.slot_layouts(Slot::Base)?; // [Option<TextureLayout>; 2] (primary, secondary)
let extra = [
    ExtraLayer::new(Slot::Base, 256, 256, TextureFormat::Rgba8UnormSrgb, &base_mips),
    ExtraLayer::new(Slot::Orm,  256, 256, TextureFormat::Rgba8Unorm,     &orm_mips),
];
let (mut table, ids) = asset.upload_materials_with_extra(&device, &queue, &extra)?; // OwnedExtraLayer::from_rgba8(slot, w, h, fmt, rgba)? -> let s = owned.level_slices(); owned.as_extra(&s); table.set_sampler(&device, SamplerConfig::default()) (defaults 8x aniso)
let mat_id = table.entries.len() as u32;
table.entries.push(PbrMaterial { base_map: Some(ids[0]), orm_map: Some(ids[1]), ..Default::default() });
pipe.set_materials(table)?; // assign mesh.material_id = Some(mat_id)
```

## Zero-Copy `Texture` Upload & In-Place Layer Edits

```rust
// Update existing layer in place (no set_materials reinstall; supply full mip chain 0..mip_count):
maps.write_layer(&queue, layer_idx, &[&mip0[..], &mip1[..]])?;
// Batch range / create with extra / per-layer creation:
maps.write_layers_at(&queue, first_layer, layer_count, &levels)?;
let tex = Texture::upload_with_extra(&device, &queue, base_layout, &base_levels, &[&extra_layer_mips])?;
let tex = Texture::upload_per_layer(&device, &queue, single_layout, &[&layer0_mips, &layer1_mips])?;
```
- All layers in one array share `(w, h, format, mip_count)` and must satisfy `< max_texture_array_layers` and `< BUCKET_LIMIT` (`1 << 28`, leaving top bits for 4-bucket `BUCKET_FLAGS`).
- **All-bucket inspection:** `asset.slot_bucket_layouts(Slot::Base)?` returns `[Option<TextureLayout>; 4]`; feature-aware zero-alloc **`asset.slot_layout_entries(Slot::Base)?`** (available on both `Asset` and `CachedAsset`) iterates `(binding, TextureLayout)` across every occupied bucket (1, 2, or 4 depending on `texture-buckets`/`texture-buckets-4`).
- **ORM+Height baking (`vela-bake`):** pass `--preserve-orm-height` on the CLI or set `BakeOptions::preserve_orm_height = true` (library: `vela_bake::gltf::materials::orm_with_height`) to preserve the alpha height channel through constant-folding and mip generation for POM.
