# Dynamic Material Arrays, Extra Layers & Buckets

Features: `textures`, `texture-render-target` (`vela-texture/render-target`), `pbr`, `pbr-parallax` / `parallax` (POM via `orm.a` + `PbrMaterial::parallax_scale` + `pack_ormh`), `advanced-lighting`, `texture-buckets` (2 buckets/slot, `BUCKET = 1 << 29`), `texture-buckets-4` (4 buckets/slot, `BUCKET_FLAGS`), `texture-encode-bc` (SIMD BC1/BC4/BC5/BC7 + `OwnedExtraLayer::from_rgba8`).

## Mip & Alpha Rules

- **Mips follow the material's `AlphaMode`:** `Blend` and `Mask` weight color by alpha; `Mask(cutoff)` also preserves the share of passing texels (cutoff in map units: `cutoff / opacity`); `Opaque` ignores alpha. A layer shared by materials with different cutoffs, or `Mask` + `Blend`, falls back to `Blend`. Two-channel normal maps ignore B.
- `OwnedExtraLayer::from_rgba8` assumes `Opaque`; blended and cutout layers need `from_rgba8_with_alpha(.., AlphaMode)`.
- **Toksvig roughness filtering:** an ORM layer shared by materials with different normal maps gets no normal-variance correction.

## Mixed-Format Extra Layers (No Runtime BC7 Needed)

With `texture-buckets`, `Asset::upload_materials_with_extra(&device, &queue, &extra)` matches `(width, height, format, mip_count)` against `[slot, slot + 5]` (or `[slot, slot + 5, slot + 10, slot + 15]` under `texture-buckets-4`). If no occupied bucket matches and a spare bucket is empty, it allocates that bucket in your `ExtraLayer`'s shape/format (e.g. `Rgba8UnormSrgb` alongside baked `Bc7`) and returns `layer_idx | bucket_flag`. If all buckets are occupied with incompatible shape/format, it fails with `TextureError::UnsupportedFormat` (same size) or `TextureError::InvalidSize`.

```rust
// MipLayout { mip: u32, physical: Extent3d, bytes_per_row: u32, rows_per_image: u32, bytes: usize } = layout.level(mip)?
// ExtraLayer::new(slot: Slot, width, height, format, levels: &[&[u8]]) // depth=1, mip_count=levels.len()
use vela::{asset::{Asset, ExtraLayer, OwnedExtraLayer, Slot}, prelude::*, texture::{SamplerConfig, TextureFormat}};

let layouts = asset.slot_layouts(Slot::Base)?; // [Option<TextureLayout>; 2] (primary, secondary)
let extra = [
    ExtraLayer::new(Slot::Base, 256, 256, TextureFormat::Rgba8UnormSrgb, &base_mips),
    ExtraLayer::new(Slot::Orm,  256, 256, TextureFormat::Rgba8Unorm,     &orm_mips),
];
let (mut table, ids) = asset.upload_materials_with_extra(&device, &queue, &extra)?;
// With `texture-encode-bc`:
// let owned = OwnedExtraLayer::from_rgba8(slot, w, h, fmt, rgba)?;
// let s = owned.level_slices(); let extra_ref = owned.as_extra(&s);
// table.set_sampler(&device, SamplerConfig::default()); // defaults 8x aniso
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

- All layers in one array share `(w, h, format, mip_count)` and must satisfy `< max_texture_array_layers` and `< BUCKET_LIMIT` (`1 << 28`, reserving top bits for 4-bucket `BUCKET_FLAGS`).
- **All-bucket inspection:** `asset.slot_bucket_layouts(Slot::Base)?` returns `[Option<TextureLayout>; 4]`; feature-aware zero-alloc `asset.slot_layout_entries(Slot::Base)?` (on both `Asset` and `CachedAsset`) iterates `(binding, TextureLayout)` across every occupied bucket (1, 2, or 4 depending on `texture-buckets`/`texture-buckets-4`).
- **ORM+Height baking (`vela-bake`):** pass `--preserve-orm-height` on the CLI or set `BakeOptions::preserve_orm_height = true` (library: `vela_bake::gltf::materials::orm_with_height`) to preserve the alpha height channel through constant-folding and mip generation for POM.

## GPU-Renderable `D2Array` Materials & `D2` Layer Views (`texture-render-target`)

```rust
use vela::texture::{RenderableArrayOptions, Texture, TextureFormat, TextureLayout};
// Allocates RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_DST (+ optional COPY_SRC).
// Set `sampled_format` (e.g. Rgba8Unorm storage + Rgba8UnormSrgb D2Array view) for linear shader writes sampled as sRGB:
let opts = RenderableArrayOptions::default().with_sampled_format(TextureFormat::Rgba8UnormSrgb);
let base = Texture::allocate_renderable(&device, unorm_layout, opts)?; // or allocate_renderable_with_shared_sampler
// Checked single-layer D2 views (for render targets or `Hud::register_texture` without readback):
let rt_view = base.layer_view(layer, mip)?;
let hud_view = base.layer_view_with_format(layer, 0, TextureFormat::Rgba8UnormSrgb)?;
```

## GPU Dirty-Layer Mipmap Generation (`texture-mip-gen`)

```rust
use vela::gpu::mip_gen::{MipFilter, MipGenerator};
let mut mip_gen = MipGenerator::new(&device);
mip_gen.generate_layer(&device, &mut encoder, &base, dirty_layer, MipFilter::SrgbBase)?;
mip_gen.generate_layer(&device, &mut encoder, &normal, dirty_layer, MipFilter::Normal)?;
mip_gen.generate_layer(&device, &mut encoder, &orm, dirty_layer, MipFilter::LinearOrm { preserve_roughness: true })?;
```

- Encodes fullscreen render passes for mips `1..mip_count` on `RENDER_ATTACHMENT | TEXTURE_BINDING` arrays (no `STORAGE_BINDING`, no CPU readback, safe to batch multiple layers/textures into one `CommandEncoder`, exact 2×2 even / 3×3 polyphase odd weights, `r^4` roughness energy preservation when `preserve_roughness: true`).
