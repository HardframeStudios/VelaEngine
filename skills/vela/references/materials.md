# Materials, PBR, IBL & transparency

**Choose the input:** `Material` for scalar factors, `MaterialTable` for shared texture maps and alpha, [dynamic arrays](material-arrays.md) for editable layers and mip chains, [environment](environment.md) for sky illumination. Table entries don't contain shader programs. Use [custom rendering](shaders.md) for additional bindings or shading logic.

Feature gates (`Cargo.toml`, `crates/vela-lighting/Cargo.toml`):
- `textures` = GPU `Texture` + `gpu::Renderer::with_textures`; format features `texture-rgba8`, `texture-bc5/bc6h/bc7`, `texture-astc`, `texture-etc2`, `ktx2`, `zstd`.
- `pbr` = `MaterialTable`/`PbrMaterial`/`AlphaMode` + `gpu::Renderer::with_materials`; `advanced-lighting` = `LightingPipeline` material table (`vela-lighting/materials`); `textured-geometry` = DAG UV preservation; `hdr-transparency` = sorted alpha blend; `ibl` = `lighting::ibl::Probe` (`hdr` + `vela-lighting/ibl`); `texture-buckets` = second resolution array (`BUCKET` bit 29, layers 5..9); `transmission`/`optics` = dielectric lenses.
- `LightingPipeline::new` needs `gpu` + a lighting module (`lighting` in apps); `HdrConfig.enabled` defaults `true` (`crates/vela-lighting/src/split.rs`). Lights/shadows/stages → [lighting](lighting.md); post → [post](post.md); raw renderer → [render](render.md).

Scalar materials (`src/geometry.rs`, `src/view_table.rs`):
- `Material { color, roughness, metalness, emissive }` is linear RGB; `0xRRGGBB` converts sRGB→linear; `Material::metal(color, rough)`, `Material::glow(emissive)`. `Mesh::new(g, mat)`; `Mesh { material, base_map, material_id, surface_detail, double_sided, cast_shadows }`.
- `Mesh::with_base_map(layer)` (`textures`) multiplies base RGB by an array layer in `gpu::Renderer::with_textures` (`src/gpu_texture.rs`); missing UV samples (0,0). In `LightingPipeline`, `Mesh::with_material_id(id)` (`pbr`) selects `MaterialTable.entries[id]`; invalid IDs use scalar shading; `material_id` wins over `base_map` (`src/lighting_runs.rs`).
- `Mesh::with_surface_detail(SurfaceDetail::{Foliage,Bark,WeatheredStone,Soil})` adds no textures/passes; encoded only for dielectrics (`metalness == 0`), scaled by `LightingSettings.surface_grain` (default `0.0`) within ~28 world units (`crates/vela-lighting/src/shaders/surface_detail.glsl`). `double_sided` defaults `true`; set `.with_double_sided(false)` for opaque solids.

## Install a PBR table

With `advanced-lighting,texture-rgba8` and the [reference scene](lighting.md), set up once before drawing. This 2×2 sRGB checker includes its 1×1 mip. Keep `maps` for [in-place layer updates](material-arrays.md).

```rust
use vela::texture::{Extent3d, Texture, TextureFormat, TextureLayout};
let layout = TextureLayout {
    size: Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
    format: TextureFormat::Rgba8UnormSrgb,
    mip_count: 2,
};
let pixels = [255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255];
let tail = [188, 188, 188, 255];
let maps = Texture::upload(&device, &queue, layout, &[&pixels[..], &tail[..]])?;
let table = MaterialTable::new(maps.clone(), [PbrMaterial {
    base_map: Some(0),
    ..Default::default()
}]);
pipe.set_materials(table)?;
if let Some(mesh) = scene.get_mut::<Mesh>(cube) {
    mesh.material.color = Vec3::ONE;
    mesh.material_id = Some(0);
}
```

For more maps, assign `table.normal`, `table.orm`, `table.emissive` to `Some(texture)` on a mutable table and set the corresponding entry's `normal_map`, `orm_map`, `emissive_map` to `Some(layer)` before installation. See `examples/shared/outdoors.rs` and `examples/shader_lab/textures.rs`.
- Map IDs are zero-based layers (or bucket tile IDs; `texture-buckets` / `pbr::TILE_SHIFT`, `examples/rings/display.rs`); missing/out-of-range layers are identity (map disabled). All maps share the base sampler and UV set. Base RGB, roughness, metallic and emissive multiply the mesh's linear `Material` factors — use unit factors to display maps alone (`crates/vela-texture/src/pbr.rs`).
- Channels: base/emissive `Rgba8UnormSrgb` (or BC7/ASTC/ETC2 sRGB); normals `Rgba8Unorm` or `Rg8Unorm`/`Bc5RgUnorm` (XY; positive Z reconstructed); ORM linear `Rgba8Unorm`/`Bc7RgbaUnorm` built with `pack_orm(&mut rgba, &ao, &rough, &metal)?` → `[ao, rough, metal, 255]` (A free). `MaterialTable::validate()` rejects sRGB normal/ORM and too few channels; `material_buffer` validates at install (`src/gpu_pbr.rs`). Failure → `TextureError::UnsupportedFormat/InvalidSize`.
- `LightingPipeline::set_materials(table)?` (`advanced-lighting`) replaces the whole table, invalidates static shadows and rebuilds bindings; reinstall after table edits (`src/lighting_materials.rs`). `gpu::Renderer::with_materials(...)` (`pbr`) is the non-lighting forward path; keep arrays/slot count fixed and use `PbrBindings::set_material(queue, id, entry)` for record-only edits. For baked assets use `asset.upload_materials(&device, &queue)?`; for streaming use `manager.materials(asset)?` ([streaming](streaming.md)).

Alpha & transparency:
- `AlphaMode::Opaque`; `Mask(cutoff)` discards coverage below cutoff, including in CSM shadows; `Blend` = straight source alpha, sorted back-to-front by instance center, no depth or shadow writes, and uses the original indexed mesh (never DAG-compacted) (`src/lighting_materials.rs`, `crates/vela-texture/src/pbr.rs`).
- Compile-time fallback: **only without** the `hdr-transparency` feature does `set_materials` convert every `Blend` entry to `Mask(0.5)`. With `hdr-transparency`, Blend is kept but sorting/blending runs only when HDR is enabled, `STAGE_HDR` is active and `DebugView::Lit`; otherwise `sort_blends` skips sorting/blending (no transparent pass). Blends render in the linear HDR pass after opaque and before post; `draw_transparent` is automatic in `LightingPipeline`. `gpu::Renderer`'s PBR path has its own sorted `draw_blended` (`src/gpu_renderer.rs`).

## Environment (`ibl`)
- Baked `.vela` environment: `asset.upload_environment(&mut pipe.renderer, &queue)?` (`src/asset/upload.rs`), or page it via [streaming](streaming.md). Returns `true` when the Environment slot exists; installs cube mips + preconvolved SH (`asset.diffuse`).
- Runtime panorama: [generate and install a probe](environment.md). The probe replaces hemisphere diffuse and specular, not the background. `None` restores the fallback; zero gain does not.

Transmission/optics: analytical `Dielectric` nodes are not `MaterialTable` materials: `scene.add("lens").scale(Vec3::splat(0.4)).with(Dielectric::default());` (`transmission`; unit sphere transformed by node, no mesh, no recursive refraction; `attenuate(color, distance)`, `ior`, `transmission`, `roughness`; subfeatures via `optics`). Details and limits → [optics](optics.md).

Checks / symptoms: black maps → IDs are zero-based; verify `material_id` entry count; sRGB normal map → validation error; mip count/level size mismatch → `TextureError::InvalidMipCount/LevelSize` (supply all mips, largest first); edits not visible → reinstall `set_materials` before capture; Blend becomes cutout → built without `hdr-transparency`; Blend unsorted/unblended → HDR disabled, `STAGE_HDR` off, or `DebugView != Lit` (sorting is skipped); scalar detail invisible → nonzero `metalness` or `settings.surface_grain == 0`; baked textures wrong → profile features (`profile-bc/astc/etc2`) must match device and [assets](assets.md) features. Example art: `examples/terrain.rs`, `examples/rings/catalog.rs`, `examples/rings/display.rs`, `examples/baked.rs`.
