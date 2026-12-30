# Materials, PBR `MaterialTable`, Normals & Transparency

Features: `textures`, `texture-rgba8`/`profile-{bc,astc,etc2}`, `pbr`, `pbr-parallax` (forward POM without `hdr`), `pbr-glass` (forward `AlphaMode::Glass` reflection), `instance-uv-phase` (per-instance UV phase), `advanced-lighting` (`LightingPipeline::set_materials`), `hdr-transparency` (`AlphaMode::{Blend, Glass}`), `texture-buckets` (`BUCKET = 1<<29`).

## Invariants

- **Normal-map convention is `+dP/dv` (DirectX Y-down / flipped G vs glTF/OpenGL):** `vela-bake` auto-flips glTF normals; runtime normal uploads must encode `+dP/dv` (`Rgba8Unorm`/`Rg8Unorm`/`Bc5RgUnorm`, linear, `>=2` ch; +Z reconstructed).
- **Channel boundaries:** metallic-roughness + AO + `orm.a` POM height (`parallax`) + normal + emissive + alpha + `SurfaceDetail` (`Standard | Foliage | Bark | WeatheredStone | Soil | App(u8)`) only — no clearcoat, subsurface, sheen, anisotropy, or vertex colors.
- **Maps multiply scalar `Material` factors:** set `mesh.material = Material { color: ONE, roughness: 1., metalness: 1., emissive: ZERO }` when textures drive PBR.
- **`hdr-transparency` downgrade trap:** without feature `hdr-transparency` (OFF in `default`), `pipe.set_materials(table)` silently converts `AlphaMode::Blend` and `AlphaMode::Glass` entries into `AlphaMode::Mask(0.5)`.
- **`Blend` vs `Glass` (`PbrMaterial::opacity` = `o`, base-map alpha = `c`):**
  - `Blend` fades the whole surface (including reflection) by `c * o` (glTF `BLEND`): `o = 0` disappears.
  - `Glass` in `LightingPipeline` preserves dielectric reflection: `out = c*(o*diffuse + reflection) + (1 - c*(1 - (1-o)*(1-R)))*behind` (`R` ≈ 0.04 head-on); metals fade like `Blend`. Windows: `alpha: Glass, opacity: 0.05..0.2, metalness: 0, roughness < 0.1` with IBL or SSR; hide the mesh to remove it.
  - Both are sorted, depth-write off, no shadows. In `gpu::Renderer`, enable `pbr-glass` to preserve dielectric sky-hemisphere reflection + direct specular on `Glass` via premultiplied alpha (`Blend` still fades reflection with opacity; opaque/mask keep `FORWARD_GLASS = false`); without `pbr-glass`, `gpu::Renderer` draws `Glass` as `Blend`. In `.vela`, `asset::Surface::alpha = 3` (never emitted by glTF import).
- **`PbrMaterial::wrap: [Wrap; 2]`** (`with_wrap(u, v)` = `Wrap::{Repeat, Mirror, Clamp}`) applies to all maps of the material, including cutout shadows and parallax (minified maps blur slightly at seams).
  - First table with a non-`Repeat` wrap rebuilds map-sampling pipelines: call `lighting.renderer.set_map_wraps(true)` before `frame_pipelines` to precompile.
  - `gpu::Renderer` locks wrap support once in `with_materials`: later `set_material` returns `false` for a mode absent from that table. `set_sampler` mirror/clamp overrides the whole table.
  - Custom pipelines using `material_maps.glsl` take `vela_shader::WRAP_PIPELINE_OPTIONS`, pass `mat_wrap(mat)` to `*_sample_uv`, and read layers via `mat_orm(mat)` / `mat_emissive(mat)` (not `layers.z`/`layers.w`).
- **Format checks (`MaterialTable::validate`):** enforces normal = linear `>=2` ch and ORM = linear `>=3` ch (`[ao, rough, metal, height]` via `pack_orm`/`pack_ormh`); author base/emissive as sRGB. Customize filtering via `table.base.sampler` or `table.set_sampler(&device, SamplerConfig::default())` before `pipe.set_materials(table)?`.

## Structs & Minimal PBR Table

```rust
// Requires a format feature such as `texture-rgba8`.
// PbrMaterial { base_map: None, normal_map: None, orm_map: None, emissive_map: None,
//   normal_scale: 1., occlusion_strength: 1., parallax_scale: 0., wrap: [Wrap::Repeat; 2],
//   opacity: 1., alpha: AlphaMode::Opaque /* | Mask(f32) | Blend | Glass */ }
// MaterialTable { base: Texture, normal, orm, emissive: Option<Texture>,
//   #[cfg(texture-buckets)] buckets: [Option<Texture>; 4],
//   #[cfg(texture-buckets-4)] buckets_extra: [Option<Texture>; 8], entries: Vec<PbrMaterial> }
use vela::{prelude::*, texture::{Extent3d, Texture, TextureFormat, TextureLayout}};

let layout = TextureLayout {
    size: Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
    format: TextureFormat::Rgba8UnormSrgb, mip_count: 2,
};
let mip0 = [255,255,255,255, 0,0,0,255, 0,0,0,255, 255,255,255,255];
let mip1 = [188,188,188,255];
let maps = Texture::upload(&device, &queue, layout, &[&mip0[..], &mip1[..]])?;
let mut table = MaterialTable::new(maps.clone(), [PbrMaterial { base_map: Some(0), ..Default::default() }]);
// Optionally set table.normal / table.orm / table.emissive before installing:
pipe.set_materials(table)?; // replaces whole table & invalidates static shadows
if let Some(m) = scene.get_mut::<Mesh>(cube) { m.material.color = Vec3::ONE; m.material_id = Some(0); }
```

- `material_id` wins over `base_map`; invalid IDs fall back to scalar `Material`.
- `SurfaceDetail::{Foliage, Bark, WeatheredStone, Soil}` applies only to dielectrics (`metalness == 0`) when `settings.surface_grain > 0`; `SurfaceDetail::App(u8)` routes opaque pixels to a custom `surface-shader`.
- Forward `gpu::Renderer`: update single entries with `PbrBindings::set_material(queue, id, entry)`.

## Prewarmed Forward PBR Pipelines, Per-Instance Materials, Frosted Glass & Forward Hooks

- **Decoupled pipeline prewarming (`pbr`):** `let pipes = gpu::pbr::PbrPipelines::new(&device, format, wraps).with_blend(&device);` compiles forward PBR pipelines before allocating texture arrays; bind later with `gpu::Renderer::with_materials_and_pipelines(&device, shadow_size, table, &pipes, scene_gpu)?`.
- **Per-instance material overrides (`pbr`):** `instanced.set_material_id_at(idx, mat_id)` / `clear_material_id_at(idx)` / `material_id_at(idx)` / `effective_material_id_at(idx)` select per-instance slots (including mixed opaque/blended partitioning) without splitting `InstancedMesh` batches; `InstanceTable::material_ids` stays empty (zero cost) when unused.
- **Back-lit diffuse transmission (`pbr-glass`):** `PbrMaterial { alpha: AlphaMode::Glass, .. }.with_diffuse_transmission([r, g, b])` adds entrance-shadowed back-lit diffuse transmission packed into word 7 (zero struct growth).
- **Forward PBR fragment hooks (`pbr-hooks`):** compile with `gpu::pbr::compile_forward_pbr_hooks(ForwardPbrHookSpec { glsl, surface_hook, transmittance_hook, app_bindings })`, build via `PbrPipelines::with_hooks(&device, format, wraps, &compiled)`, and bind optional `@group(2)` with `renderer.set_pbr_app_bind_group(Some(group2))`.
  - `void app_forward_surface(inout ForwardSurface s)` runs pre-BRDF (`material_id`, `world_pos`, `normal`, `geom_normal`, `uv`, `base_color`, `roughness`, `metallic`, `ao`, `emission`, `opacity`).
  - `vec3 app_directional_transmittance(vec3 world_pos, vec3 normal, vec3 light_dir, float scalar_vis)` filters direct sunlight RGB before composition while preserving ambient fill and specular.
