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
- **`PbrMaterial::wrap: [Wrap; 2]`** (`with_wrap(u, v)` = `Wrap::{Repeat, Mirror, Clamp}`) applies to all maps of the material, including cutout shadows and parallax (minified maps blur slightly at seams). The glTF bake filters mips by this mode (a layer that one material repeats is baked to repeat); `set_sampler` comes too late for that, so mips under it stay baked to repeat.
  - First table with a non-`Repeat` wrap rebuilds map-sampling pipelines: call `lighting.renderer.set_map_wraps(true)` before `frame_pipelines` to precompile.
  - `gpu::Renderer` locks wrap support once in `with_materials`: later `set_material` returns `false` for a mode absent from that table. `set_sampler` mirror/clamp overrides the whole table.
  - Custom pipelines using `material_maps.glsl` take `vela_shader::WRAP_PIPELINE_OPTIONS`, pass `mat_wrap(mat)` to `*_sample_uv`, and read layers via `mat_orm(mat)` / `mat_emissive(mat)` (not `layers.z`/`layers.w`).
- **Format checks (`MaterialTable::validate`):** enforces normal = linear `>=2` ch and ORM = linear `>=3` ch (`[ao, rough, metal, height]` via `pack_orm`/`pack_ormh`); author base/emissive as sRGB. Customize filtering via `table.base.sampler` or `table.set_sampler(&device, SamplerConfig::default())` before `pipe.set_materials(table)?`.

## Structs & Minimal PBR Table

```rust
// Requires a format feature such as `texture-rgba8`.
// PbrMaterial { base_map: None, normal_map: None, orm_map: None, emissive_map: None,
//   normal_scale: 1., occlusion_strength: 1., parallax_scale: 0.,
//   diffuse_transmission: 0., diffuse_transmission_tint: [1.; 3], wrap: [Wrap::Repeat; 2],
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

- **Back-lit glass diffuse transmission (`pbr-glass`):** `PbrMaterial::with_diffuse_transmission(strength, tint)` adds a shadow-tested back-facing diffuse transmission term `(tint * strength * albedo / PI) * back_irrad` to closed `AlphaMode::Glass` blocks (`strength == 0.0` skips the shadow tap).
- **Prewarm PBR pipelines without texture allocation:** build `PbrPipelines::with_options(&device, format, PbrPipelineOptions { wraps, warm_blend, warm_uv_phase })` upfront, then pass to `Renderer::with_materials_and_pipelines` or upgrade an existing renderer in place with `renderer.attach_materials(table, pipelines)?`.
- **Forward RGB sun transmittance & GLSL hooks (`forward-transmittance`, `forward-hooks`):**
  - Zero-GLSL planar atlas projector (`forward-transmittance`): `SunTransmittanceProjector::from_texture(&device, SunTransmittanceSpec { origin, u_axis, v_axis, strength, max_distance, outside_rgb }, &atlas)?` → `renderer.set_sun_transmittance(Some(&proj))` filters direct `light_irrad` only (preserves hemisphere fill & specular).
  - Runtime GLSL hooks (`forward-hooks`, Group 2 bindings `0` `app_params`, `1` `app_maps`, `2` `app_sampler`): `ForwardPbrShader::compile(&ForwardHookSource { helpers, surface_body, sun_transmittance_body, lighting_body })?` → `renderer.set_forward_hook(Some((&shader, &layout, group2)))` exposes pre-BRDF `app_forward_surface(inout ForwardSurface s)` (modifies albedo/roughness/metallic/normal/ao/emission before highlights), `app_sun_transmittance(p, n, l, vis) -> vec3`, and post-BRDF `app_forward_lighting(...)`.
