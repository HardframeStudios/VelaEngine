# Materials, PBR `MaterialTable`, Normals & Transparency

Features: `textures`, `texture-rgba8`/`profile-{bc,astc,etc2}`, `pbr`, `advanced-lighting` (`LightingPipeline::set_materials`), `hdr-transparency` (`AlphaMode::{Blend, Glass}`), `texture-buckets` (`BUCKET = 1<<29`). Dynamic/extra layers → [material-arrays.md](material-arrays.md); IBL → [environment.md](environment.md).

## Invariants

- **Normal-map convention is `+dP/dv` (DirectX Y-down / flipped G vs glTF/OpenGL):** `vela-bake` auto-flips glTF normals; runtime normal uploads must encode `+dP/dv` (`Rgba8Unorm`/`Rg8Unorm`/`Bc5RgUnorm`, linear, `>=2` ch; +Z reconstructed).
- **Channel boundaries:** metallic-roughness + AO + `orm.a` POM height (`parallax`) + normal + emissive + alpha + `SurfaceDetail` (`App(id)`: [lighting.md](lighting.md)) only (no clearcoat, subsurface, sheen, anisotropy, per-mesh custom shader, or vertex colors).
- **Maps multiply scalar `Material` factors:** set `mesh.material = Material { color: ONE, roughness: 1., metalness: 1., emissive: ZERO }` (or unit values) when textures drive PBR.
- **`Blend` or `Glass` (`PbrMaterial::opacity` = `o`, base-map alpha = `c`):** `Blend` fades the whole surface by `c*o`, reflection too (glTF `BLEND`, what importers set): use it to fade out, `o = 0` is gone. `Glass` in `LightingPipeline` keeps the reflection of a dielectric: `out = c*(o*diffuse + reflection) + (1 - c*(1 - (1-o)*(1-R)))*behind`, `R` = mean directional reflectance (0.04 head-on); a metal fades as with `Blend`. Windows: `alpha: Glass, opacity: 0.05..0.2`, `metalness: 0`, `roughness < 0.1`, IBL or SSR for something to mirror; hide the mesh to remove it. Both: sorted, no depth, no shadow. `gpu::Renderer` draws `Glass` as `Blend`. In `.vela`: `asset::Surface::alpha = 3`, never set by the glTF import; engines before it refuse such a file.
- **`PbrMaterial::wrap: [Wrap; 2]`** (U, V; `with_wrap(u, v)`) = `Wrap::{Repeat, Mirror, Clamp}` for all maps of the material, also in cut-out shadows and with parallax. The shader turns the coordinate (`wrap_uv` in `material_maps.glsl`) under the default repeating sampler, so it takes no binding. That code is behind the pipeline constant `MAPS_WRAP`: `set_materials` calls `renderer.set_map_wraps(table.wraps())`, and tables that only repeat draw with pipelines that do not have it (as a branch it made terrain 2 % slower on an M1). The first table with another mode builds the pipelines that sample maps again. To compile ahead of the table, call `lighting.renderer.set_map_wraps(true)` before `frame_pipelines`. `gpu::Renderer` decides once, in `with_materials`: later `set_material` returns false for a mode its table did not have. Own pipelines with `material_maps.glsl` take `vela_shader::WRAP_PIPELINE_OPTIONS`. Turned coordinates stay `0.5 * footprint` off the edges, or the sampler would blend in the opposite one: magnified maps are exact, minified ones differ from a mirroring sampler by a slight blur at the seams. A sampler set to mirror or clamp by `set_sampler` applies to the whole table instead. In your own shader pass `mat_wrap(mat)` to `*_sample_uv`, and take layers from `mat_orm(mat)` / `mat_emissive(mat)`: the top two bits of `layers.z` / `layers.w` hold the mode.
- **Format checks (`MaterialTable::validate`):** enforces normal = linear `>=2` ch and ORM = linear `>=3` ch (`[ao, rough, metal, height]` via `pack_orm`/`pack_ormh`); author base/emissive as sRGB. Customize filtering via `table.base.sampler` or `table.set_sampler(&device, SamplerConfig::default())` before `pipe.set_materials(table)?`.

## Structs & Minimal PBR Table

```rust
// PbrMaterial { base_map: None, normal_map: None, orm_map: None, emissive_map: None,
//               normal_scale: 1., occlusion_strength: 1., parallax_scale: 0., wrap: [Wrap::Repeat; 2], opacity: 1., alpha: AlphaMode::Opaque /*|Mask(f32)|Blend|Glass*/ }
// MaterialTable { base: Texture, normal, orm, emissive: Option<Texture>, #[cfg(texture-buckets)] buckets: [Option<Texture>;4], #[cfg(texture-buckets-4)] buckets_extra: [Option<Texture>;8], entries: Vec<PbrMaterial> }
use vela::{prelude::*, texture::{Extent3d, Texture, TextureFormat, TextureLayout}};

let layout = TextureLayout { size: Extent3d { width: 2, height: 2, depth_or_array_layers: 1 }, format: TextureFormat::Rgba8UnormSrgb, mip_count: 2 };
let mip0 = [255,255,255,255, 0,0,0,255, 0,0,0,255, 255,255,255,255];
let mip1 = [188,188,188,255];
let maps = Texture::upload(&device, &queue, layout, &[&mip0[..], &mip1[..]])?;
let mut table = MaterialTable::new(maps.clone(), [PbrMaterial { base_map: Some(0), ..Default::default() }]);
// Optionally set table.normal / table.orm / table.emissive before installing:
pipe.set_materials(table)?; // replaces whole table & invalidates static shadows
if let Some(m) = scene.get_mut::<Mesh>(cube) { m.material.color = Vec3::ONE; m.material_id = Some(0); }
```
- `material_id` wins over `base_map`; invalid IDs fall back to scalar `Material`. `SurfaceDetail::{Foliage, Bark, WeatheredStone, Soil}` applies only to dielectrics (`metalness == 0`) when `settings.surface_grain > 0`. Forward `gpu::Renderer`: `PbrBindings::set_material(queue, id, entry)`.
