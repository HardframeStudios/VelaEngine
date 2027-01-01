# Baking and loading assets

## Bake offline

The `vela-bake` features below belong to the tool, **not** `vela-engine`.

```sh
cargo install vela-bake --features scene,animation,audio,profile-astc
vela-bake scene.glb scene.vela --environment sky.hdr --max-orm 2048 --dag --report scene.json
vela-bake actor.glb actor.vanim
vela-bake clip.wav clip.vaud --audio-codec qoa --audio-rate 48000
vela-bake hall.hdr hall.bc.ktx2 --profile bc --role light
vela-bake wall.png wall.astc.ktx2 --profile astc --role color
```

- `gltf` imports GLB/glTF. `meshopt` reads KHR/EXT meshopt and quantized attributes; limit `BakeOptions::max_decompressed_size` (default 2 GiB). `--dag` / `--dag-quality` build virtual geometry independently of `scene` and texture buckets.
- `scene` imports perspective cameras and punctual lights. `VELA_scene` extras or `--scene-sidecar FILE.json` add area lights, world lighting, shadow flags, active camera and view color. Missing `zfar` uses `BakeOptions::open_far` (2e6). Orthographic cameras warn.
- `animation` writes `.vanim`. `audio` reads WAV; add `vorbis`, `opus`, `flac` for those inputs. QOA is an **output** codec alongside `i16`, `f32`, `v1`.
- `ktx2` reads RGBA8 KTX2; add `basis` for Basis sources. Match `--profile bc|astc|etc2|plain` to the target. `--effort fast|default|slow` defaults to `fast`. `--toksvig F` scales normal-variance correction in ORM mips (default 1.0, minimum 0).
- `--max-texture-size N` or `--max-{base,normal,orm,emissive} N` caps resolution. Extra texture buckets require compatible sampler/texture limits; omit `texture-buckets*` for a 16-texture target. Inspect `--report` or `Bake::warnings`; `--strict` elevates warnings to errors.

## glTF fidelity

- The baker flips the normal map green channel and applies `KHR_texture_transform` to UVs. Do neither again. The extension's `texCoord` overrides the map's UV set.
- A primitive has one material UV stream. Base, emissive, metallic-roughness, normal, occlusion choose the mapping in that order (zero-factor emission last). Conflicting maps are dropped with a `Material` warning. Remap before export.
- Vertices weld; indices may change but triangle order is preserved. Primitives with matching accessors, mode and UV mapping may share geometry.
- `.vela` stores no glTF filter state. `magFilter=NEAREST` warns; `minFilter` is ignored silently. `table.set_sampler` affects all maps in the table.
- Point/spot candela are stored as `4π × candela`; `Component::attach` converts back. A `WORLD` component adds a `HemisphereLight`; check for one before adding fill.

## Load `.vela`

Enable `asset` plus `asset-compress` for compact geometry, `asset-scene` for scene components, and the texture formats in the file. `Asset` borrows the image bytes. Instantiation creates scene objects, not GPU resources.

```rust
use vela::asset::Asset;

let bytes = std::fs::read("scene.vela")?;
let asset = Asset::read(&bytes)?;
let ids = asset.instantiate(&mut scene)?;
let camera = asset.active_camera_index().map(|i| ids[i]); // asset-scene
scene.update_world();
```

`active_camera_node()` is one-based; `active_camera_index()` is zero-based. Inspect `component.kind_code()`, `flags()`, `is_active()`, `cast_shadow()` rather than comparing `ComponentKind` to a numeric code. Use `instantiate_dynamic` for moving props; `instantiate` marks static casters.

- `asset` + `pbr` upload materials; `advanced-lighting` provides `LightingPipeline::set_materials`.
- `upload_materials_with_options` shares a sampler within a call. For reuse **across** assets call `upload_materials_with_cache(&device, &queue, options, &mut samplers)?`. The extra-layer path returns `(table, map_ids)` and does not accept `SamplerCache`.

```rust
if !asset.materials.is_empty() {
    let table = asset.upload_materials_with_options(&device, &queue, Default::default())?;
    pipe.set_materials(table)?;
}
asset.upload_environment(&mut pipe.renderer, &queue)?; // ibl
if let Some(cm) = asset.color_management() { cm.apply(&mut post.settings); } // asset-scene + post
```

## Texture profiles and standalone files

- `vela::texture::{TextureProfile, TextureRole}` (`textures`): `TextureProfile::choose(device.features(), &roles, &baked)` returns `Option<TextureProfile>`. Enable matching `profile-bc`, `profile-astc`, `profile-etc2` or `profile-plain`; ETC2 light data also needs `texture-rgb9e5`.
- BC6H and RGB9E5 light are linear. ASTC uses `range * texel²` after filtering; read `Ktx2::light_range()`. Override the brightest-texel default with `--light-range F`.
- `ktx2`: `Ktx2::parse(&bytes)?.upload(&device, &queue, budget)?`. `obj`: `vela::obj::decode_groups(&bytes)?`.

## Baked light

Baker `baked-light` accepts `BakeOptions::light` via Rust. V6 is written only for assets with light. Engine `asset-light` reads `asset.light` (otherwise `UnsupportedVersion(6)`); `baked-light` renders it. References are one-based, zero means absent.

- Key `LightInput::surfaces` by zero-based glTF `(node, primitive)`. Supply one value per source accessor element **before** welding. For maps, `light_uv` selects a separate `TEXCOORD` set in `[0,1]`; sample `rect.xy + light_uv * rect.zw`.
- `LightGroup` combines up to 4 weighted layers out of 256. Store linear exitance, no π factor. `LightContent::{SUN, SKY, LOCAL}` replaces live diffuse contributions. Recheck `group.replaced(&layers)?` after edits: zero-weight slots still participate in conflict checks.
- `BakedSurface::Vertices` uses RGB9E5 streams. Cluster `c` starts at `vertices().len() + dag.light_start(c)`. For manual builds use `geometry.virtualized_lit(config, &planes)?`; `light_metres_per_unit` defaults to 0.5, zero ignores light gradients during simplification.
- `BakedSurface::Maps` uses one encoding family across maps: `Linear` or `SquareRoot { range }`.

## Named LOD levels

`instantiate` does not fold levels. `instantiate_with_lods` or `instantiate_with_lod_options` groups `X_LOD1`, `X.LOD1`, `LOD1/X` with `X`, `X_LOD0`, or the finest available rank. Match parts by material or equal-count order and keep local transforms aligned. Inspect `LodInstantiation::plan` for `folds`, `hidden`, `stray`.

`LodInstantiateOptions` divides projected error by `bias * tier_bias`. Values above 1 switch to coarser levels earlier; below 1 retain detail longer.
