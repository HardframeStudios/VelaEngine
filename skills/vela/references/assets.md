# Bake & Load Assets (`.vela`, `.vanim`, `.vaud`, `.ktx2`, `.obj`)

`ResidencyManager::prepare_view` charges the DAG hierarchy, feedback, residency and pinned cut for GPU-only clustered batches. CPU draws and mixed batches also need indexed data. Retry `Ok(false)` on the next frame; `BufferTooLarge` needs a larger cap.

`vela-bake` enables CPU-only `dag-uv` so V5 virtual meshes retain UVs even without a renderer. `ResourceCache` differentiates flat and virtual bakes of identical indexed data.

`KHR_texture_transform`: the extension's `texCoord` overrides each map's fallback set.

- Vela bakes scale, then rotation, then offset into the vertices, as three.js and the Khronos sample renderer do: `u' = cos·sx·u + sin·sy·v + ox`, `v' = −sin·sx·u + cos·sy·v + oy`. This is a glam angle of `−rotation`: UV has V down.

- One UV stream per primitive. The first map in the order base, emissive, metallic-roughness, normal, occlusion decides set and transform (`MaterialMaps`; emissive with a black factor comes last). Maps with another set or transform are left out with a `Material` warning: roughness/metallic take the mean of the map, emissive becomes 0, normal scale and occlusion strength 1. Remap them before export to keep them, `--strict` to refuse the file.

Features: `asset`, `asset-scene` (V4), `asset-light` (V6, baked light), `texture-buckets`, `profile-{bc,astc,etc2,plain}`, `obj`, `ktx2`, `zstd`, `asset-cache`, `async-asset`.

## Invariants & glTF Fidelity Checklist

- **Pure-Rust `vela-bake`** (glTF/GLB, OBJ, PNG, HDR, WAV/FLAC/Opus/Vorbis — no external DCC CLI or Python).
- **Automatic conversions (never apply twice):**
  - Normals: `vela-bake` auto-flips glTF green (`flip_green`) from `-dP/dv` → Vela **`+dP/dv`** before mip filtering.
  - Lights (`scene` feature): glTF `KHR_lights_punctual` point/spot candela × **`4π`** → V4 `Component.value`; `Component::attach` divides by `4π` back to `PointLight`/`SpotLight`.
  - `WORLD` component spawns `HemisphereLight` (visible hemispheres sum — check `asset.components` before adding fill).
- **glTF import & V4/V5 baking (`vela-bake --features scene,texture-buckets-4`):** applies `KHR_texture_transform` (offset/rotation/scale) to UVs, imports `CAMERA` + `KHR_lights_punctual` (`SUN`/`POINT`/`SPOT` with `light.range()`), imports `AREA`/`WORLD`/`VIEW_COLOR` via `VELA_scene` glTF extras or `--scene-sidecar FILE.json` (strict key/enum validation, accepts both `snake_case` and `PascalCase` `ViewTransform`/`ViewLook`, `cast_shadow`, `light_shadows`, `active_camera`), deduplicates images by content hash, folds normal variance into ORM mips (`--toksvig`), and supports `--dag` (offline Stage 3/4 `ClusterDag` in `.vela` V5), `--compress-bc1` (4 bpp BC1 with opaque/alpha bucket splitting + `bc1_blocked_by` in `--report`), `--max-texture-size`/`--max-{base,normal,orm,emissive}`, `--effort`, `--light-units compat|photometric`, `--fold-constants`, `--preserve-orm-height`, `--strip-tangents`, `--linear`, `--slot`. `COLOR_0` is stored in `.vela` but ignored by built-in GPU shaders.
- **Vertices & geometry sharing:** each glTF primitive keeps only the vertices it draws, and vertices whose stored streams have equal bits merge (`vela_bake::weld`; `-0.0` ≠ `0.0`). Triangle order and picking IDs are the source's; vertex numbers are not. Primitives with the same accessors, mode and resolved UV mapping share one geometry across materials (`gltf::GeometryKey`), so `geometries.len()` can be below the primitive count. OBJ vertices merge by index triple only. `Geometry::new` neither drops nor merges: its box covers unused vertices too.
- **Compressed & quantized glTF (feature `meshopt`, default):** `gltf::document` decodes `KHR_meshopt_compression` and `EXT_meshopt_compression` (`ATTRIBUTES`/`TRIANGLES`/`INDICES`; `OCTAHEDRAL`/`QUATERNION`/`EXPONENTIAL`, KHR also `COLOR`) into one new last buffer and re-points the views, so later code sees a plain document. A `fallback: true` buffer is not loaded unless an uncompressed view reads it. Limits come before allocation: `BakeOptions::max_decompressed_size` (2 GiB), and a stream must be ≥ `meshopt::Layout::smallest()` (≤ 1024× growth). `meshopt::decode` also reads streams outside glTF, in every version meshoptimizer writes (vertices 0 and 1, indices 0 and 1). `KHR_mesh_quantization` needs no feature: read positions/UVs with `gltf::quantized::vectors::<N>`, normals/tangents with `directions::<N>` (unit length restored, `w` kept); not with the readers of the gltf crate, which divide integers that are not normalized. The scale is in the node or in `KHR_texture_transform`, never in the vertices.
- **KTX2 & Basis sources (`vela-bake` features `ktx2`, default, and `basis`):** a material slot (`--slot`, `Bake::set_slot_map`/`set_slot_texture`) and a texture file of its own take RGBA8 KTX2 and, with `basis` (pure-Rust `basisu`), ETC1S, UASTC, UASTC HDR 4×4 and 6×6. Nothing is transcoded at run time. Blocks go straight to the target format where that is possible; BC5 normals, `--flip-y`, BC6H and ASTC light are decoded and encoded again. **Bake from the source image whenever it exists:** with 1024² maps the way over ETC1S gave 39 dB for colour and 1.5° for normals, the way from PNG 51–52 dB and 0.2–0.8° (BC, ASTC). Name `--role normal`: normals look like data. sRGB and role must agree, else it is an error. Images inside a glTF (`KHR_texture_basisu`) are not read. A `dev` build outside this workspace needs `[profile.dev.package.basisu] overflow-checks = false`, else valid 6×6 light maps fail.
- **Texture per device (`vela_texture::roles`):** `TextureProfile::{Bc,Astc,Etc2,Plain}` × `TextureRole::{Color,Data,Normal,Light}` → `format(role)`. Files are named `hall.bc.ktx2` (`file_name`). Pick before the download: `TextureProfile::choose(device.features(), &roles, &baked)`; `Plain` (RGBA8/RGB9E5, 4× the memory) runs everywhere. Light: BC6H and RGB9E5 are linear, ASTC holds `light = range * texel²` (square after filtering) with `Ktx2::light_range()`, `NativeTexture::encoding()` for the `LightMap`.
- **ASTC light range:** `--light-range` near the 99.99th percentile instead of the brightest texel (default) cut the mean error by a sixth on 2048² maps; at the 99th percentile the lights themselves are cut off.
- **Cameras:** perspective only; an orthographic one becomes a warning. Without `zfar` the far plane is `BakeOptions::open_far` (2e6, as in three.js): `Camera` and `.vela` need a finite value, and reverse-Z loses no depth precision by it. `active_camera` and `light_shadows` accept the name of the glTF node or of the camera/light itself.
- **Nothing is dropped silently:** `Bake::warnings` lists what the source holds and the bake lacks or never draws (`Warning { kind, place, detail }`: extensions, extra scenes, animations, points and lines, `COLOR_0`, OBJ materials). The CLI prints it as `warning: …` and adds `warnings` to `--report`; `BakeOptions::strict` / `--strict` turns it into an error. For `.vanim`: `animation::import_with_warnings`. New import code that skips something pushes a `Warning`, never `eprintln!`.
- **Inspect without Python binary parsers:** use `vela-bake ... --report out.json` (`devtools`) + `jq`, or `Asset::read(&bytes)?` in Rust. Match bake profile to app (`bc`→`profile-bc`, `astc`→`profile-astc`, `etc2`→`profile-etc2`, `plain`→`profile-plain`).

## Bake & Load

```sh
cargo install vela-bake --features scene,texture-buckets-4,animation,audio
vela-bake scene.glb scene.vela --environment sky.hdr --max-orm 2048 --dag --report scene.json # + --profile bc|astc|etc2 --effort fast|default|slow --compress-bc1 --light-units photometric --scene-sidecar extras.json (supports `extra_point_lights`, `area_lights`, `light_shadows`, `active_camera`)
vela-bake light.hdr hall.bc.ktx2 --profile bc # light map; astc|etc2|plain, --light-range 8, --zstd
vela-bake wall.ktx2 wall.astc.ktx2 --profile astc --role color # feature basis; color|data|normal|light, --flip-y
vela-bake actor.glb actor.vanim
vela-bake clip.wav clip.vaud --audio-codec i16 --audio-channels auto --audio-rate 48000 # or --audio-codec qoa; accepts input dir for batch conversion
```

```rust
// AssetData { materials: Vec<Surface>, geometries: Vec<Geometry>, nodes: Vec<(Node, N)>, #[cfg(asset-scene)] components: Vec<Component>, images, #[cfg(asset-light)] light: AssetLight, diffuse }
// vela::asset::components: `Component::kind` is a `ComponentKind` newtype (use `c.kind_code()`, `c.flags()`, `c.is_active()`, `c.cast_shadow()` — `c.kind == CAMERA` is a compile error!). SUN=1..VIEW_COLOR=7, FLAG_CAST_SHADOW/ACTIVE/NO_SHADOW, `asset.active_camera_node()`.
// ColorManagement { view_transform: ViewTransform, look: ViewLook, exposure: f32, gamma: f32 }
use vela::{asset::Asset, prelude::*};

let bytes = std::fs::read("scene.vela")?;
let asset = Asset::read(&bytes)?;
let ids = asset.instantiate(&mut scene)?; // static_caster=true (`instantiate_dynamic` for movable props; `instantiate_with_lods` folds `_LOD1`/`LOD1/` carriers and redirects slots to live base handles; `instantiate_with_lod_options` adds `LodTierThreshold::{Absolute, RelativeToRadius}`, `bias`/`tier_biases`, and `Option<Object>` carrier tracking)
scene.update_world();
if !asset.materials.is_empty() {
    pipe.set_materials(asset.upload_materials_with_options(&device, &queue, MaterialUploadOptions::default())?)?; // creates 1 shared GPU sampler (zero discarded samplers); use `upload_materials_with_cache(..., &mut SamplerCache)` across multiple assets, or `upload_materials_with_extra`
}
asset.upload_environment(&mut pipe.renderer, &queue)?; // ibl
if let Some(cm) = asset.color_management() { cm.apply(&mut post.settings); } // asset-scene + post
```

## Baked Light (`asset-light`, V6; baker feature `baked-light`)

`asset.light: vela::asset::light::AssetLight { layers, groups, surfaces, streams }`. References are one-based, zero = absent. `asset-light` only carries the data; `baked-light` draws it: `asset.attach_light(..)` and `pipe.baked.load_map(..)` in [lighting.md](lighting.md#baked-light-baked-light).

- **Layer** = linear light a white matte surface sends out, `≥ 0`, no `π`. Result: `Σ weight · layer` over at most `MAX_ACTIVE_LAYERS` = 4 places of a `LightGroup`, from at most `MAX_LAYERS` = 256 layers. Bake switchable light as the difference to the rest, never as a second full set.
- `LightContent::{SUN, SKY, LOCAL}` says what a layer replaces. `group.replaced(&layers)?` → live diffuse light to leave out; it counts layers of weight 0, and fails if two active layers replace different light. Call it again after changing weights.
- **Surface** of a node: `BakedSurface::Vertices { stream }`, or `Maps { rect, texels_per_metre }` with map position `rect.xy + light_uv · rect.zw`. `Geometry::light_uvs()` is unorm16×2.
- **Stream** = one geometry + a plane per layer, RGB9E5 per vertex (`pack_rgb9e5`/`unpack_rgb9e5`, error ≤ `max(rgb)/510`). `None` = no light of that layer here. Nodes share the mesh, never copy it for other light. With a hierarchy (`build_dag`) every plane goes on past `vertices().len()` with the light of the cluster vertices, coarse to fine: cluster `c` starts at `vertices().len() + dag.light_start(c)` and has `vert_count` values, a group is one range. The second UV set is shared, so it lies in the vertex pages: `dag.cluster_light_uvs(c)`, the last word per vertex.
- **Maps** are files of their own (`LightMap { file, size, encoding }`): one size, all `Linear` or all `SquareRoot { range }` (`range · texel²`, square after filtering; ranges may differ, multiply the weight by `encoding.range()`).
- **Clusters and light:** one hierarchy serves all nodes; it is simplified against the light of all of them at once. `DagBuildConfig::light_metres_per_unit` (default 0.5, baker `BakeOptions::light_metres_per_unit`) turns a difference of one in linear RGB into metres of `group.error`. A cut that allows `e` metres shows light at most `e / light_metres_per_unit` off and a light map slid by at most `e · texels_per_metre` texels, measured at the vertices and edge middles of the source. Clusters that meet in a cut show the same light at shared vertices. Sharp shadows by vertex keep triangles: expect 2–3× as many at the same error, and 3–4× the time to build. By hand: `geometry.virtualized_lit(config, &planes)?`.
- Folding levels (`instantiate_with_lods`) changes objects, not node numbers: look light up by the node of the asset (`attach_light` does).

```rust
use vela_bake::{BakeOptions, gltf::import_with_options, light::*}; // --features baked-light, API only
let light = LightInput {
    layers, groups,
    // glTF (node, primitive), zero-based. Planes: one value per accessor element, in source order.
    surfaces: [((node, 0), SourceLight { group: 1, light: SourceSurface::Vertices(planes) })].into(),
};
let opts = BakeOptions { light: Some(light.into()), light_uv: Some(1), ..Default::default() };
let bytes = import_with_options(&glb, None, &opts)?.encode()?;
```

- Light joins **before** the weld; after it, vertex numbers no longer match the source and neighbours with other light are one.
- `light_uv` names the `TEXCOORD` set, kept only by geometries some node lights by map. It must stay in `0..1`; place it with `rect`.
- A wrong length, group or weight fails the bake. Light for a node or primitive outside the baked scene is a `Light` warning.
- V6 is written only with light; other files keep their version and bytes. A build without `asset-light` answers `UnsupportedVersion(6)`.
- Layout after the V5 components: `LightHeader`, `LayerRecord` + name + file name, `GroupRecord`, `SurfaceRecord`, stream records (geometry + bit per stored plane), then planes **layer by layer**: one layer of the whole asset is one byte range. A plane has `LitGeometry::plane()` values. Change it in `light::AssetLight::{read, write}` **and** `ranges::Index::light`.

- Runtime containers: `.ktx2` → `Ktx2::parse(&bytes)?.upload(&device, &queue, budget)?`; `.obj` → `vela::obj::decode_groups(&bytes)?`; caching/async → [streaming.md](streaming.md).

- **Levels by node name (`asset::lod::plan`):** `X_LOD1`, `X.LOD1`, `LOD1/X` fold into `X`, else `X_LOD0`, else the finest rank present; closest common parent first. Parts match by material (then in order if both have as many), and must have the same rotation, size and place within the object; the offset between the named nodes is taken for a layout. `LodInstantiation::plan` lists `folds`, `hidden` (no counterpart: not drawn, the finer mesh stays) and `stray` (rank taken: drawn on its own); `vela-bake` reports the last two and levels drawn with a material of their base. Plain `instantiate` folds nothing.
- **LOD bias convention (`LodInstantiateOptions`):** `lod_bias` and per-tier `bias` divide projected error (`base_err / (global_bias * tier_bias)`), so `bias > 1.0` switches to coarser LODs earlier and `bias < 1.0` holds finer LODs longer. `upload_materials_with_extra` / `combine_resident_with_extra` share canonicalized `SamplerCache` samplers across buckets.
