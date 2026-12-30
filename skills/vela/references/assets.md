# Bake & Load Assets (`.vela`, `.vanim`, `.vaud`, `.ktx2`, `.obj`)

Features: `asset`, `asset-compress` (compact geometry decoder), `asset-volume` (optional `.vela` `VOLUME` stream), `asset-scene` (V4), `asset-light` (V6 data), `baked-light` (V6 rendering), `texture-buckets`, `texture-buckets-4`, `profile-{bc,astc,etc2,plain}`, `obj`, `ktx2`, `zstd`, `asset-cache`, `async-asset`. `vela-bake` opt-in features: `scene`, `animation`, `volume` (offline conforming tetrahedralizer: `build_paired_shell_volume`, `build_closed_mesh_volume`), `audio` (WAV/QOA only), `vorbis`, `opus`, `flac`, `baked-light`, `basis`, `texture-buckets`, `texture-buckets-4`, `profile-{astc,etc2}`.

## Contents

- [Invariants & glTF Fidelity](#invariants--gltf-fidelity)
- [Bake & Load](#bake--load)
- [Baked Light (`asset-light`, V6)](#baked-light-asset-light-v6)
- [LOD Folding & Containers](#lod-folding--containers)

## Invariants & glTF Fidelity

- **Pure-Rust `vela-bake`:** reads glTF/GLB, OBJ, PNG, HDR, KTX2, and WAV/QOA (`audio`), plus Vorbis/Opus/FLAC when those separate Cargo features (`vorbis`, `opus`, `flac`) are enabled. No external DCC CLI or Python.
- **Automatic conversions (do not apply twice):**
  - Normals: `vela-bake` flips glTF green (`-dP/dv` → Vela `+dP/dv`) before mip filtering.
  - Lights (`scene` feature): glTF `KHR_lights_punctual` point/spot candela × `4π` → V4 `Component.value`; `Component::attach` divides by `4π` back to `PointLight`/`SpotLight`.
  - `WORLD` component spawns `HemisphereLight` (visible hemispheres sum — check `asset.components` before adding fill).
- **`KHR_texture_transform` & single UV stream:** the extension's `texCoord` overrides each map's fallback set and is baked into UVs (do not apply again). Each primitive keeps one UV stream; the first map in order `base, emissive, metallic-roughness, normal, occlusion` (`MaterialMaps`; black-factor emissive goes last) picks the set and transform. Maps with a different set or transform are dropped with a `Material` warning (roughness/metallic take map mean, emissive becomes `0`, normal scale and occlusion strength `1`); remap before export or pass `--strict` to fail.
- **glTF import & V4/V5 baking (`vela-bake`, Cargo features `scene`, `texture-buckets-4`):**
  - Imports `CAMERA` + `KHR_lights_punctual` (`SUN`/`POINT`/`SPOT` with `light.range()`) and `AREA`/`WORLD`/`VIEW_COLOR` via `VELA_scene` glTF extras or `--scene-sidecar FILE.json` (strict key/enum validation; accepts `snake_case` and `PascalCase` `ViewTransform`/`ViewLook`, `extra_point_lights`, `area_lights`, `cast_shadow`, `light_shadows`, `active_camera`).
  - Deduplicates images by content hash, folds normal variance into ORM mips (`--toksvig`), and supports `--dag` / `--dag-quality` (offline `ClusterDag` in `.vela` V5; CPU-only `dag-uv` keeps V5 UVs without a renderer), `--compress-bc1` (4 bpp BC1 with opaque/alpha splitting + `bc1_blocked_by` in `--report`), `--compress-geometry` (opt-in SIMD 4-byte shuffle + raw DEFLATE per mesh; requires `asset-compress` in `vela-engine`, checks decoded size before allocation via `Asset::read_with_limit`, reports `geometry_packed_bytes` / `geometry_decoded_bytes` in `--report` and `Bake::write_with_stats`), `--max-texture-size`/`--max-{base,normal,orm,emissive}`, `--effort`, `--light-units compat|photometric`, `--fold-constants`, `--preserve-orm-height`, `--strip-tangents`, `--linear`, `--slot`.
  - `.vela` stores `COLOR_0` independently of renderer features. Enable `vertex-colors` for `gpu::Renderer::new`, `with_gpu_scene` and `with_textures[_and_scene]`. They multiply base RGB by linear vertex RGB. GPU storage uses sRGB8 + linear A8, 4 bytes per vertex slot. Opaque output ignores alpha.
  - Opaque hooks, forward AO, shadow caching and texture UV phases work with vertex colors. Equal-depth overlays can still bind `renderer.group` and draw from `renderer.scene_gpu`. An overlay using `gpu::SHADER` shades without vertex tint. Use `renderer.bind_colors(pass)` only for the built-in opaque pass (Greater depth).
  - `LightingPipeline` uses the same RGB multiplier for opaque whole meshes and flat clusters in direct and HDR rendering. With `advanced-lighting`, the prepass folds it into the existing map factors. HDR without material maps uses a separate RGBA16F target (8 bytes/pixel) on the first colored frame.
  - Scenes without vertex colors keep the original shaders and allocate no tint resources. Color pipelines load on first use and survive culling and buffer growth. `ClusterDag` uses white and warns once per process.
  - Forward PBR (`Renderer::with_materials` or `attach_materials`) multiplies OPAQUE and MASK base RGB before computing diffuse and specular terms. The built-in sun transmittance projector and instance UV phases support tint. An installed `ForwardPbrShader` supplies its own WGSL without the color input and varying, so its surface hook receives the original base.
  - Active baked lighting reserves group 3 and disables vertex tint for the frame. Blending, software and custom forward shaders receive no automatic tint. Vertex alpha is ignored throughout. MASK still clips by material and texture alpha in color, prepass and shadows.
  - Omit `texture-buckets*` when baking for WebGPU's default 16-texture limit.
- **Welding & geometry sharing:** vertices are welded (indices differ from source; triangle order and picking IDs match); primitives sharing accessors, mode, and UV mapping share one geometry (`geometries.len()` can be less than primitive count). `ResourceCache` distinguishes flat and virtual bakes of identical indexed data.
- **Compressed & quantized glTF (`meshopt`, default):** reads `KHR_meshopt_compression`, `EXT_meshopt_compression`, and `KHR_mesh_quantization` up to `BakeOptions::max_decompressed_size` (2 GiB). In custom importers call `gltf::document`, then read positions/UVs with `gltf::quantized::vectors::<N>` and normals/tangents with `directions::<N>` (scale lives in the node or `KHR_texture_transform`, not vertices). `KHR_animation_pointer`, `KHR_xmp_json_ld`, and unsupported `*_materials_*` in `extensionsRequired` are warnings, any other unsupported required one an error. `gltf::document*` do not report them: call `gltf::unsupported_extensions(&doc)`; `document_with_warnings` adds only left-out animation channels.
- **KTX2 & Basis sources (`ktx2` default; `basis` opt-in):** `--slot` / `Bake::set_slot_{map,texture}` and standalone textures accept RGBA8 KTX2 and (with `basis`) ETC1S, UASTC, UASTC HDR 4×4/6×6; nothing transcodes at runtime. Prefer source images over Basis intermediates (avoids quality loss). Pass `--role normal` for normal maps; sRGB and role must agree. `KHR_texture_basisu` inside glTF is not read. Dev builds outside this workspace need `[profile.dev.package.basisu] overflow-checks = false` so 6×6 HDR lightmaps do not trip overflow checks.
- **Texture profiles (`vela_texture::roles`):** `TextureProfile::{Bc, Astc, Etc2, Plain}` × `TextureRole::{Color, Data, Normal, Light}` → `format(role)` and `file_name` (e.g. `hall.bc.ktx2`). Pick before download with `TextureProfile::choose(device.features(), &roles, &baked)` (`Plain` = RGBA8/RGB9E5, 4× memory, runs everywhere).
  - Light encoding: BC6H and RGB9E5 are linear; ASTC stores `light = range * texel²` (square after filtering) with `Ktx2::light_range()` at runtime and `vela_bake::ktx2::NativeTexture::encoding()` when baking. `--light-range` defaults to brightest texel (99.99th percentile is more accurate; 99th clips lights).
- **Cameras & warnings:** perspective cameras only (ortho emits a warning); missing `zfar` uses `BakeOptions::open_far` (`2e6`). `active_camera` and `light_shadows` accept node or camera/light names. Nothing is dropped silently: `Bake::warnings` (`Warning { kind, place, detail }`) prints `warning: ...` and populates `--report`; `--strict` / `BakeOptions::strict` turns warnings into errors (`.vanim`: `animation::import_with_warnings`). Over 256 maps in one array warn (a device may refuse the whole array), over 2048 fail; for a `Bake` that you fill yourself call `bake.layer_warnings()`.
- **glTF texture filters:** `.vela` stores none. `magFilter` `NEAREST` adds one `Material` warning per material; `minFilter` is ignored without a warning. For pixel art call `table.set_sampler(&device, SamplerConfig { mag_filter: wgpu::FilterMode::Nearest, ..Default::default() })` (applies to every map of the table, disables anisotropy).
- **Inspect without Python parsers:** use `vela-bake ... --report out.json` + `jq`, or `Asset::read(&bytes)?` in Rust. Match bake profile to app feature (`profile-{bc,astc,etc2,plain}`).
- **Streaming budget note:** `ResidencyManager::prepare_view` charges DAG hierarchy, feedback, residency, and pinned cut for GPU-only clustered batches (CPU/mixed batches also charge indexed data); retry `Ok(false)` next frame, raise budget on `BufferTooLarge`.

## Bake & Load

- Enable `volume` alone for `vela_bake::volume`. Pass mesh vertex indices to `build_paired_shell_volume(&mesh, &outer_tris, &inner_of_outer, options)?`. Supply a mapping slot for every vertex and a valid partner for every outer index used.
  Side triangles determine diagonals after position quantization. Conflicting or cyclic choices return `Err`. Preserve the same diagonal on both sides of each shared quad.

```sh
# audio = WAV/QOA only; add vorbis,opus,flac as needed; omit texture-buckets* for WebGPU 16-texture builds
cargo install vela-bake --features scene,texture-buckets-4,animation,audio,vorbis,opus,flac,baked-light
vela-bake scene.glb scene.vela --environment sky.hdr --max-orm 2048 --dag --report scene.json
vela-bake light.hdr hall.bc.ktx2 --profile bc                 # astc|etc2|plain, --light-range 8, --zstd
vela-bake wall.ktx2 wall.astc.ktx2 --profile astc --role color # requires basis; color|data|normal|light, --flip-y
vela-bake actor.glb actor.vanim
vela-bake clip.wav clip.vaud --audio-codec i16 --audio-channels auto --audio-rate 48000 # or qoa; dirs batch-convert
```

```rust
// AssetData { materials: Vec<Surface>, geometries: Vec<Geometry>, nodes: Vec<(Node, N)>,
//   #[cfg(asset-scene)] components: Vec<Component>, images, #[cfg(asset-light)] light: AssetLight, diffuse }
// vela::asset::components: Component::kind is a ComponentKind newtype:
//   use c.kind_code(), c.flags(), c.is_active(), c.cast_shadow() (`c.kind == CAMERA` will not compile!).
//   SUN=1..VIEW_COLOR=7, FLAG_CAST_SHADOW/ACTIVE/NO_SHADOW; active camera: `asset.active_camera_node()` or
//   `asset.components.iter().find(|c| c.kind_code() == CAMERA && c.is_active())`.
// ColorManagement { view_transform: ViewTransform, look: ViewLook, exposure: f32, gamma: f32 }
use vela::{asset::{Asset, MaterialUploadOptions}, prelude::*};

let bytes = std::fs::read("scene.vela")?;
let asset = Asset::read(&bytes)?;
let ids = asset.instantiate(&mut scene)?; // static_caster=true; instantiate_dynamic for movable props
// LOD folding: instantiate_with_lods / instantiate_with_lod_options (LodTierThreshold::{Absolute, RelativeToRadius}, bias, tier_biases)
scene.update_world();
if !asset.materials.is_empty() {
    pipe.set_materials(asset.upload_materials_with_options(&device, &queue, MaterialUploadOptions::default())?)?;
    // Multi-asset: upload_materials_with_cache(..., &mut SamplerCache), or upload_materials_with_extra
}
asset.upload_environment(&mut pipe.renderer, &queue)?; // ibl
if let Some(cm) = asset.color_management() { cm.apply(&mut post.settings); } // asset-scene + post
```

## Baked Light (`asset-light`, V6)

`asset.light: vela::asset::light::AssetLight { layers, groups, surfaces, streams }` (1-based refs; `0` = absent). `asset-light` carries data; `baked-light` draws it (`asset.attach_light`, `pipe.baked.load_map`).

- **Layer & group:** linear exitance `≥ 0` (no `π`), combined as `Σ weight · layer` across ≤ `MAX_ACTIVE_LAYERS = 4` slots per `LightGroup` from ≤ `MAX_LAYERS = 256` layers. Bake switchable lights as deltas. `LightContent::{SUN, SKY, LOCAL}` defines what live diffuse light a layer replaces; `group.replaced(&layers)?` counts weight-0 layers and fails if two active layers conflict (re-call after weight changes).
- **Surface & stream:** `BakedSurface::Vertices { stream }` or `Maps { rect, texels_per_metre }` (UV = `rect.xy + light_uv * rect.zw`; `Geometry::light_uvs()` is `unorm16×2`). Streams store RGB9E5 per vertex (`pack_rgb9e5`/`unpack_rgb9e5`, error ≤ `max(rgb)/510`); with a DAG, cluster `c` starts at `vertices().len() + dag.light_start(c)`. Nodes share meshes rather than cloning for different light.
- **Maps & clusters:** `LightMap { file, size, encoding }` — all `Linear` or all `SquareRoot { range }` (`range * texel²`; multiply weight by `encoding.range()`). `DagBuildConfig::light_metres_per_unit` (default `0.5`, `BakeOptions::light_metres_per_unit`) controls cluster fidelity along light gradients (`0` = geometry only); manual build: `geometry.virtualized_lit(config, &planes)?`. Folding LODs preserves asset node indices (`attach_light` looks up by asset node).

```rust
use vela_bake::{BakeOptions, gltf::import_with_options, light::*}; // baker feature `baked-light`, Rust API only
let light = LightInput {
    layers, groups,
    // glTF (node, primitive), 0-based; planes = 1 value per accessor element in source order:
    surfaces: [((node, 0), SourceLight { group: 1, light: SourceSurface::Vertices(planes) })].into(),
};
let opts = BakeOptions { light: Some(light.into()), light_uv: Some(1), ..Default::default() };
let bytes = import_with_options(&glb, None, &opts)?.encode()?;
```

- Light joins **before** welding (neighbors with differing light split cleanly). `light_uv` names the `TEXCOORD` set (must stay in `0..1`, placed via `rect`). Wrong length/group/weight fails the bake; light for a missing node/primitive emits a `Light` warning. V6 is written only when light is present (builds without `asset-light` return `UnsupportedVersion(6)`).

## LOD Folding & Containers

- **Runtime containers:** `.ktx2` → `Ktx2::parse(&bytes)?.upload(&device, &queue, budget)?`; `.obj` → `vela::obj::decode_groups(&bytes)?`.
- **Levels by node name (`asset::lod::plan`):** `X_LOD1`, `X.LOD1`, `LOD1/X` fold into `X`, else `X_LOD0`, else finest rank present (closest common parent first). Parts match by material (or order on equal count) with matching rotation, size, and local offset. `LodInstantiation::plan` reports `folds`, `hidden` (unmatched carrier), and `stray` (duplicate rank). Plain `instantiate` folds nothing.
- **LOD bias (`LodInstantiateOptions`):** `bias` and per-tier `tier_biases` divide projected error (`base_err / (bias * tier_bias)`), so `> 1.0` switches coarser earlier and `< 1.0` holds finer longer. `upload_materials_with_extra` / `combine_resident_with_extra` share `SamplerCache` samplers across buckets.

- **Strict LOD instantiation (`asset`):** `AssetData::instantiate_with_lod_options_strict(&mut scene, opts)` (or `LodInstantiateOptions::strict_error = true`) validates thresholds, biases, and per-base rank-ordered monotonicity **before** mutating `scene`, returning structured `LodInstantiateError::Attach(LodAttachError { node, mesh, tier, cause: LodAttachCause })`.
