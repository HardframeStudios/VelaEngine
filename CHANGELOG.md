# Changelog

## Unreleased

### Rebake

Bake assets again to get these changes, except to mips built while loading. Files
baked before still load and look as they did. Without a size limit, colour maps
without transparency, normal maps and ORM maps without a normal map bake to the
same bytes as before, except with `--profile astc`.

### Changed

- `cargo run -p vela-benchmark -- --save` runs all native examples and `vela-bake` in
  release with all features. Omit `--save` to run without recording. The supplemental
  report separates launch-to-exit times from frame timings. On Linux with one Radeon,
  `vela-compare` reports GPU load before each comparison.
- Shadows draw solid casters without a fragment shader, and only masked materials and what
  fades between levels of detail with the one that can discard: Apple GPUs then skip hidden
  pixels. `LightingSettings::split_shadow_cutouts = false` draws as before.
- `LightingSettings::split_cutouts`, off by default, does the same for the prepass. On an Apple
  GPU a few pixels then differ from the exact picture and may flicker.
- In a browser the first frame waits for the shaders of cutouts alone, where there are any, and
  the others come while it runs (`LightingPipeline::splits_cutouts`, `splits_shadow_cutouts`).
  Pipelines come in pairs: `prepass_pipeline.solid` and `.cutout`, `shadow_virtual` and
  `shadow_virtual_masked`.
- `SurfaceDetail` has a variant with a field, so `as u8` is now `code()`.
- `asset::Surface::double_sided` is a `u16`: the upper half of its word is now `wrap`. Files
  baked before read as they did. An older engine refuses a file with a mirrored or clamped
  material. In `material_maps.glsl` the `*_sample` functions take the mode after the layer,
  and `layers.z` and `layers.w` carry it: read them with `mat_orm` and `mat_emissive`.
- `scene_pipeline`, `create_prepass_pipeline`, `shadow_depth_pipeline` and the other functions
  that make a pipeline with `material_maps.glsl` take the options of its fragment stage. Pass
  `WRAP_PIPELINE_OPTIONS` if the table mirrors or clamps, else `FAST_PIPELINE_OPTIONS`.
- An undamped ball in an `ArticulatedBody` follows a ballistic arc. At 30 Hz a throw at
  6 m/s fell 10 cm short and a ball with restitution 1 came back 20 % too high. A fall along
  a smooth wall was 16 cm too long after a second: midpoint gravity integration scales by the
  share of gravity impulse not cancelled by external post-gravity contacts, so free fall,
  smooth walls and elastic bounces stay exact while smooth slopes, floor edges and
  frictionless ditches do not lift zero-restitution links.
  - Free joints used to speed each other up in flight. As the pose changes, the solver now
    carries the momentum and energy of the body into the new pose. `max_angular_speed`
    limits how far a joint turns in one step. The joint can keep a higher speed. For spherical
    capsule links, axial spin and transverse swing are clamped separately so rapid spin about
    the link axis does not stall swing out of a floor, and passive separating overlaps correct
    link pose without lifting the centre of mass.
  - A flat capsule or box link rests on both outermost ends per plane (`OrientedCapsule::resting_ends`,
    `add_resting`), counting ends whose motion under gravity reaches the plane within `dt`.
    At 30 Hz a resting capsule on a box or tiled floor drifts under 0.4 mm over 2 s instead
    of rocking 65–72 mm; sliding over 0.1 m and 1 m box or triangle tiles keeps full speed
    with 0 mm hop. With one point a capsule dropped flat from 1.8 m rebounded to 1.22 m at
    240 Hz and spun; it now reaches 1.8 m.
  - Contacts share the work stored in compression. Prescribing a rebound speed at each
    point could let friction add energy through the joints. With friction 0.65, no damping
    and restitution 0.05, 0.5 or 1, none of 300 drops gained over 1 % at 30, 60 or 240 Hz.
    Even at restitution 1 a doll can lose more energy to friction at higher step rates.
    Overlap recovery can still lift a fast spinning body, particularly without friction.
  - A chain swinging freely on a `fixed_base` samples gravity at both ends of a step
    and turns at the joint rates predicted halfway through it. A single pendulum keeps
    its previous step. Hitting the turn limit can still cause energy drift.
  - `ArticulatedConfig::angular_damping` is renamed to `angular_damping_rate` (rate in 1/s)
    so old code referencing the previous unit fails to compile instead of silently changing
    damping strength:

    | Field | Default | Meaning / migration |
    | --- | ---: | --- |
    | Old `angular_damping` | `0.08` | Removed (old code does not compile); scaled by link mass |
    | New `angular_damping_rate` | `8.0` | Decay rate in 1/s; to match old `c`, use `c * mass / inertia` (`2.5 * c / radius²` for a sphere) |

    Linear damping acts at each link's centre of mass. Small joint inertias are now judged
    relative to their scale, so light links can swing at the right period.
  - `ArticulatedContact` gains `push_bias`. Its `restitution_bias` gives the separation
    speed before support or the approach allowed across a gap. Use
    `ArticulatedBody::contact_speed` for the current normal speed. `TouchedSurface::contact`
    is `Option<usize>`; `ArticulatedBody::prune_unsupported_resting` and `Link::velocity_at`
    are new. When building a `Link` as a literal, add `axes` and `hold`. For
    `ArticulatedBody`, add two work vectors, `coasting` and `stops`. The constructors
    initialise these fields.
- ASTC blocks without alpha have eight weight steps and full endpoint precision in place
  of four steps. Opaque textures of `--profile astc` come out closer to the source: 5.6 dB
  for colour and 6.8 dB for ORM over the 1024x1024 maps measured, at 6 times the encoding
  time (80 ms a map on one core).
- `LightingPipeline::prepare` returns `RenderError` instead of `BufferTooLarge`.
- `gpu::device_descriptor` asks for every binding that the passes of the enabled Cargo
  features need (`gpu::required_resources`), even when the adapter offers fewer. The
  device request then fails and names the limit; before, a pipeline failed later. On a
  device with the 16 sampled textures WebGPU guarantees this refuses
  `texture-buckets-4`. `texture-buckets` with `ibl` now fits, and so does everything
  else together without `texture-buckets`.
- `spot-cookies` work in a browser: Chrome refused the lighting shader and the frame stayed
  black. The mip level of a cookie follows from the plane of the surface, so it is right at
  the edges of objects and at a reduced resolution, where it was too coarse.
  `eval_clustered_local_lights` in GLSL takes the geometric normal after the shading normal.
- Transparent surfaces of `LightingPipeline` have a group 0 without the ambient occlusion
  and contact shadows of what is behind them, which they never read. Draw with
  `LitRenderer::blend_pipeline` after binding `prepare_blend()` in place of `lit_bg`.
  `passes::blend_contract` replaces `blend_ssr_contract` and exists without `ssr` too.
- The shadow maps of the sun are one array: layers `0..4` are drawn every frame, layers
  `4..8` hold the static cache. `ShadowTargets` has `texture` and `array_view` in place
  of the `active_*` and `static_*` pairs, `LitBindInputs` has no `static_shadow_array`.
  In `lit_group0.glsl` bindings 9 and 17 are gone and binding 16 is `shadow_blockers`:
  build your own shaders of group 0 again.
- In a browser `LightingPipeline::new` no longer compiles every pipeline before the
  first frame. Wait for `frame_pipelines(&scene).compile()` before it and spawn
  `pipelines().compile_each()` behind it; what is left out is built at its first use,
  and the picture stops for it. Native programs still build all of them in `new`.
- Pipeline fields of `LitRenderer`, `GpuClusterCuller`, `DagCullPipelines`,
  `Occlusion`, `DepthPyramid`, `VolumetricGpuState` and `VisResolveState` are
  `LazyPipeline` handles that dereference to the `wgpu` pipeline, and
  `filtered_pipeline` is no `Option` any more. `VisResolveState::with_pipeline` is
  gone, and `draw_shadow_stream` takes the handles.
- Links of an `ArticulatedBody` no longer fall through a floor of triangles. The side of a
  triangle was taken from where the link stood, so one that ended a tick past it was pushed on
  through, and a fast one jumped over it. A body now keeps where its links were a tick ago, and
  they go back to the side they came from. Of dolls without motors dropped at 30 Hz, 62 % fell
  through, now none.
  - Moving triangles and boxes carry a ragdoll. Bounce, grip and support now use the floor
    velocity at each contact. A single upward jump moves the links out of the floor without
    launching them at the speed of the jump. At 30, 60 and 240 Hz all 100 drops in each run
    ended above the floor, both on a lift rising at 1.5 m/s and after a 10 cm jump, with
    motors on or off. A fast start can still put a link below the surface briefly.
  - Keep collider ids and triangle corner order stable across ticks. Motion is usually tracked
    within half the shortest edge. A lift moving straight across its plane can travel farther
    when all three corners match, even on a fine horizontal mesh rebuilt in a different order.
  - A fast link may be past a triangle for a while before it is back: up to 0.4 s at 30 Hz and
    0.23 s at 60 Hz in drops at 2 to 30 m/s.
  - A link that a joint turned by hand moves through a triangle goes back to the side it came
    from. If it is meant to be there, set `last_root = None` before the step: the way of all
    links then starts anew. Setting `root_pos` or `root_rot` does that by itself.
  - New fields, to be filled by who builds the body as a literal and not with `new`:
    `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors`,
    `floor_moves`, `last_floor_moves` (empty vectors will do), `looked` (false), `last_root`
    (`None`) and `last_epoch` (0). Set `ArticulatedContact::floor_velocity` to `Vec3::ZERO`
    for a stationary floor or self-contact. `ArticulatedBody::new` also allocates the
    two buffers for joint motion. A steady-state step reuses all these buffers.
- The same goes for the post chain, glass, water, liquid, decals, crawlers, clouds,
  particles, HUD, debug lines, skinning and sparse instance updates. In a browser their
  constructors build no pipeline; `LightingPipeline::frame_pipelines` includes the post
  chain, glass and clouds that the scene and settings ask for. It leaves out what the
  scene has not: a sun, lamps, clusters, cluster trees, and with `BakedLight` the
  pipelines of live light. `gpu::FrameNeeds` has fields for them, and
  `GpuClusterCuller::add_cull_pipelines` takes it. Without `csm`, `clustered-lights`,
  `height-fog` or `volumetric-fog` the lit shaders leave their code out: 68 KB of WGSL
  instead of 154 KB for the resolve of baked light. `LitGroup0Flags` has a field for
  each, and `defines()` returns 20 pairs. Wait for
  `Hud::pipelines()`, `DebugDraw::pipelines()` and `particles::gpu::Pipeline::pipelines()` yourself.
  `gpu::Renderer` still builds its own in `new`.
- `optics::gpu::Renderer` keeps its pipelines in `pipelines`, and so does `CloudRenderer`.
  Custom tone mapping and display transforms of the post chain are `LazyRender`.
- `--max-texture-size` averages colour in linear light. Capped textures are no
  longer darker than the original: a black and white checker becomes 188, not 128.
- Base maps of `BLEND` materials weight colour by alpha, and so do those of `MASK`
  materials when capped. The dark fringe around soft edges in the distance is
  gone. The colour of `OPAQUE` materials ignores alpha, as glTF asks.
- Cut-out textures keep their coverage in the distance as closely as each mip
  allows, also when a texture is stretched to share an array with a larger one.
  Dense foliage no longer closes into solid cards; sparse foliage still does not
  vanish. Low cutoffs change the most. Texels of equal alpha stay or go together,
  so a mip where all of them are equal, such as that of a fine checker, stays solid.
- Roughness picks up normal map detail when the ORM map is smaller than the normal
  map, and detail that `--max-texture-size` removed. Such surfaces get rougher and
  sparkle less.
- Mips built while loading (`OwnedExtraLayer::from_rgba8`,
  `generate_mips_rgba8`) change without a rebake: normals stay unit length, so
  bumps no longer flatten with distance, and `generate_mips_rgba8(.., srgb: true)`
  weights colour by alpha.
- Roughness takes over twice as much of the variance of the normals it averages.
  Bumpy surfaces look rougher in the distance, and their highlights are no longer
  about twice too bright. This is an approximation for small bumps, which leaves
  highlights about 20 % too bright. `--toksvig 0.5` gives the old strength.

- glTF cameras without `zfar` see 2000 km, not 1000 times their near
  distance. Set `BakeOptions::open_far` to choose another one.

- `vela_devtools::Hub::send`, `Stream::next_frame` and `Hub::comic` of future frames
  answer with an error in a browser, which cannot wait for its host, instead of
  panicking. `Hub::await_fresh` and the HTTP server (`vela_devtools::web`) are not
  built there.
- Bindings 18 and 19 of the lighting group are an array of cubes and an array of 16 records.
  A shader of the application that read them samples `textureCubeArray` and `probes[id]`.
  `gpu_ibl::Environment` has `layout`, `places` and `installed` for its places;
  `Environment::none(&device)` is the empty one.

### Fixed

- Textures of a glTF with `MIRRORED_REPEAT` or `CLAMP_TO_EDGE` repeated without a word. The
  bake keeps the mode as `PbrMaterial::wrap`, one for all maps of a material, and warns of
  maps that ask for another one than the first. Bake such files again.
- The seams of a flat floor of triangles or boxes (axis-aligned, oriented, or mixed) no longer
  push the links of an `ArticulatedBody`. The neighbour of the face under a link pushed it aside
  from their common edge: on cells of up to 0.25 m a capsule laid down at rest moved by up to
  33 mm in two seconds, and a smooth link at 2 m/s lost up to 1.0 m/s at 60 Hz and most of its
  speed at 30 Hz. `ArticulatedBody::flatten_seams` turns such contacts into contacts with the
  face under the link, leaving real edges, walls and steps untouched.
- Texture coordinates of a glTF in whole numbers, not normalized, keep their values.
- Decals, crawlers and liquid take the diffuse light of an environment from the side it comes
  from, like the surfaces around them. An environment of intensity 0 leaves them dark as well.
- A browser draws again: extracting a view, `Clock`, system profiling and DevTools
  read the clock of `std`, which panics on `wasm32-unknown-unknown`.
- `KHR_texture_transform` rotates textures in the right direction.
- Levels of detail with several materials, or whose base is named `_LOD0`, fold
  into one object in `instantiate_with_lods` instead of being drawn side by side.
- Maps that need a second UV mapping are left out with a warning instead of
  failing the import.
- Node matrices with a zero axis are imported.

### Added

- `vela_bake::map_filter::resize_layer`: a map at any extent by the rules of its mips, for one
  that shares an array with maps of another shape. `cap_layer` keeps the aspect ratio.
- `surface-shader`: a GLSL function of the application changes the colour, roughness, normal
  or emission of a surface in `LightingPipeline` before it is lit, by its place in the world or
  the object, by a mask and by the direction of the eye. `SurfaceDetail::App(id)` picks the
  meshes. Without such a function nothing is compiled, bound or drawn otherwise. Example
  `surface_shader`.
- Several environments in one scene: `LitRenderer::set_environments` takes up to 16 of one
  size and format, and `Mesh::with_environment` picks the one that lights an object and shows
  in it. They share one texture binding. `Environment::write` replaces one in a running scene,
  `AssetData::environment` reads it from a `.vela` file.
- `AlphaMode::Glass`: transparent like `Blend`, but in `LightingPipeline` opacity no longer
  dims what a dielectric reflects. A window of opacity 0.12 with `Blend` shows an eighth of
  the light it mirrors, with `Glass` all of it. `Blend` fades the whole surface, as glTF
  describes it, and importers go on choosing it: set `PbrMaterial::alpha`, or 3 in
  `asset::Surface::alpha` before a bake. The version of `.vela` stays, but an older engine
  refuses a file that holds glass.
- `baked-light`: light maps and light by vertex in `LightingPipeline`, up to four
  weighted layers that change without a new buffer, texture or scene. Virtual geometry
  loads the light with its pages, and transparent surfaces take it too. Example
  `baked_light`.
- `vela-bake` reads glTF files with `EXT_meshopt_compression` (new feature `meshopt`, on
  by default, no dependency) and `KHR_mesh_quantization`, also when the buffer for other
  loaders is a placeholder. `BakeOptions::max_decompressed_size` limits the decoded size.
- `vela_bake::meshopt` decodes version 1 of the vertex codec, what meshoptimizer writes by
  default, version 0 of the index codecs and the filter `COLOR`. glTF files may use
  `KHR_meshopt_compression`.
- `vela-bake` turns KTX2 files into the formats of one profile, as files of their own
  (`vela-bake wall.ktx2 wall.astc.ktx2 --profile astc --role color`) and for material
  slots: RGBA8 (feature `ktx2`, on by default), ETC1S, UASTC and UASTC HDR 4x4 and 6x6
  (feature `basis`). Light maps are also made from `.hdr`.
- `TextureProfile` and `TextureRole` name the format of every kind of map for every kind
  of device; `TextureProfile::choose` picks the file before the download.
- Feature `profile-plain`: `.vela` files with RGBA8 for devices without block compression.
- `vela_texture::write_ktx2` (feature `ktx2-write`).
- Crate `vela-web`: runs an application on a canvas with WebGPU. It opens the device,
  compiles what the first frame needs without blocking the page, follows the size of the
  canvas, loads files by URL and hands every failure to the application. Keys, mouse with
  pointer lock and fingers arrive as events for `Actions`; a lost device is replaced and
  the scene handed to the new one.
  `examples/web` uses it, `cargo run -p vela-web-tests -- serve` shows it.
- `CachedAsset::{upload_materials, upload_environment}` and `SharedImage::image`: an asset
  that owns its bytes uploads its textures at once, like a borrowed `Asset`.
- `vela_time::Instant` (`vela::time::Instant`): `std::time::Instant`, or
  `Performance.now()` in a browser.
- `vela_devtools::Hub::submit` queues a command without waiting for its reply.
- `cargo run -p vela-web-tests` checks a browser build: a lint, tests in Node, one
  frame and the web host in headless Chrome.
- `Bake::warnings` lists what an import left out. `vela-bake` prints it,
  `--report` stores it under `warnings`, and `--strict` turns it into an error.
- `OwnedExtraLayer::from_rgba8_with_alpha` for blended and cut-out layers.
  `from_rgba8` treats the layer as opaque.
- `vela_texture::mips`: the filtering rules shared by the baker and the loader,
  behind the new `mips` feature (`encode-bc` turns it on).
- `vela_bake::maps::{compress_sources, bucket_sources, filter_layer, cap_layer}`
  take the alpha mode of each layer.
