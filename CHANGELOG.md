# Changelog

## Unreleased

### Rebake

Bake assets again to get these changes, except to mips built while loading. Files
baked before still load and look as they did. Without a size limit, colour maps
without transparency, normal maps and ORM maps without a normal map bake to the
same bytes as before, except with `--profile astc`.

### Changed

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
- `ArticulatedBody` has new fields, to be filled by who builds it as a literal and not with
  `new`: `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors` (empty
  vectors will do), `last_root` (`None`) and `last_epoch` (0). `new` makes 17 allocations for a
  doll of 5 links, not 11; a step makes none, as before.
- A link of an `ArticulatedBody` that a joint turned by hand moves through a triangle goes back
  to the side it came from. If it is meant to be there, set `last_root = None` before the step:
  the way of all links then starts anew. Setting `root_pos` or `root_rot` does that by itself.
- A fast link of an `ArticulatedBody` may be past a triangle for a while before it is back: up
  to 0.4 s at 30 Hz and 0.23 s at 60 Hz in drops at 2 to 30 m/s.
- A floor of triangles that moves takes the way of the links along. The body finds where a
  triangle was by the id of its collider and by its corners, so a triangle that moves farther
  than half its shortest edge in a tick counts as standing still. That holds from the first
  tick a floor moves after standing still, and for triangles in `SpatialWorld::dynamic`. Links
  that did not touch the floor are taken along too if a link of the same body did: of 2000 dolls
  on a floor of triangles 1 m wide that jumps up by 10 or 30 cm in one tick, up to 3 are left
  under it, those that do not touch it with any link in that tick. A floor that moves farther in
  a tick than half the shortest edge of its triangles still goes through the doll: on triangles
  0.25 m wide up to 9 are left after 10 cm, all after 20 cm.

### Fixed

- `ArticulatedBody` without damping flies and bounces the same at any `dt`. At 30 Hz a throw at
  6 m/s fell 10 cm short, and a ball with restitution 1 came back up to 20 % too high. A body
  that spins no longer gains speed in the air. A doll of several links can still gain energy
  when it lands, less than before: with restitution 1 at any rate, with 0.5 and loose joints at
  30 and 60 Hz, with 0.05 and loose joints at 30 Hz. A doll at rest at 30 Hz lies up to 7 mm deeper in the floor.
  `ArticulatedContact` has a new field, `push_bias`; `ArticulatedBody::contact_speed` is new too.
- A fall along a wall or down a steep slope is the same at any `dt` too: only what friction can
  hold a body on counts as support (`articulated::carries`). Along a smooth wall a body fell
  16 cm too far in the first second at 30 Hz. In a ditch without any friction a body at rest
  now trembles by up to 1 cm at 30 Hz and 3 mm at 60 Hz, before 2 mm and 1 mm.
- `ArticulatedConfig::angular_damping` is a rate in 1/s, the same for a link of any size. The
  torque took the mass in place of the moment of inertia: the old default of 0.08 slowed the
  spin of balls of 0.5, 0.15 and 0.05 m by 0.8, 8.9 and 80 per second, and one of 0.03 m sped
  up from 0.1 to 35 rad/s within a second. The default is now 8, close to what a doll of human
  size had. Replace a value `c` of your own by `c * mass / inertia` about the axis of the spin,
  `2.5 * c / radius²` for a ball. With the default a large body spins less than before: set 0.8
  for the ball of 0.5 m. The default hides that a doll with loose joints gains energy at 30 Hz,
  it does not cure it. `linear_damping` acts at the centre of mass of a link.
- Joints of light links swing at the right period: a spherical joint with a link of 20 g took
  0.89 s in place of 0.35. `SpatialMat::point_inverse_mass_3x3` answers for light links too.
- A light link between heavy ones keeps its own inertia on a spherical joint, where rounding of
  the heavy ones used to drown it: of 40 000 chains with links of 1 g to 100 kg, 32 218 had a
  joint acceleration off by more than 10 %, now none. On `Revolute` joints with parallel axes
  5046 are left of 12 192: a link about a million times easier to turn than its neighbours
  turns too slowly.
- `SpatialInertia::capsule_y` is right for a radius of a millimetre and less.
- Textures of a glTF with `MIRRORED_REPEAT` or `CLAMP_TO_EDGE` repeated without a word. The
  bake keeps the mode as `PbrMaterial::wrap`, one for all maps of a material, and warns of
  maps that ask for another one than the first. Bake such files again.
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
- Links of an `ArticulatedBody` no longer fall through a floor of triangles. The side of a
  triangle was taken from where the link stood, so one that ended a tick past it was pushed on
  through, and a fast one jumped over it. A body now keeps where its links were a tick ago, and
  they go back to the side they came from. Of 4000 dolls without motors dropped from 1 to 3 m at
  30 Hz, 987 fell through, now none. Of 200 dolls lying on a floor that rises at 1 m/s at 60 Hz,
  137 did, now none; at 4 m/s all are still left under it. A step of 32 dolls costs more: on a
  mesh of 17 000 triangles 1.5-1.7 % for dolls of capsules and 2.9-3.4 % for dolls of boxes, in
  the air 1.3-2 %, lying on a box 0-0.3 % and 0.2-0.7 %. If the world is rebuilt every tick, on
  the mesh it is 3.7 % and 5.3 %. To know the floor before it moves costs dolls of boxes on the
  mesh 0.5 % more.
- A capsule that lies on a floor no longer sinks into it and rocks. It touched the floor with
  one point, the deepest, so one end fell while the other was pushed up. At 30 Hz the centre of
  a capsule of radius 5 cm and half length 25 cm went 8 cm under the floor and moved at up to
  0.4 m/s; now it lies still at 4.8 cm, on a box and on triangles. A link that lies flat on a
  `Triangle`, `Box` or `OrientedBox` is held at both ends (`OrientedCapsule::resting_ends`), a
  boxy link too, for against the world it is a capsule. A capsule with restitution 1 that lands
  flat now keeps 99 % of its energy; at 30 and 60 Hz it had 120-140 %. In
  `ArticulatedBody::contacts` a link may have two points on one face, and the `depth` of one
  that gets to the floor within the tick is negative. A doll with loose joints gains 20 % and
  25 % less energy than before when it lands at 30 Hz with restitution 0.5 and 0.05, but 2 %
  more with 1, and up to 7 % more at 60 Hz. A doll with motors gains twice as much with
  restitution 1 at 30 Hz, 12.5 J/kg in place of 6.2 on average, and none with 0.5. A step of 32
  dolls that lie on a box takes 10 % more, for they have a third more points there; on a mesh of
  triangles 2 m wide 4.3-4.5 % more, 0.25 m wide 0-2.3 %, in the air the same.
- Ragdolls ride on a floor that moves, be it a `Triangle`, a `Box` or an `OrientedBox`, in
  `SpatialWorld::colliders` or `dynamic`: contacts know its speed
  (`ArticulatedContact::floor_velocity`). They held a body against the ground at rest. On a lift
  that went down at 2 m/s it hopped by 4 to 30 cm, on one that went up it stood up to 34 cm deep
  in the floor, and a platform that went sideways slid away under it. Now a body lies still at
  4.8 cm on a lift at 0.5 and 2 m/s, at 30 to 240 Hz. On a platform that sets off at 1 m/s it
  slips 9 to 12 cm and then goes along. It bounces off a lift as off the ground. The ground
  beside a lift stands: a body that hops off onto it does not get the speed of the lift.
  - When a lift that goes up stops at once, the body flies on: 1 cm at 0.5 m/s, 20 cm at 2 m/s.
  - A floor that jumps for one tick lifts the body and gives it no speed, however far it jumps.
    One that moves on in the next tick travels: a jump of 10 cm in each of two ticks at 60 Hz
    throws the body 1.9 m high.
  - A step of 32 dolls that lie on a floor takes -0.5 to 1 % more. Where the world is rebuilt every
    tick, or `dynamic` is not empty, a body that falls takes 2-3 % more over triangles 2 m wide
    and 8-9 % over 0.25 m. A body takes 19 to 24 KB more.
- New in `articulated`: `Ride`, `LinkTouch`, `floor_corners`, `shifted`, `remember`, `note_near`,
  `look_ahead`, `is_fast`, `LinkWay::ending`, `FloorMove::{before, share, restless, back,
  followed, stride, ride, seen}` and the constants `FAST`, `RISE`, `AHEAD` and `NEAR`.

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
