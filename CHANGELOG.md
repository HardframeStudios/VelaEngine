# Changelog

## Unreleased

### ONNX, diagnostics and mobile previews

- `vela-onnx` provides portable inference workers. The optional `npu` feature adds
  scene-driven volumetric lighting. Demo defaults live in `vela-examples`; the
  engine does not pull in ONNX Runtime by default. `cargo npu` and `cargo river`
  run the bundled outdoor models.
- Interactive Garden and Terrain now apply weather presets only after a successful
  first prediction. If a live worker fails, the scene continues with native
  lighting. Paused cameras can refresh transport without animating the weather.
- `--out` works on either side of the NPU subcommand. Discovery and model probes
  now run in time-limited children (`--timeout SECONDS`); invalid CPU provider
  options fail before setup. The three interactive examples accept vendor plugins.
- Hardware monitoring joins the sampler before native GPU drivers unload. Turning
  monitoring off during a frame only requests shutdown; it does not wait for it.
- Benchmark JSON includes the compiled example and engine features. Comparison and
  merging reject different or unknown feature sets. Garden adds `--lod-pixels`
  and `--shadow-trace` for per-frame cascade masks, shadow and GPU timings.
- Android headless examples enable `android-preview` without imposing a window
  backend on other Android engine builds. Android previews prefer FIFO, and
  Large World can stream ASTC 4×4 tiles on devices without BC7.
- GLSL reports ambiguous multidimensional declarations instead of silently
  swapping array extents. Reduced wasm builds avoid unused native SIMD inputs.
- Engine packages no longer include integration tests tied to the example workspace.

### Rebake

Bake assets again to get these changes, except to mips built while loading. Files
baked before still load and look as they did. Without a size limit, colour maps
without transparency, normal maps and ORM maps without a normal map bake to the
same bytes as before, except with `--profile astc`.

### Changed

- `LightGridConfig::max_lights_per_cell` is 1024 instead of 128 and can go up to 4096. Dense
  scenes keep lights they lost, and the grid no longer spends its time picking the brightest.
- The light lists of the grid grow to what the frame asks for, up to
  `LightGridConfig::max_grown_entries`. Cells without room evaluated every light of the scene.
  1920x1080 on an RTX 4060 Ti: 16.0 to 6.1 ms with 1024 lights, 35.2 to 11.5 ms with 2048.
- `cargo run -p vela-benchmark -- --save` runs all native examples and `vela-bake` in
  release with all features. Omit `--save` to run without recording. The supplemental
  report separates launch-to-exit times from frame timings. On Linux with one Radeon,
  `vela-compare` reports GPU load before each comparison.
- Single-sided meshes with clusters or a DAG stay in view of a camera that mirrors, with a
  negative scale or a projection that flips one axis.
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
- A cluster hierarchy whose pages have no room for baked light no longer costs a frame, nor its
  light for good. `LightingPipeline` draws what comes from pages with live light, says why in
  `pipe.baked.pages_full`, and shows the baked light once there is room.
- `asset::Surface::double_sided` is a `u16`: the upper half of its word is now `wrap`. Files
  baked before read as they did. An older engine refuses a file with a mirrored or clamped
  material. In `material_maps.glsl` the `*_sample` functions take the mode after the layer,
  and `layers.z` and `layers.w` carry it: read them with `mat_orm` and `mat_emissive`.
- Single-sided meshes with clusters or a cluster tree are drawn under a mirroring transform,
  and cast a shadow. Their front faces were dropped. `InstanceTable::double_sided` holds 2
  for such a row. A pool takes at most 2^28 clusters and 2^28 cluster triangles, more is
  `BufferTooLarge`.
- `scene_pipeline`, `create_prepass_pipeline`, `shadow_depth_pipeline` and the other functions
  that make a pipeline with `material_maps.glsl` take the options of its fragment stage. Pass
  `WRAP_PIPELINE_OPTIONS` if the table mirrors or clamps, else `FAST_PIPELINE_OPTIONS`.
- `ArticulatedBody` without damping flies and bounces the same at any `dt`. At 30 Hz a throw at
  6 m/s fell 10 cm short, a ball with restitution 1 came back 20 % too high, and a body that
  spun gained speed in the air. A fall along a smooth wall was 16 cm too long after a second:
  midpoint gravity integration now uses the share of gravity impulse not cancelled by external
  non-bouncing contacts, so free fall, smooth walls and elastic bounces stay exact while smooth
  slopes, floor edges and frictionless ditches do not lift zero-restitution links.
  - A doll with loose joints can still gain energy when it lands, at 60 Hz and restitution 0.5
    20 J/kg on average, 470 before.
  - A doll at rest at 30 Hz lies up to 7 mm deeper in the floor.
  - `ArticulatedContact` has a new field, `push_bias`; `ArticulatedBody::contact_speed` is new.
- ASTC blocks without alpha have eight weight steps and full endpoint precision in place
  of four steps. Opaque textures of `--profile astc` come out closer to the source: 5.6 dB
  for colour and 6.8 dB for ORM over the 1024x1024 maps measured, at 6 times the encoding
  time (80 ms a map on one core).
- A view draws more than 524,280 groups of virtual geometry. One more, and the device
  skipped the whole pass without an error: nothing of the virtual geometry was drawn.
- More than 4,194,240 hidden clusters of virtual geometry are drawn in the frame that
  uncovers them. Before, the device skipped the pass that tests them again, and they were
  missing for that frame.
- `LightingPipeline::prepare` returns `RenderError` instead of `BufferTooLarge`.
- A header in `FogVolumeTileCuller::packed_tiles` is `(offset << 9) | count`, before
  `(offset << 16) | count`: a shader of the application that reads the tiles has to follow.
  Local fog of many large volumes no longer ends in a stair of squares above the lower part
  of a large picture.
- `gpu::device_descriptor` asks for every binding that the passes of the enabled Cargo
  features need (`gpu::required_resources`), even when the adapter offers fewer. The
  device request then fails and names the limit; before, a pipeline failed later. On a
  device with the 16 sampled textures WebGPU guarantees this refuses
  `texture-buckets-4`. `texture-buckets` with `ibl` now fits, and so does everything
  else together without `texture-buckets`.
- A GLSL global that shares its name with a member of a later block is an error that names the line,
  if the shader uses it: after `in vec4 x; uniform A { vec4 x; } a;` the compiler takes `x` for
  `a.x`. Rename one of them, or declare the block first.
- `spot-cookies` work in a browser: Chrome refused the lighting shader and the frame stayed
  black. The mip level of a cookie follows from the plane of the surface, so it is right at
  the edges of objects and at a reduced resolution, where it was too coarse.
  `eval_clustered_local_lights` in GLSL takes the geometric normal after the shading normal.
- Transparent surfaces of `LightingPipeline` have a group 0 without the ambient occlusion
  and contact shadows of what is behind them, which they never read. Draw with
  `LitRenderer::blend_pipeline` after binding `prepare_blend()` in place of `lit_bg`.
  `passes::blend_contract` replaces `blend_ssr_contract` and exists without `ssr` too.
- Froxel fog keeps its history under TAA. The jitter of the projection looked like another
  camera, so every frame began anew. Pictures with both change a little.
- The shadow maps of the sun are one array: layers `0..4` are drawn every frame, layers
  `4..8` hold the static cache. `ShadowTargets` has `texture` and `array_view` in place
  of the `active_*` and `static_*` pairs, `LitBindInputs` has no `static_shadow_array`.
  In `lit_group0.glsl` bindings 9 and 17 are gone and binding 16 is `shadow_blockers`:
  build your own shaders of group 0 again.
- In a browser `LightingPipeline::new` no longer compiles every pipeline before the
  first frame. Wait for `frame_pipelines(&scene).compile()` before it and spawn
  `pipelines().compile_each()` behind it; what is left out is built at its first use,
  and the picture stops for it. Native programs still build all of them in `new`.
- GLSL functions declared by prototypes compile in any order of the prototypes.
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
  - A floor of triangles that moves takes the way of the links along, from the first tick and in
    `SpatialWorld::dynamic` too. The body finds where a triangle was by the id of its collider
    and by its corners: one that moves farther than half its shortest edge in a tick counts as
    standing still. On a floor that rises at 1.5 m/s at 60 Hz all dolls ended up under it, now
    2 %; at 4 m/s they still do.
  - A fast link may be past a triangle for a while before it is back: up to 0.4 s at 30 Hz and
    0.23 s at 60 Hz in drops at 2 to 30 m/s.
  - A link that a joint turned by hand moves through a triangle goes back to the side it came
    from. If it is meant to be there, set `last_root = None` before the step: the way of all
    links then starts anew. Setting `root_pos` or `root_rot` does that by itself.
  - New fields, to be filled by who builds the body as a literal and not with `new`:
    `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors` (empty
    vectors will do), `last_root` (`None`) and `last_epoch` (0). `new` makes 17 allocations for
    a doll of 5 links, not 11; a step makes none, as before.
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
- `textureLod` of a shadow sampler with a level other than the constant 0 is an error, and so is
  `textureGrad` with gradients other than constant zeros: WGSL compares depth at level 0 only, and
  the level was dropped.
- `--max-texture-size` averages colour in linear light. Capped textures are no
  longer darker than the original: a black and white checker becomes 188, not 128.
- A call of a GLSL function that has a prototype and no body is an error. It did nothing, without
  a word, if the function returns no value.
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
- GPU particles of `ParticleBlendMode::AlphaLit` fade out in place of turning black.
- Dead GPU particles are not rasterized, and an emitter that is off costs no compute and no draw
  while none of its particles lives (`Particles::all_dead`). `Particles` has a new field, `idle`.
- Roughness takes over twice as much of the variance of the normals it averages.
  Bumpy surfaces look rougher in the distance, and their highlights are no longer
  about twice too bright. This is an approximation for small bumps, which leaves
  highlights about 20 % too bright. `--toksvig 0.5` gives the old strength.

- glTF cameras without `zfar` see 2000 km, not 1000 times their near
  distance. Set `BakeOptions::open_far` to choose another one.

- One mesh above the streaming budget no longer keeps others from loading:
  `ResidencyManager::prepare_geometry`, `prepare_meshes` and `prepare_view` return
  `BufferTooLarge` once everything else is resident, and evict no pages for a mesh that
  cannot fit. `examples/baked.rs` and `examples/large_world.rs` report it once and go on
  drawing.
- `vela_devtools::Hub::send`, `Stream::next_frame` and `Hub::comic` of future frames
  answer with an error in a browser, which cannot wait for its host, instead of
  panicking. `Hub::await_fresh` and the HTTP server (`vela_devtools::web`) are not
  built there.
- Occlusion culling without fog no longer keeps the depth pyramid of the old frame size in
  memory after a resize.
- Bindings 18 and 19 of the lighting group are an array of cubes and an array of 16 records.
  A shader of the application that read them samples `textureCubeArray` and `probes[id]`.
  `gpu_ibl::Environment` has `layout`, `places` and `installed` for its places;
  `Environment::none(&device)` is the empty one.
- TSL writes float literals with the suffix `f`, so literals among themselves are computed with
  32 bits like everything else: `float(16777216.0) + float(1.0) - float(16777216.0)` is 0, not 1.
- `Voice`, `VoiceBudget`, `LitRenderer`, `PrepassKind`, `ForwardPlusPlan` and `ForwardPlusState` have new public
  fields. Code that lists every field of one to build it has to add them.

### Fixed

- The derived Doppler pitch (`AudioScene::doppler_dt`) fell to that of a source at rest when the
  origin shifted, and took a dozen frames to come back. Rounding on one axis no longer hides
  motion on another. A jump of an object in the frame of a shift still makes no sound.
- Walls stopped muffling sounds for some frames after `Scene::rebase_origin` where
  `OcclusionCacheConfig::ray_budget` did not reach every source: what was known of them was dropped.
- A sound clicked when it lost its place in the voice budget or got it back. It now ramps over
  128 frames. If too many fades overlap in a short callback, the mixer finishes the handoff
  within that block instead of cutting a sound off. At most one reserved batch of releases
  carries over. Changing all winners every block costs more than keeping them.
- Liquid beside the camera costs next to nothing. Kernels next to the eye plane covered the screen:
  8000 parcels out of view took 32 ms at 1920x1080 on an RTX 4060 Ti. The picture is the same.
- `Scene::rebase_origin` turned a directional light without `WorldPos`, which stays where it is:
  a sun at (30, 50, 20) by 31 degrees for a shift of 64 m. Its target now shifts only if the light
  does. `Scene::is_anchored` tells that of an object.
- `.vanim` bakes warn of vertex colours, which they leave out, as `.vela` bakes do.
- A browser loads compressed files from another origin. Since 0.1.16 each of them failed with
  `incomplete transfer`, for the browser shows the length of the packed file there but not that
  it is packed. `Progress::total` is missing once more bytes have arrived than that length.
- `SphereCloud::push` after `with_lod` makes room for what LOD enlarges, also for the spheres that
  were there before. Such a cloud vanished at the edge of the picture while it was still in view,
  and so did one pushed far from the origin. Small shells no longer promote the pinned prefix
  early because of a rounded-up LOD multiplier, and a cloud without pinned spheres no longer gets
  a larger radius, and with it more detail, than its spheres need. `clouds` also builds without
  GPU features.
- DevTools picking follows changes to a sphere cloud's data even when the same objects stay visible.
- Transparent materials show what is behind them in Forward+. It drew them in the opaque pass too,
  so glass looked solid.
- Forward+ with four samples keeps the depth of the scene for what is drawn after it. Glass,
  water, decals and sphere clouds no longer show through walls, god rays end at them, and post
  effects see where surfaces are. Frames that go through post, draw sphere clouds, or have both god
  rays and froxel fog draw the depth once more for that: 0.22 ms for 2000 spheres at 1920x1080 on
  an RTX 4060 Ti. God rays alone read the multisampled depth (0.03 ms there), and on AMD, where
  such a depth slows its prepass down, draw one of half the size
  (`ForwardPlusState::reads_msaa_depth`). Others cost the same as before.
- God rays of Forward+ end at the scene also with `z_prepass = false`. They passed through walls.
- Forward+ tells temporal antialiasing, motion blur and the export of motion which surface each
  pixel shows. Moving objects no longer smear, nor take the motion of a frame drawn by Hybrid
  before the switch. When only the camera moves, rigid meshes can use depth alone for reprojection.
- Forward+ draws projected decals. They were missing, or landed by the normals of an older
  frame after a switch from Hybrid. The normals they need come with the prepass if the last frame
  of the same camera had decals, else the first decal pass draws the scene once more for them.
- The compute resolve of Hybrid reflects surfaces up to `ssr.max_roughness`, as the fragment
  resolve does. `HybridConfig::ssr_roughness_cutoff` cut it at 0.65, now it is 1.0 by default.
- `PlanePatchCache` answers a query with its own filter also right after `sync_dynamic` with
  another one.
- A static caster that moves after another object was removed or added leaves no shadow behind
  in the cascades it stood in. They could keep it since 0.1.15, until something else redrew them.
- Boxes of meshes, clusters, tiles and sphere clouds hold all of their content far from the
  origin too, where the centre is rounded. Build or bake hierarchies again to get such boxes.
- `Liquid` drops follow their parabola at any `dt`; at 30 Hz a drop thrown at 4 m/s rose 0.75 m
  in place of 0.82. `step` and `step_with_parcel` now ask for the acceleration half a step ahead:
  `Parcel::position` in the callback is there, not where the last step left it. The velocity of
  water that lies still reads about `g * dt / 2` downwards, though it does not move: raise a
  threshold that tells still water by it. The picture of the `pelagia` example changes slightly.
- Textures of a glTF with `MIRRORED_REPEAT` or `CLAMP_TO_EDGE` repeated without a word. The
  bake keeps the mode as `PbrMaterial::wrap`, one for all maps of a material, and warns of
  maps that ask for another one than the first. Bake such files again.
- Texture coordinates of a glTF in whole numbers, not normalized, keep their values.
- Decals, crawlers and liquid take the diffuse light of an environment from the side it comes
  from, like the surfaces around them. An environment of intensity 0 leaves them dark as well.
- `gl_ClipDistance`, `gl_CullDistance` and `early_fragment_tests` in GLSL are an error. The first
  two became a plain output at location 0 and the third was dropped, without a word. In place of
  - `gl_ClipDistance`: pass the distance to the fragment shader and `discard` by it, or write WGSL
    with `@builtin(clip_distances)` for a device with that feature;
  - `gl_CullDistance`: move the vertices of the primitive out of view;
  - `early_fragment_tests`: leave it out if the shader has no side effects, or write WGSL with
    `@early_depth_test(force)` for a device with that feature.
- Joints of light links swing at the right period: a spherical joint with a link of 20 g took
  0.89 s in place of 0.35. `SpatialMat::point_inverse_mass_3x3` answers for light links too.
- A light link between heavy ones keeps its own inertia on a spherical joint, where rounding of
  the heavy ones used to drown it: of 40 000 chains with links of 1 to 100 g between links of 1
  to 100 kg, 32 218 had a joint acceleration off by more than 10 %, now none. On `Revolute`
  joints with parallel axes 5046 are left of 12 192: a link about a million times easier to turn
  than its neighbours turns too slowly.
- A browser draws again: extracting a view, `Clock`, system profiling and DevTools
  read the clock of `std`, which panics on `wasm32-unknown-unknown`.
- A global name that one GLSL entry point declares twice is an error that names the line: inputs,
  outputs, constants, variables, buffers and members of a block without an instance name. The later
  declaration hid the earlier one, so a shader could read an output that nothing had written. Entry
  points and stages may still use one name for different things.
- `KHR_texture_transform` rotates textures in the right direction.
- A GLSL global takes an initial value that is not constant: `vec4 y = i;` for an input, a buffer,
  another variable or a function. It stayed zero without a word, and so did a few constant values
  such as `mix(1.0, 2.0, 0.5)`. The values are computed before `main`, in the order of the source.
  Some are an error that names the line: a choice with `?:`, `++`, an assignment, an `out` argument,
  a constant array with a changing index, and a specialization constant on its own.
- Bloom of a light of one pixel keeps its strength while it moves through a picture with an odd
  width or height. It changed up to four times from pixel to pixel.
- A pixel of NaN or infinity in the linear picture no longer spoils the whole frame through
  TAA and bloom, nor its neighbors through TAA alone. An infinite one glows like the largest
  value.
- Levels of detail with several materials, or whose base is named `_LOD0`, fold
  into one object in `instantiate_with_lods` instead of being drawn side by side.
- A GLSL `buffer` block in `std140` whose struct member is not a multiple of 16 bytes is an error:
  it read other bytes than GLSL says. Declare it `std430`, or pad the struct.
- Maps that need a second UV mapping are left out with a warning instead of
  failing the import.
- An atomic function in GLSL makes atomic only the member it is applied to, not the whole
  buffer, so a counter in front of an array works without `storage_atomic`.
- Entries of one GLSL shader that declare different blocks at one binding read their own block.
  All of them read by the layout of the first entry, without an error, or did not compile in
  another order.
- Node matrices with a zero axis are imported.
- On Mesa's software Vulkan driver (llvmpipe) occlusion culling no longer drops objects that show
  through narrow gaps, and with `gpu-driven` clusters no longer go missing for a frame.
- An `OcclusionCacheConfig::ray_budget` of 1 to 4 never checked a source with a radius, and
  under any limited budget a source could wait forever when cheaper ones overtook it or the
  command queue was full on every call. The next call now resumes at the first that waited.
  A budget is never exceeded: a source that needs 5 rays takes what is left and goes on in the
  next call (`Binding::occlusion_probe`).
- A surface function reads `vis_tex` and `vis_depth_tex` again. They were declared below it in
  0.1.16, and a function that used them did not compile.
- A TSL literal of NaN or infinity compiles in browsers, and so does `f32::MAX` in TSL and GLSL,
  with either sign. Chrome refused these constants.
- DevTools picks what the camera shows after its layers, or those of a sphere cloud, change. It
  kept picking from the frame before when the number of objects stayed the same.

### Added

- Render methods that can be switched per frame, `LightingSettings::render_method`, behind the
  `render-*` features. `examples/render_methods --benchmark` compares them.
- `HybridConfig::tuning`: on a discrete GPU the hybrid keeps the split prepass and leaves out
  software rasterization and compute resolve, which were slower there.
- `LitRenderer::prepare_method` compiles the pipelines of a method before the switch to it.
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
- A `shared` struct with an atomic member compiles in GLSL, and so do copies of a struct or an
  array with an atomic inside, one member at a time. As the argument of a function it is an error.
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
