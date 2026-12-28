# Changelog

## Unreleased

### Rebake

Bake assets again to get these changes, except to mips built while loading. Files
baked before still load and look as they did. Without a size limit, colour maps
without transparency, normal maps and ORM maps without a normal map bake to the
same bytes as before, except with `--profile astc`.

### Changed

- `render` and `prepare` of `LightingPipeline` and `gpu::Renderer` return `Ok` where a mesh or
  cloud does not fit into a buffer of the GPU, and draw everything else. Until then they returned
  `RenderError::Buffer` in every frame and drew nothing. `take_refused()` returns each such mesh
  and cloud once, with the size that it needs; print it. DevTools warns of it by itself, and a web
  page gets `WebError::Refused`, code `refused`, after which the picture goes on. Another try waits
  until there may be room: geometry was freed, a buffer grew, the streaming policy changed or, for
  a cluster hierarchy, streamed pages left.
  `prepare_ahead`, `reserve_ahead` and `GeometryPool::ensure` still return the error.
- The same goes for a scene with more instances than the instance buffer holds, 1.6 million with
  the usual limit of 128 MiB. `Mesh` objects get room first, then every `InstancedMesh` in the
  order of the scene, whole or not at all: one that does not fit is left out with its shadows,
  and smaller ones after it are drawn. Split a very large one into several. Hidden
  `InstancedMesh` objects take room only while there is enough for everything. Which objects are
  left out depends on the scene alone, not on the camera. `take_refused()` names each once as
  `Refused::Instances`. Call `RenderList::fit_device` for a list that you capture yourself.
- And with more clouds than their buffer holds, 4 million with 128 MiB: all clouds of one shape
  are drawn or none, in the order of the scene. `take_refused()` has the shapes that are left out
  as `Refused::Clouds`. The buffer grows to its limit now and not only to the last power of two
  below it.
- Wrong baked light of one object (`BakedLightError::Group`, `Layers`, `Surfaces`, `Geometry`) no
  longer makes `LightingPipeline::render` and `prepare` return an error in every frame. The object
  takes the live light, the others keep their baked light, and `take_refused()` returns the
  mistake once as `Refused::BakedLight`. `BakedScene::wrong` has all of them. `NeedsHdr`
  is still an error, for it is not about one object. `SceneAhead` skips the same objects and
  names them in `wrong`.
- Nor does a light map that is not loaded (`BakedLightError::Map`). What the group lights by map
  takes the live light until the map comes, and `take_refused()` returns each missing map once.
  Still load the map before its layer gets a weight: the change of light is seen.
  `SceneAhead::missing_maps` names the maps that the first frame will miss.
- Nor does light by vertex that does not fit into its buffer. The objects whose mesh is on the GPU
  get room first, in the order of the scene, and the others take the live light.
  `take_refused()` says how many as `BakedLightError::NoRoom`, again only when more do.
  The same holds when the pages of cluster hierarchies have no room for the few bytes that light
  needs in them: what is drawn from pages takes the live light until something in the pool changes.
  And for the records of the light, which a very large `InstancedMesh` with light of its own for
  every instance can fill: an object without room for its records takes the live light as a whole,
  and its baked light takes no memory of the GPU.
  `BakedLighting::prepare_pages` returns nothing now, and not a `Result`: a program that calls it
  drops the `?`. `BakedLighting::pages_full` has the error.
- Nor does a mesh with a cluster hierarchy without texture coordinates under a material with maps.
  `LightingPipeline` draws the whole mesh, with its maps, as if `Mesh::use_clusters` were off. That
  can be slow: `take_refused()` returns each such mesh and material once as
  `Refused::UntexturedClusters`, with the number of triangles, and DevTools warns of it. Build the
  clusters after `Geometry::with_uvs` and enable the Cargo feature `textured-geometry`.
  `prepare` still returns `RenderError::UntexturedClusters` for a list that you captured yourself
  without `pipe.materials.fit_clusters(&mut list)`.
- A light map that differs from the loaded ones in size, format, mips or encoding is refused with
  `LightMapError::Array`, which names both, and no longer with `LightMapError::Layout`.
- What the renderer keeps for the size of a screen lives in its `ScreenTargets` now. A program
  that draws a second picture in every frame, a mirror or a portal, swaps `renderer.screen` with
  targets of its own and back, and nothing is made anew for it. Until then each swap made these
  textures again. `ScreenTargets::retire` hands them over as well. Moved, before → now:
  - `renderer.baked`: `BakedState::target` → `renderer.screen.baked_view`, without the generation.
    `BakedState::prepass()` returns the bind group alone, `BakedState::target(&screen)` the view.
    `BakedState::bind` takes `&mut ScreenTargets`.
  - `renderer.occlusion.pyramid` and `renderer.volumetric.vol_pyramid` →
    `renderer.screen.pyramid`, one for both, `None` until occlusion culling or fog needs it.
    `ScreenTargets::depth_pyramid` makes it. `volumetric.vol_pyramid_full_view` →
    `screen.pyramid.full_view`, `VolumetricGpuState::half_depth_view` →
    `LitRenderer::half_depth_view`. `Occlusion::prepare` takes the pyramid with the candidates,
    and `VolumetricGpuState::ensure_resources` no longer asks whether it is shared.
  - `renderer.volumetric` → `renderer.screen.fog`, whose parts are `None` until a frame needs
    them. `god_rays_tex`, `god_rays_view`, `god_rays_size` → `god_rays.{texture, view, size}`.
    `scatter_current`, `scatter_history`, `scatter_views`, `integrated_tex`, `integrated_view`,
    `froxel_alloc` → `froxels.{current, history, history_views, integrated, integrated_view,
    size}`. `ping`, `prev_clip`, `history_key` and `history_valid` → the same names in `froxels`:
    each picture has a history of its own. `VolumetricGpuState::froxel_lut_view`,
    `god_rays_view` and `ensure_resources` take the `FogTargets`.
- The index buffers of the camera grow in steps of 1/8 from 16 MiB on, not to a power of two.
  `terrain` holds 64 MiB less.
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
- `ResidencyManager::stream_instances` returns `Ok`, no longer `Err`, when a page cannot be
  read. Check `ResourceStats::failed`, which counts such pages now, and
  `InstanceStream::failed`, which names them.
- `prepare_view`, `prepare_geometry` and `prepare_meshes` still return `BufferTooLarge` for
  geometry that cannot fit the budget, but only after they prepared everything else.
  `ResidencyManager::rejected` names all of it, and `ResourceStats::failed` counts it.
- `vela-bake` warns of more than 256 maps in one texture array, which `--strict` refuses, and
  fails at more than 2048, which the engine cannot load. `Bake::layer_warnings` gives the same
  warnings for texture arrays that a program fills by itself.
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
- A shader that uses what the device of the engine lacks is an error where it is compiled, in a
  build script too, and names the feature. Before, the device refused it at run time. If you open
  the device with more, allow it in the contract: `contract.features(device.features().into())`,
  or by name in a build script. `SurfaceShader::compile_with`, `custom_tonemap_shader_with` and
  `display_transform_shader_with` take the features. A `ShaderContract { .. }` literal needs
  `features: ShaderFeatures::DEFAULT`. What is refused, and what allows it:
  - `enable f16;`, `float16_t`: `ShaderFeatures::SHADER_F16`;
  - `f64`, `double`: `SHADER_F64`; `i16`, `u16`: `SHADER_I16`; `i64`, `u64`: `SHADER_INT64`;
  - `var<immediate>`, `push_constant`: `IMMEDIATES`, or use a uniform buffer;
  - `primitive_index`, `gl_PrimitiveID`: `PRIMITIVE_INDEX`;
  - `clip_distances`: `CLIP_DISTANCES`; `blend_src`: `DUAL_SOURCE_BLENDING`;
  - `barycentric`: `SHADER_BARYCENTRICS`; `@early_depth_test`: `SHADER_EARLY_DEPTH_TEST`;
  - `subgroup*`: `SUBGROUP`, `SUBGROUP_VERTEX` in vertex shaders, `SUBGROUP_BARRIER`;
  - the rest: the feature that the error names, as in `wgpu::Features`.

### Fixed

- A second picture in the frame, drawn after swapping `renderer.screen` with targets of its own,
  has the blurred mips of its own HDR colour (`mip-blur`), and so has the first. Until then they
  came from whichever screen had last made its textures. The swap is all it needs now:
  `rebuild_bind_groups` after it is no longer necessary.
- Light maps on clustered meshes show when nothing else in the scene has baked light. Until then
  such a scene was drawn without it.
- In a browser, buffers and textures that the engine replaces give their memory back after the
  last frame that uses them. They used to wait for the garbage collector, so that the old and
  the new scene, or every size of a window that is dragged, lay in memory side by side. Your
  clones of such a resource become invalid: watch the generations. `frees_replaced = false` of
  `LightingPipeline` and `gpu::Renderer` before the first frame turns it off, and native
  programs can turn it on.
- `LitRenderer::occlusion` that is removed and made again, and a pipeline that takes another
  scene with `share_gpu_scene`, could go on culling with the depth or the buffers of before: the
  picture was wrong, and black in a browser. The generations of pools, instance buffers and depth
  pyramids no longer start from zero, so that no two of them share a number.
- One mesh above the budget stopped the meshes and textures after it from loading, and one
  unreadable instance page hid all the others.
- Geometry that cannot fit into `geometry_bytes` no longer evicts the streamed detail of
  other meshes every frame.
- A cluster hierarchy that does not fit into the buffers of the device gives back what it took.
  Trying again every frame used to fill them until no other one fitted.
- `GeometryPool::write_base` and `write_base_from` give back what they took when a mesh does not
  fit as a whole.
- A hierarchy too large for the buffers is refused before any of it is uploaded, and the buffers
  no longer grow for it. `BufferTooLarge::required` is then the size of all of it.
- When there is no room to put baked light into the pages of a hierarchy, every frame says so
  until there is. Only the first one did, and the light never came.
- Clouds stay whole after a frame that was refused for its size or number of clouds. Most of
  them could vanish until the next change of size.
- With a small `max_resident_bytes` detail came and went every few frames under a camera at rest,
  and cached shadows were drawn again each time. Pages in a cached shadow now count as wanted,
  also when a new hierarchy needs room.
- Streamed detail follows the camera when a buffer has reached the limit of the device. It used
  to stay where it was loaded first. Pages leave only if the new one then fits in one piece.
- A hierarchy that arrives while streamed detail fills the buffers takes the place of some of it,
  or of all if it needs that much.
  Before, every frame was refused.
- `vela-bake` replaces its output in one step. An engine that has the old file open keeps
  reading it whole.
- Single-sided meshes with clusters or a DAG are drawn, and cast their shadow, under a transform
  that mirrors them (a negative scale on one or three axes), and stay in view of a camera that
  does. Rows of `InstanceTable::double_sided` now also hold `MIRRORED`. A geometry pool takes
  at most 2^28 cluster triangles (1 GiB) and reports `BufferTooLarge` above.
- Triangle colliders of a mirrored mesh face outwards: a sphere no longer falls through such a
  floor in `PlanePatchCache`. The picked normal in DevTools points outwards too.
- A mesh with a cluster hierarchy and a material with maps no longer draws in flat color where the
  Cargo feature `textured-geometry` is off. It shows its maps and is drawn whole, see above.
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
- A skinned character that stands still no longer draws its cascade and lamp shadow layers in every
  frame, and `GpuSkin::prepare` with an unchanged pose no longer counts as an edit of the mesh. A
  compute pass of your own that writes the pooled vertices of a `GpuSkin` has to call
  `slot.pose.renew()`, see `PoseRevision`.
- The shadow maps of the sun, 134 MB at the default size, take memory only while the sun shines.
  The first frame with sun makes them, and `CascadeConfig::keep_frames` (300) frames without it
  free them.
- Ambient occlusion and contact shadows that are switched off take no textures, 19 MB at 1920×1080.
- Maps that need a second UV mapping are left out with a warning instead of
  failing the import.
- Node matrices with a zero axis are imported.
- Entries of one GLSL shader that declare different blocks at one binding read their own block.
  All of them read by the layout of the first entry, without an error. The order of entries no
  longer decides whether a shader compiles, functions may be declared by a prototype and
  defined later, and two default values of one `constant_id` are an error.
- A GLSL `buffer` block in `std140` whose struct member is not a multiple of 16 bytes is an error:
  it read other bytes than GLSL says. Declare it `std430`, or pad the struct.
- `textureLod` of a shadow sampler with a level other than the constant 0 is an error: WGSL
  compares depth at level 0 only, and the level was dropped.
- `gl_ClipDistance`, `gl_CullDistance` and `early_fragment_tests` in GLSL are an error. The first
  two became a plain output at location 0 and the third was dropped, without a word. In place of
  - `gl_ClipDistance`: pass the distance to the fragment shader and `discard` by it, or write WGSL
    with `@builtin(clip_distances)` and allow `ShaderFeatures::CLIP_DISTANCES`;
  - `gl_CullDistance`: move the vertices of the primitive out of view;
  - `early_fragment_tests`: leave it out if the shader has no side effects, or write WGSL with
    `@early_depth_test(force)` and allow `ShaderFeatures::SHADER_EARLY_DEPTH_TEST`.
- An `Instance` written by hand that names an environment past the last one no longer makes the
  shader read outside of the block of environments.
- In GLSL the right side of `&&` and `||` no longer runs its calls, atomics and `k++` when the
  left side decides. `continue` in a `do … while` goes to the condition instead of past it, and
  `d[k++] += 3`, `atomicAdd(d[k++], v)` and an `out` argument `d[k++]` evaluate the index once.
  Where a call cannot be put right, as `f(k, d[k++])`, it is an error that names the call.
- `float a[2][3]` in GLSL is two arrays of three, as the language says, and no longer three of
  two. In a buffer or a uniform block this moves the elements: a program that wrote its data
  the other way round to match has to change. `float a[2], b;` no longer makes `b` an array.
- An atomic function in GLSL makes atomic only the member it is applied to, not the whole
  buffer, so a counter in front of an array works without `storage_atomic`.
- A `shared` struct with an atomic member compiles in GLSL, and so do copies of a struct or an
  array with an atomic inside, one member at a time. As the argument of a function it is an error.
- An error in GLSL starts with its file and line, `lighting.glsl:120: ...`, behind an `#include` as
  well, and a missing header names the line that asks for it. The code of `SurfaceShader::compile`
  is `app_surface`. Expanded sources carry comments `//@line` for that.
- A GLSL header with `#pragma once` that is first included under an `#if` stays available to entry
  points that skip that block. `#  include` and `# pragma once` with spaces work.
- On Mesa's software Vulkan driver (llvmpipe) occlusion culling no longer drops objects that show
  through narrow gaps, and with `gpu-driven` clusters no longer go missing for a frame.
- Local fog volumes behind the camera no longer take the place of visible ones in a scene of more
  than 256. `LightingTelemetry::lost_fog_volumes` tells how many in view were left out.
- A scene that has lost its last `InstancedMesh` no longer keeps a second table of its rows for
  shadows in every frame: `InstanceTable::is_current` was `false` from then on.

### Added

- `Context::compile_ahead` in `vela-web` compiles the pipelines of the first frame while the
  application loads its files, and `LightingPipeline::pipelines_for` tells which those are
  without a scene. `gpu::FrameNeeds` says in words what the scene will have, with new fields
  for glass and clouds. The host compiles what the words left out once the scene is there.
- `WebApp::rests` in `vela-web`: an application says that the next frame would show the same,
  and the page draws nothing until something happens. Input, another size or pixel ratio, the
  tab that comes back, a file that has arrived, a new device, `Host::with`, `Host::request` and
  `Context::waker` end the rest. It is off by default. `Host::read` looks at the application
  without ending it, `Stats::resting` tells, and `examples/web` rests while nobody walks.
- `lighting::ahead::SceneAhead` and `LightingPipeline::prepare_ahead`: bring the next scene to
  the GPU in portions while another one is drawn, geometry with all its levels, light by vertex
  and light UVs. What is prepared keeps its place while the `SceneAhead` lives, and what does
  not fit is an error that says how much is needed. Parts can move from scene to scene and an
  `AssetLight` can be replaced: only what is new is sent. `reserve_ahead` makes room once.
- `BakedLighting::reserve_exact`, `release_dead` and `follow_light`: the buffer of the light at
  its known size, giving up light nobody has any longer, and keeping the light maps when their
  asset is replaced. `baked_light --rooms` changes between two scenes and shows the frame times.
- `GeometryPool::reserve_exact`: `reserve` without rounding up to a power of two, for a scene
  that does not grow.
- `vela_shader::Retired`: a list that destroys what was put into it once no command encoder
  uses it any longer. `Environment::owned` says whether the renderer may do that.
- `LightingTelemetry::lost_triangles`: how many triangles of clustered meshes the camera and the
  shadows left out because their buffers were full. DevTools show it when there are any
  (`devtools::lost_triangle_metrics`). `GpuDagJobsRef` has the new field `over_budget`.
- `gpu::check_adapter` says what a graphics card lacks of the needs that the shaders of the
  engine have, and which Cargo features bring those needs. `gpu::request_device` still opens
  the device and says it once, to the standard error output and to DevTools. A refused shader
  of the engine names what is missing in its panic. `vela-web` hands both to `WebApp::error`,
  also when the first frame fails.
- `CompiledShader::try_create_shader_module` returns an error where a device refuses a shader and
  `create_shader_module` panics. The hooks of `PostProcessor` use it.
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
