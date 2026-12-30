# Changelog

## Unreleased

### Rebake

Bake assets again to get these changes, except to mips built while loading. Files
baked before still load and look as they did. Without a size limit, colour maps
without transparency, normal maps and ORM maps without a normal map bake to the
same bytes as before, except with `--profile astc`. Virtualized meshes (`--dag`)
made of many thin separate parts (boards, slats, pickets) also change their baked
hierarchy and need a rebake for the coverage fix; single-part meshes bake to the
same bytes as before.

### Changed

- V5 clips now report observed vertex speed and, for continuous grids,
  a conservative SLERP speed bound. Pose reuse requires an explicit
  phase proof and stays off by default.

- Enable `vela-animation/streaming` to read V5 clips through a host range
  source. Playback holds the last local pose while the next block loads.

- Animation baking measures error against supplied samples and their
  interpolation. Set `input_kind` to `keys` for authored keys, `samples` for
  automatic rate selection or `sparse` to report missed motion.

- `vela-bake animation --input scene.json --output motion.vanim` accepts evaluated
  local poses, skins and morphs with the `vanim` feature. The [tool input guide](crates/vela-bake/animation-input.md)
  covers shared rigs, clip-only output and per-joint attachment lengths.

- The optional `vanim` feature of `vela-bake` writes V5 clips directly from
  dense poses and morph weights. It checks maximum and RMS vertex errors and
  preserves unweighted joints and their ancestors by default. Attachment errors
  use the same millimetre budgets after the full transform chain. Inspect
  `Baked.constant_channels` for motion stored as a single value.

- With `vela-animation`'s `archive` feature, `archive::v5::Archive::read` opens V1–V5.
  V5 can load one pose page at a time and rejects dropped channels by default.
  Existing `AnimationAsset` readers and writers keep their V1–V4 behavior.

- `asset::residency::ResidencyManager` stores entries in `store::KeyMap<Entry>` with
  `Entry::pending` boxed (`Option<Box<Upload>>`) and skips full sorting/replanning when all
  entries are already resident at their target tails within budget. `GeometryPool::trim_resident_bytes`
  now returns the evicted group count (`u32`), batches free-list coalescing via
  `RangeFreeList::free_batch`, and coalesces `group_residency` GPU writes.
- Whole-mesh shadow draws (CSM and local lights) now split per batch by each instance's
  material coverage during `prepare`, so opaque meshes keep the fragment-less shadow shader
  even when the material table also contains masked or transparent entries, and transparent
  entries are skipped instead of discarded in the fragment shader.
- On aarch64, animation quaternion interpolation (`slerp4`, pose blending), GPU skinning
  bone-row packing, frustum plane extraction, cloud culling and EPOS-14 sphere bounds use
  NEON register transposes and deinterleaved loads instead of memory-bound transposes or
  scalar gathers, keeping bit-identical results.
- `AnimationClip::compile` builds a self-contained `CompiledClip` that deduplicates shared
  keyframe timelines, packs constant channels, and interleaves 4-track linear rotation
  batches so repeated pose sampling skips per-track interval searches without caching mutable
  state inside `AnimationClip`. `slerp4_raw` normalizes and interpolates four quaternion
  pairs with exact IEEE-754 operations across x86 and aarch64.
- Offline ETC2 encoding and runtime BC1/BC4/BC5/BC7 block encoders inline their per-block
  loops with identical output bytes (6–7 % faster ETC2, 3–13 % faster BC1/BC4/BC5/BC7).
- A scene with `InstancedMesh` no longer rewrites and uploads every instance when something
  moves: `view::InstanceTable` and `lighting::motion::MotionHistory` update only the rows of
  the objects and instances that moved or were edited. Adding, removing or resizing a mesh
  still rebuilds the table.
- Mark `gpu::cloud_layouts::{create_cloud_pipelines, cloud_pipelines}` unsafe.
  Both factories disable runtime checks on caller-supplied WGSL. The built-in
  `CloudRenderer::pipelines` remains safe.

- `gpu::Renderer::with_trusted_shader_and_scene` is now `unsafe fn`, matching
  `create_trusted_shader_module` and `CompiledShader::create_shader_module_fast`:
  it skips `wgpu` bounds and loop checks, so callers must guarantee bounded
  buffer/texture accesses and terminating loops (prefer `with_shader_and_scene`
  or `with_compiled_shader` for custom shaders).
- Removed the unused `HeightFogLayer::albedo` field (it was never read by GPU or
  software fog; use `FogSettings::inscatter_color` for fog color). Packed the
  curve and sky dissolve into `GpuFogUniform::curve_and_sky_dissolve` (240-byte
  uniform, down from 256). Update custom fog bindings and member offsets.
- Use `InstanceTable::instanced_spans[col_row].start` in place of
  `instanced_row_starts[col_row]`. `local_instance_index(row)` remains O(1).
- **Rust API migration.** For full `gpu::ScenePipelineSpec` literals add
  `depth_compare: wgpu::CompareFunction::Greater` and `depth_write: None` to keep
  the previous depth behaviour. Alternatively start with
  `ScenePipelineSpec::opaque(format, textured)` or
  `ScenePipelineSpec::blended(format, textured, blend)`.
  For full `PbrMaterial` literals add `diffuse_transmission: 0.` and
  `diffuse_transmission_tint: [1.; 3]`, or end the literal with `..Default::default()`.
- Build a DevTools recorder with `Recorder::new(capacity)`. Its new `drain` guard
  clears outstanding command demand when the receiver closes.
- ARM64 fog and UV packing use NEON. Small Morton sorts preserve ties.
  Invalid LOD references now report errors during instantiation.
- Enable `vertex-colors` to multiply base RGB by `COLOR_0` in the built-in
  plain, textured and PBR forward passes and in `LightingPipeline` (direct
  and HDR, including flat clusters). Forward PBR tints opaque and masked
  surfaces before shading. Cluster DAGs use white and warn once. Color
  pipelines stay cached across visibility changes and buffer growth.
  Active baked lighting, custom forward hooks and blending omit the tint.
  Vertex alpha does not affect coverage or shadows.
- `cargo run -p vela-benchmark -- --save` runs all native examples and `vela-bake` in
  release with all features. Omit `--save` to run without recording. The supplemental
  report separates launch-to-exit times from frame timings. On Linux with one Radeon,
  `vela-compare` reports GPU load before each comparison.
- Single-sided meshes with clusters or a DAG stay in view of a camera that mirrors, with a
  negative scale or a projection that flips one axis.
- Shadows draw solid casters without a fragment shader, and only masked materials and what
  fades between levels of detail with the one that can discard: Apple GPUs then skip hidden
  pixels. `LightingSettings::split_shadow_cutouts = false` draws as before.
- The shadow of a lamp follows a movable mesh that becomes a cutout, or solid again. It kept
  the old one until something moved.
- `LightingSettings::split_cutouts`, off by default, does the same for the prepass. On an Apple
  GPU a few pixels then differ from the exact picture and may flicker.
- Point lights let no light through a closed box along the edges of their shadow cube. Each
  face covers a little more than 90 degrees now, so a shadow texel is 1.5 % larger at 512.
- In a browser the first frame waits for the shaders of cutouts alone, where there are any, and
  the others come while it runs (`LightingPipeline::splits_cutouts`, `splits_shadow_cutouts`).
  Pipelines come in pairs: `prepass_pipeline.solid` and `.cutout`, `shadow_virtual` and
  `shadow_virtual_masked`.
- SIMD culling keeps exactly the boxes that `simd::box_in_planes` keeps: that test and
  `box_inside_planes` add in the order of the vectors now, and fuse on aarch64 as NEON does.
  Before, a box that touches a plane could get another answer. It still can between aarch64
  and x86-64.
- `SurfaceDetail` has a variant with a field, so `as u8` is now `code()`.
- A cluster hierarchy whose pages have no room for baked light no longer costs a frame, nor its
  light for good. `LightingPipeline` draws what comes from pages with live light, says why in
  `pipe.baked.pages_full`, and shows the baked light once there is room.
- `SphereCloud` is drawn on the GPU under an orthographic camera with a flipped axis, as the
  software renderer does. Small spheres were missing altogether, large ones lost up to a pixel.
- A mesh, transparent draw, shadow caster, or baked-light buffer that exceeds the device's storage
  buffer limit no longer fails the entire `LightingPipeline` frame. Skipped meshes are cached in
  `pipe.refused_meshes` until pool room changes, and overflowed vertex-light planes or baked-light
  records fall back to live light per whole object (`pipe.baked.planes_full`,
  `pipe.baked.records_full`); objects and their baked light return automatically once room appears.
- `asset::Surface::double_sided` is a `u16`: the upper half of its word is now `wrap`. Files
  baked before read as they did. An older engine refuses a file with a mirrored or clamped
  material. In `material_maps.glsl` the `*_sample` functions take the mode after the layer,
  and `layers.z` and `layers.w` carry it: read them with `mat_orm` and `mat_emissive`.
- Single-sided meshes with clusters or a cluster tree are drawn under a mirroring transform,
  and cast a shadow. Their front faces were dropped. `InstanceTable::double_sided` holds 2
  for such a row. A pool takes at most 2^28 clusters and 2^28 cluster triangles, more is
  `BufferTooLarge`. Back-facing clusters of mirrored single-sided meshes are now also culled
  by their normal cone before triangle compaction.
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
    On tiled floors a replaced edge contact no longer pushes a resting capsule sideways.
    At 30 Hz the largest drift over 2 s in 200 poses is under 0.30 mm on both a box and
    0.1 m tiles. Sliding over the tiles loses at most 0.005 % of speed with no measurable hop.
    On a slope within static grip, partial unloading no longer lifts the supports off the
    plane during the gravity half-step. With one point a capsule dropped flat from 1.8 m rebounded to 1.22 m at
    240 Hz and spun; it now reaches 1.8 m.
  - On a stationary level floor with grip, a passive ragdoll can briefly unload a link
    while its neighbours still carry weight. The solver now checks whether the link will
    close the gap this step. Losing that contact for a full tick made the pelvis drop
    nearly 9 mm at 30 Hz.
  - Contacts share the work stored in compression. Prescribing a rebound speed at each
    point could let friction add energy through the joints. With friction 0.65, no damping
    and restitution 0.05, 0.5 or 1, none of 300 drops gained over 1 % at 30, 60 or 240 Hz.
    Even at restitution 1 a doll can lose more energy to friction at higher step rates.
    Overlap recovery can still lift a fast spinning body, particularly without friction.
  - A chain swinging freely on a `fixed_base` samples gravity at both ends of a step
    and turns at the joint rates predicted halfway through it. A single pendulum keeps
    its previous step. When a joint reaches the turn limit, gravity now does work over
    the shortened arc. The joint keeps its angular velocity.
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
- A view draws more than 524,280 groups of virtual geometry. One more, and the device
  skipped the whole pass without an error: nothing of the virtual geometry was drawn.
- More than 4,194,240 hidden clusters of virtual geometry are drawn in the frame that
  uncovers them. Before, the device skipped the pass that tests them again, and they were
  missing for that frame.
- A view draws more than 4,194,240 flat clusters, tiles of virtual geometry or whole
  instances, hidden or not. One more, and the frame failed in validation.
- The same limit is gone for batches of whole instances and for instances that change here and
  there in one frame.
- `LightingPipeline::prepare` returns `RenderError` instead of `BufferTooLarge`.
- A header in `FogVolumeTileCuller::packed_tiles` is `(offset << 9) | count`, before
  `(offset << 16) | count`: a shader of the application that reads the tiles has to follow.
  Local fog of many large volumes no longer ends in a stair of squares above the lower part
  of a large picture.
- A cloud whose frame was refused with `BufferTooLarge` while the frame size changed draws whole
  again in the frames after it. Its small spheres were missing or in the wrong places.
- `gpu::device_descriptor` asks for every binding that the passes of the enabled Cargo
  features need (`gpu::required_resources`), even when the adapter offers fewer. The
  device request then fails and names the limit; before, a pipeline failed later. On a
  device with the 16 sampled textures WebGPU guarantees this refuses
  `texture-buckets-4`. `texture-buckets` with `ibl` now fits, and so does everything
  else together without `texture-buckets`.
- A GLSL global that shares its name with a member of a later block is an error that names the line,
  if the shader uses it: after `in vec4 x; uniform A { vec4 x; } a;` the compiler takes `x` for
  `a.x`. Rename one of them, or declare the block first.
- `gpu::check_adapter` reports which downlevel capabilities (`ShaderFeatures`) an adapter
  lacks for the enabled Cargo features, together with the affected shaders and Cargo
  features. `gpu::request_device` still opens the device and logs each warning once to
  stderr and DevTools; a refused engine shader names the missing capability and
  `check_adapter` in its error label, and `vela-web` forwards adapter warnings and
  first-frame device errors to `WebApp::error`.
- `spot-cookies` work in a browser: Chrome refused the lighting shader and the frame stayed
  black. The mip level of a cookie follows from the plane of the surface, so it is right at
  the edges of objects and at a reduced resolution, where it was too coarse.
  `eval_clustered_local_lights` in GLSL takes the geometric normal after the shading normal.
- `Mixer::render_with_sends` clears both buses to their ends. With buses of different lengths
  the longer one kept the sound of the block before.
- `gpu::skinning::SkinBatch` packs poses for all active instances sharing a `SkinMesh`
  into one storage buffer with a descriptor table and skins each chunk in a single 2D
  compute dispatch (`skinning_batch.glsl`), producing bit-identical vertices and previous
  positions while supporting sparse LOD-held subsets, deformation velocity, and
  generational `SkinBatchId` slot reuse via `despawn(id)`. Several dispatches may share
  one submission, such as two views with new poses in between: each keeps its own poses.
  Its compute pipeline compiles lazily in the background on first `SkinBatch::new` so apps
  without batches pay zero startup or wasm-size overhead.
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
- `gpu::Renderer` casts no shadow from a mesh with `layers = 0`, as `LightingPipeline` does.
- A `SpatialHash3D` built from no particles, or with a cell size it cannot use, is empty. It
  went on to find the particles of the build before. `clear` empties it as well.
- In a browser `LightingPipeline::new` no longer compiles every pipeline before the
  first frame. Wait for `frame_pipelines(&scene).compile()` before it and spawn
  `pipelines().compile_each()` behind it; what is left out is built at its first use,
  and the picture stops for it. Native programs still build all of them in `new`.
- GLSL functions declared by prototypes compile in any order of the prototypes.
- `SpatialHash3D::query_radius` looks at each particle when the radius spans more cells than
  there are particles. The callback then gets them in the order of the hash.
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
    `from_shapes`, `from_bounds`, `sweep_scratch`, `crossed`, `floors`, `last_floors` (empty
    vectors will do), `last_root` (`None`) and `last_epoch` (0). `new` makes 17 allocations for
    a doll of 5 links, not 11; a step makes none, as before.
- Froxel fog takes its history along when `Scene::rebase_origin` shifts the scene, instead of
  reading it at the old place or, after a long shift, starting anew. With a renderer of your own
  call `VolumetricGpuState::follow_origin` before `upload_volumetrics`. A sun that turns by more
  than `SHIFTED_SUN_SLACK` on the frame of a shift starts the fog anew, as on any other frame.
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
- `textureLod` of a shadow sampler with a level other than the constant 0 is an error, and so is
  `textureGrad` with gradients other than constant zeros: WGSL compares depth at level 0 only, and
  the level was dropped.
- `ViewStats::spheres_visible` now sums spheres of visible `SphereCloud` instances at any
  batch size instead of frustum-culling individual spheres on the CPU up to 4096 spheres.
  Set `RenderList::count_visible_spheres` (or `with_count_visible_spheres(true)`) to opt in
  to per-sphere CPU frustum counting at any batch size.
- Budgeted streaming of virtual geometry (`StreamingPolicy::Budgeted`) uploads what the
  camera sees before what only shadows need, and shadows no longer evict it. Shadow views
  that got nothing for `streaming::SHADOW_WAITS` readbacks go first once, so a camera that
  never stops does not hold them up. With `max_resident_bytes` below what the camera needs,
  shadows keep their coarse pages.
- `--max-texture-size` averages colour in linear light. Capped textures are no
  longer darker than the original: a black and white checker becomes 188, not 128.
- A call of a GLSL function that has a prototype and no body is an error. It did nothing, without
  a word, if the function returns no value.
- Base maps of `BLEND` materials weight colour by alpha, and so do those of `MASK`
  materials when capped. The dark fringe around soft edges in the distance is
  gone. The colour of `OPAQUE` materials ignores alpha, as glTF asks.
- Two default values of one `constant_id` in the entries of a GLSL shader are an error. The value
  of the last entry counted for all of them.
- Dynamic resolution judges a new window size or budget only by frames drawn since the change.
  The late GPU times of a heavy old view could leave the new one below full resolution for good.
  `StageTimers::frame_view` numbers the views, `ResolutionController::is_view` tells a change.
- Cut-out textures keep their coverage in the distance as closely as each mip
  allows, also when a texture is stretched to share an array with a larger one.
  Dense foliage no longer closes into solid cards; sparse foliage still does not
  vanish. Low cutoffs change the most. Texels of equal alpha stay or go together,
  so a mip where all of them are equal, such as that of a fine checker, stays solid.
- `float a[2], b;` in GLSL no longer makes `b` an array as well.
- Roughness picks up normal map detail when the ORM map is smaller than the normal
  map, and detail that `--max-texture-size` removed. Such surfaces get rougher and
  sparkle less.
- `crawlers::Colony::shift_origin` moves the whole arena. It moved the worms but not the blocks,
  floor and walls, so the next step pressed all of them against a wall of the old place.
  - `Colony` has a field `arena`, the place it was moved to: set it to zero where you write out a
    whole `Colony`. `field` and `grid` stay around zero. After a shift, pass positions and blocks
    less `arena` to `Field::support`, `project` and `mask`.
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
- The highlight of a `RectAreaLight` with `area-lights` follows GGX: at the peak within 8 %
  for a roughness of 0.1 to 1 and views up to 70 degrees, within 12 % at 80 degrees. It was
  up to 30 % too dark on rough surfaces and up to 90 % too bright at grazing views. Frames
  without rectangular area lights now use a resolve shader without area-light evaluation (for
  both live and `baked-light` passes, with the area-light variant prewarmed in the background),
  and streaming polygon integration eliminates local polygon arrays in the rect-light path (with
  a direct four-edge fast path when all corners lie above both horizons).
- `Mesh::add_levels` appends many detail levels in `O(k log k + m)` time instead of
  repeated `O(n²)` insertions, keeping equal-error order and bounding volumes identical to
  repeated `Mesh::add_level` calls. `AssetData::instantiate_with_lod_options` and
  `Lod::into_mesh` use it for multi-level meshes.

- `NodeMaterial` took the environment of a mesh for part of its roughness: with
  `Mesh::environment` other than 0 its highlights and reflections were wrong.
- `NodeMaterial` draws roughness below 0.08 as 0.08, like the built-in shader: smoother meshes
  had a smaller highlight and too little reflection.
- glTF cameras without `zfar` see 2000 km, not 1000 times their near
  distance. Set `BakeOptions::open_far` to choose another one.
- The streak of a particle sprite ends where the particle was when the exposure began. One that
  flew at the camera drew it across the screen, one that flew away drew it too short.
- TAA and motion blur follow a turning object far from the origin. The place it came from was off
  by 0.6 pixels at 16 km, 0.05 at 1 km, for one 5 m from the camera; now by 0.0001.

- One mesh above the streaming budget no longer keeps others from loading:
  `ResidencyManager::prepare_geometry`, `prepare_meshes` and `prepare_view` return
  `BufferTooLarge` once everything else is resident, and evict no pages for a mesh that
  cannot fit the budget or the buffers of the device. `examples/baked.rs` and
  `examples/large_world.rs` report it once and go on drawing.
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

- Ambient occlusion and contact shadows that are switched off hold no textures: 19 MB less at
  1920x1080. `ScreenTargets::new` makes them one texel large, and `set_gtao` and `set_contact`
  give them their size in the first frame that runs the stage.
- Volumetric froxel and god-ray textures, sunless contact shadows, and clustered light-grid
  index buffers now allocate lazily and release idle GPU memory (including GTAO) after
  `LitRenderer::idle_keep_frames` (default 60) idle frames so frequent stage toggles do not
  reallocate.
- `Pathfinder` replaces its binary heap with cyclic Dial buckets backed by a reused arena and
  a compact visit table for grids up to 1,000,000 cells (with a wide `u64` fallback above that).
  Pathfinding keeps exact path costs but may pick a different route among equal-cost paths;
  `Pathfinder`'s public workspace fields changed from `frontier` to `heads`, `used_mask`,
  `used_summary`, `nodes`, `cells`, `parents`, `cached_width` and `cached_inv_width`.
- GLSL that compiled and computed something else is an error with the file, the line and what to
  write instead:
  - `d[k++] += 3`: the side effect in the index ran twice. Write `uint i = k++; d[i] += 3;`.
  - `atomicAdd(d[k++], 3)`, and `d[k++]` as an `out` or `inout` argument: the same. So is
    `f(d[k], k++)`, which used the index after the change. Write `uint i = k;` before the call.
  - `a && f()` and `a || f()` where `f` changes data: `f` ran always. Write `a ? f() : false` and
    `a ? true : f()`. `if (a && ray(p, t)) { … }` stays if only that block reads `t`.
  - `continue` in `do … while` skipped the condition. Put the rest of the body into an `if`.
  - `float a[2][3]` was three arrays of two, in buffers as well. Write `float[3] a[2]`.
- `Character` jumps as high as `jump_speed² / (2 * gravity)` says, at any tick length: 2 %
  higher than before at 144 Hz, 6 % at 60 Hz and 11 % at 30 Hz. To keep the height a game was
  tuned for at a tick of `dt`, set `jump_speed` to `sqrt(jump_speed * max(jump_speed - gravity * dt, 0))`.
  Zero means it did not leave the ground before.
  `last_landing_speed` is the speed at the touch, not at the end of that tick.
- Rename `Body::sweep_integrated` to `sweep_mean_delta` and `sweep_integrated_with` to
  `sweep_mean_delta_with`. After adding `acceleration_step` to `velocity`, replace
  `velocity * dt` with `(velocity - acceleration_step * 0.5) * dt` for the displacement.
  With `None` the displacement is still a position correction.
- `Dynamics` gains `rebounds`, a reusable scratch vector. Use `..Default::default()`
  in struct literals or initialize it with `Vec::with_capacity(body_count)`.
- `Body::velocity` in `Dynamics` is the velocity at the end of the tick. A body that hangs still
  on a link reads half a tick of gravity (0.08 m/s at 60 Hz) instead of zero.

### Fixed

- A cluster hierarchy that does not fit into the buffers of the device gives back what it took.
  Trying again every frame used to fill them until no other one fitted.
- Light maps on clustered meshes show when nothing else in the scene has baked light. Until then
  such a scene was drawn without it.
- `Liquid` drops follow their parabola at any `dt`; at 30 Hz a drop thrown at 4 m/s rose 0.75 m
  in place of 0.82. `step` and `step_with_parcel` now ask for the acceleration half a step ahead:
  `Parcel::position` in the callback is there, not where the last step left it. The velocity of
  water that lies still reads about `g * dt / 2` downwards, though it does not move: raise a
  threshold that tells still water by it. The picture of the `pelagia` example changes slightly.
- Boxes of meshes, clusters, tiles and sphere clouds hold all of their content far from the
  origin too, where the centre is rounded. Build or bake hierarchies again to get such boxes.
- A static caster that moves after another object was removed or added leaves no shadow behind
  in the cascades it stood in. They could keep it since 0.1.15, until something else redrew them.
- Virtualized meshes (`ClusterDag`) built from many thin separate parts (boards,
  slats, pickets, stair treads) no longer thin out by 20-45 % while parts are
  still wider than 2 px. Mixed-scale multi-part groups simplify larger surfaces
  before thin parts shrink, per-part surface area loss enters the group error,
  and coarse-level pruning scales surviving unlocked peers up to 1.45x (snapped
  to the dyadic lattice) without moving boundary-locked vertices. Because thin
  parts stay on the fine cut until ~2 px, mid-range cuts of pure thin-part
  meshes draw ~2.2-2.7x more triangles and dense foliage crowns ~24% more
  (far cuts stay unchanged). Single-part meshes bake bit-for-bit the same.
- Vertices with more than 32 seam wedges or 64 canonical neighbors (such as
  high-sector flat-shaded poles or hubs) no longer stall simplification or
  receive spurious border penalty planes during `ClusterDag` construction.
  Meshes with rings up to 32 wedges bake bit-for-bit the same.
  `collect_wedge_ring` is gone, walk a ring with `wedge_ring_iter`.
- Renderers sharing a `gpu::GpuScene` no longer draw a frame of other geometry with HDR and
  occlusion culling when one of them pools a mesh between `LightingPipeline::prepare` and
  `encode` of another. Clusters, baked light and `gpu::Renderer` follow moved geometry too.
- Renderers sharing a `gpu::GpuScene` no longer overwrite each other's instance-table rows when
  the scene is edited between `prepare` and `encode` of two `LightingPipeline` cameras, including
  when one camera encodes before submit, when an unsubmitted encoder is dropped, or when a
  direct-upload renderer draws the same scene. Command encoders targeting a shared `GpuScene` must
  be submitted in `encode` order. Single-camera and same-scene multi-camera frames keep updating
  one shared `InstanceBuffer` in place, and orphaned or idle spare and staging buffers are
  released automatically.
- `StageTimers::frame_ms` now records the measured scene interval even when no post-processing
  pass ran, instead of remaining `None` without a `PostProcessor`.
- Rebuild paired shell volumes with non-planar sides to match the surface
  diagonals. Missing partners and incompatible diagonals return errors.
- Small meshes keep their cut caps. A repeated plane makes one cap. Caps keep
  their UVs even on a surface without texture coordinates.
- Picking keeps rays along box faces on WebAssembly and grazing triangle hits
  on ARM64. Large DAG cuts subtract retired triangles before clamping the count.
- An empty or closed DevTools queue no longer keeps an occluded window drawing.
  Clearing static voxel patches preserves dynamic blocks.
- Forward renderer: an `Equal` pass works with `Renderer::with_textures`, and
  `with_textured_shader` accepts the public `textures::SHADER` with `instance-uv-phase`.
  `ShadowCache` draws, culls and samples with the fixed matrix, and new or changed
  materials redraw the cached shadow. An empty hook or projector keeps UV offsets, small
  projectors keep their UVs, and `lighting_body` reaches glass.
- Forward AO stays with an opaque hook and runs after it. Two `ForwardAoPass::encode`
  calls in one encoder keep their own options.
- `vela-bake` exposes `volume` without `gltf`. The paths
  `gpu::renderer::{begin_pass, pipeline}` remain available.
- Textures of a glTF with `MIRRORED_REPEAT` or `CLAMP_TO_EDGE` repeated without a word. The
  bake keeps the mode as `PbrMaterial::wrap`, one for all maps of a material, and warns of
  maps that ask for another one than the first. Bake such files again.
- Triangle colliders of a mirrored mesh face outwards: a sphere no longer falls through such a
  floor in `PlanePatchCache`. `Geometry::contact_sphere` with the centre on a face and the
  normal of a pick in DevTools point outwards too.
- A pool of small `Liquid` parcels no longer blows up when a clamp stacks parcels in a corner of
  its box, as 0.05 m ones did at 60 Hz. A step too long for the depth squeezes the water.
- The seams of a flat floor of triangles or boxes (axis-aligned, oriented, or mixed) no longer
  push the links of an `ArticulatedBody`. The neighbour of the face under a link pushed it aside
  from their common edge: on cells of up to 0.25 m a capsule laid down at rest moved by up to
  33 mm in two seconds, and a smooth link at 2 m/s lost up to 1.0 m/s at 60 Hz and most of its
  speed at 30 Hz. `ArticulatedBody::flatten_seams` turns such contacts into contacts with the
  face under the link, leaving real edges, walls and steps untouched.
- Texture coordinates of a glTF in whole numbers, not normalized, keep their values.
- Local fog volumes behind the camera no longer take the place of visible ones in a scene of more
  than 256. `LightingTelemetry::lost_fog_volumes` tells how many in view were left out.
- A voice paused by `Voice::playing` plays on for the 128 frames of the gain ramp and comes
  back with it. Both ends were a click. `MixParams` has a field `paused`, `Voice` has
  `sounding`.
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
- `crawlers::Colony::step` read past the end of `is_head`, `worm_of` or `worms` when a program
  had changed one of these lists alone. It now panics and says which ones do not match.
- `SphereGrid::project` and `separate` read and wrote outside of the grid, or never returned, when
  `size`, `heads` or `occupied` had been changed, and `crawlers::Field::mask` read outside of a
  shortened `cells`. They panic now, also inside `Colony::step`.
- `spatial_hash::hash_positions_a` wrote past the end of output slices that are shorter than the
  positions, and `SpatialHash3D::scan_pure_range` and `scan_mixed_range` read past the particles.
  They now panic, and so does a hash whose public tables were changed to sizes that do not fit.
- A global name that one GLSL entry point declares twice is an error that names the line: inputs,
  outputs, constants, variables, buffers and members of a block without an instance name. The later
  declaration hid the earlier one, so a shader could read an output that nothing had written. Entry
  points and stages may still use one name for different things.
- `Underwater::caustics` keep their place too when the origin shifts. With a `PostProcessor` of
  your own set `PostProcessor::origin`.
- `SurfaceDetail::Soil` and `WeatheredStone` keep their pattern in place seamlessly when
  `Scene::rebase_origin` shifts the scene across any distance (tiled periodically over
  `PATTERN_SPAN` = 1280 m with no seam). A renderer of your own sets `LitRenderer::origin`.
  `LitFrame` in `lit_group0.glsl` ends with a new `origin`.
- `KHR_texture_transform` rotates textures in the right direction.
- Bloom of a light of one pixel keeps its strength while it moves through a picture with an odd
  width or height. It changed up to four times from pixel to pixel.
- A GLSL global takes an initial value that is not constant: `vec4 y = i;` for an input, a buffer,
  another variable or a function. It stayed zero without a word, and so did a few constant values
  such as `mix(1.0, 2.0, 0.5)`. The values are computed before `main`, in the order of the source.
  Some are an error that names the line: a choice with `?:`, `++`, an assignment, an `out` argument,
  a constant array with a changing index, and a specialization constant on its own.
- A pixel of NaN or infinity in the linear picture no longer spoils the whole frame through
  TAA and bloom, nor its neighbors through TAA alone. An infinite one glows like the largest
  value.
- `Scene::rebase_origin` no longer costs TAA its history: edges flickered on the frame of the
  shift and settled over the next twenty. Motion blur and exported motion go on as well.
- Levels of detail with several materials, or whose base is named `_LOD0`, fold
  into one object in `instantiate_with_lods` instead of being drawn side by side.
- A GLSL `buffer` block in `std140` whose struct member is not a multiple of 16 bytes is an error:
  it read other bytes than GLSL says. Declare it `std430`, or pad the struct.
- A stereo clip goes to one channel and back over 128 frames when its voice gets or loses an
  emitter. That was a click.
- `HeightFogLayer::height` is an altitude of the world: the fog stays in place when
  `Scene::rebase_origin` shifts the scene up or down. It rode along with the origin. An application
  that moved the height itself stops doing so.
- Maps that need a second UV mapping are left out with a warning instead of
  failing the import.
- An atomic function in GLSL makes atomic only the member it is applied to, not the whole
  buffer, so a counter in front of an array works without `storage_atomic`.
- Entries of one GLSL shader that declare different blocks at one binding read their own block.
  All of them read by the layout of the first entry, without an error, or did not compile in
  another order.
- `FogSettings::sky_max_distance = f32::INFINITY` means no limit instead of a black sky, and
  `f32::MAX` no longer blackens the horizon. Values above 1e9 count as 1e9.
- NaN, infinite and huge numbers in the fog, the shafts, `LocalFogVolume` and `WeatherZone` no
  longer turn the picture black: `lighting::fog_bounds` holds the limits. Negative colours
  count as zero there.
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
- `texelFetch(shadow_map, at, 0).x` and other reads of a depth texture without a comparison work
  in GLSL. Such a read gives one number, so any other use of it than `.x` or `.r` is an error
  with its file and line.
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
- An `OcclusionCacheConfig::ray_budget` of 1 to 4 never checked a source with a radius, and
  under any limited budget a source could wait forever when cheaper ones overtook it or the
  command queue was full on every call. The next call now resumes at the first that waited.
  A budget is never exceeded: a source that needs 5 rays takes what is left and goes on in the
  next call (`Binding::occlusion_probe`).
- `Liquid::step` wrote to its working rows through a pointer no longer valid by the rules of
  Rust. No wrong result is known, but a compiler was free to make one.
- `Liquid::step` and `refresh_neighbors` read and wrote outside of the `csr_*` tables when a
  program had changed them. They start the tables anew, or panic if parcels are missing.
- `liquid::scan_liquid_pure` read past the end of its slices when the range did not fit them. It
  panics now; `scan_liquid_pure_unchecked` is the same without the check, and `unsafe`.
- `geometry::grid::push_grid_indices_simd` wrote past the end of its list when `u * v * 6` did not
  fit into `usize`. It panics now, as `Vec` does when its capacity overflows.
- `Scene::rebase_origin` left `DirectionalLight::target` and `SpotLight::target` in place, so a
  light anchored with `WorldPos`, or below such a node, turned away. The targets move along now.
  An application that moved them itself after a shift must stop, or they move twice.
- `AudioScene` with `doppler_dt` took `Scene::rebase_origin` for motion: the pitch of a source
  jumped and came back over half a second. What the shift moves keeps its velocity now.
- With more sources than places in the command queue, those an `AudioScene` had not sent yet
  fell silent for some frames after `Scene::rebase_origin`. `AudioCommand::Shift` moves them all
  at once. Voices without an `AudioSource` are the application's to move, with `Shift` or `Spatial`.
- GPU `SphereCloud` rendering now applies height-fog optical depth, sun transmittance,
  and aerial perspective using the shared `vela-shader/shaders/fog.glsl` helpers and
  the validated `GpuFogUniform` from `LightingPipeline` (preserving world-altitude origin
  rebasing and `fog_bounds`). Fog-free scenes use dedicated fog-free cloud entry points
  with unchanged output and zero overhead.
- `CloudRenderer` slices templates larger than `max_tiles` / `max_compute_workgroups_per_dimension`
  128-sphere tiles (8,388,480 spheres at 65,535 workgroups) across multiple tile dispatches instead
  of failing the frame with a work-tile byte error; oversized clouds now render whenever the
  device's storage buffer fits them, or report the actual sphere buffer size in `BufferTooLarge`.
  `CloudFrame` gains `tile_u` (320 bytes) and `CloudDispatch` gains `tiles`.
- GPU `Particles` dispatches simulation workgroups in rows so emitters can reach up to
  `1 << 24` (`16,777,216`) particles when device buffer limits allow, instead of failing
  with `None` above `4,194,240`.
- GPU skinning dispatches workgroups in rows up to `MAX_SKIN_VERTICES` (`1 << 24`) vertices
  when device buffer limits allow instead of stopping at `4,194,240`, and reports limit
  rejections as `AnimationError::Limit { kind, value, limit }`.
- `LightingPipeline::render_captured_with_effects` submits what its first hook encoded even
  if the frame then fails. A character that was skinned in such a frame and then held still
  kept the pose before it.
- Cross-link impulses in `ArticulatedBody` no longer truncate chains past 64 links:
  `ArticulatedBody::q_chain_scratch` replaces the fixed stack array with zero per-step
  allocations and bitwise identical results on shorter chains.
- Exposure adaptation and sun visibility no longer stall at high frame rates: the
  1×1 meter target now stores `Rgba32Float` without requiring optional WebGPU
  features. External half-float `velocity.z` values below `2^-18` fall back to
  float32 camera-reprojected depth so distant static surfaces keep TAA history
  without widening the motion texture.
- BC7 encoded while loading moved blocks of one colour by up to 1 of 255 and could make them
  slightly see-through. They are now exact in all four channels, and nearly flat blocks keep
  their mean closer.
- Water, HDR crawlers, decals, and HDR liquid now dim direct sunlight by height-fog sun
  transmittance (`sun_transmission` in `lit_group0.glsl`), matching opaque surfaces under
  the same fog. With fog off the output is unchanged.
- Wide directional soft-shadow penumbras (`radius > 4` texels) now sample two outer
  equal-area rings (8 taps) first with light-space texel rotation and exit early when
  all outer taps and the center blocker agree (full umbra or lit), sampling the two
  inner rings (16 taps total) only inside true penumbras. Narrow contact shadows keep
  the 8-tap path.
- A `Body` in `Dynamics` bounces to the height its `restitution` gives, at any tick length. It
  lost 4 % per bounce at 60 Hz, and with `swept_constraints = false` it hardly bounced at all.
  With `swept_constraints = false`, a body that a link pulls in that tick does not bounce.
  With swept constraints, distance links now limit velocity corrections after a bounce.
  A link can still be stretched when its endpoints are already moving together. Turning
  that stretch into speed used to accelerate the rebound. Residual stretch can still
  add energy in later ticks.

### Added

- Errors in a GLSL shader with atomics name the line of its source, not one 14 lines further.
- `Water::shift_origin`, `WaterPatch::shift_origin` and `HdrWaterConfig::shift_origin` keep the
  waves in place after `Scene::rebase_origin`: pass the old origin less the new one. New fields
  `WaterPatch::pattern` and `HdrWaterConfig::wave_origin` hold where the fine pattern begins.
- `gpu::request_adapter` gives an adapter that Vela can draw with. Without a Vulkan driver
  `wgpu` often offers OpenGL 3.3, where the first pipeline of the engine panicked. Now such an
  adapter is passed over for the next one that fits. If there is none, the error `gpu::NoAdapter`
  names each one found and what it lacks. Desktop OpenGL needs version 4.3, or 4.2 without the
  Cargo features `csm` and `hdr`. The previews and the examples use it. Applications that call
  `instance.request_adapter` get a warning from `gpu::request_device`; replace the call with
  `gpu::request_adapter(&instance, &options)`. `gpu::check_fit` checks one adapter.
- `LightingSettings::low` and `with_low_quality`: low-cost shading preset that keeps
  native resolution while disabling local-light god rays (`god_rays.local_light_steps = 0`),
  GTAO spatial filtering, screen-space contact shadows, and sun PCSS filtering, and
  lowering directional god-ray steps (to 8) and SSR steps (to 12).
- `shell-clip` cuts indexed surfaces with per-cap materials. Bake tetrahedra
  with `vela-bake/volume` and load the optional stream with `asset-volume`.
- Forward rendering gains per-instance materials and UV offsets, pipeline
  prewarming, layer mip generation, opaque-pass hooks, shadow reuse, glass
  transmission, shader hooks and contact AO.
- `Renderer::render_mip` and `render_mip_with_opaque_hook` draw into a view of a higher
  mip level. `render` and `render_with_opaque_hook` expect level 0.
- `Raycaster::intersect_scene_nearest`, `surface_grid_with_uvs`, DevTools wake
  hooks and fallible publication, preview device events, colour input options,
  shared scrollbar handling and RGBA and greyscale-alpha PNG export.
- `vela_bake::map_filter::resize_layer`: a map at any extent by the rules of its mips, for one
  that shares an array with maps of another shape. `cap_layer` keeps the aspect ratio.
- `Emitter::rest_speed` (0.1 m/s) of `Aetherloom`: with `Collision::Bounce`, slower contacts send no
  impact, and the particle lies or slides. One at rest on a floor sent an impact and its splashes
  every frame. Bounces happen at their moment within the frame, so their height no longer depends on
  the frame rate, as long as gravity is in `Emitter::acceleration`. Add the field where you build an
  `Emitter` without `new`.
- `surface-shader`: a GLSL function of the application changes the colour, roughness, normal
  or emission of a surface in `LightingPipeline` before it is lit, by its place in the world or
  the object, by a mask and by the direction of the eye. `SurfaceDetail::App(id)` picks the
  meshes. Without such a function nothing is compiled, bound or drawn otherwise. Example
  `surface_shader`.
- DevTools answers while other clients hold connections open in the middle of a request: one that
  is silent for 200 ms is dropped.
- `vela-compare` judges examples without a GPU timer by whole-frame time (`ms/f`,
  `wall_ms`, `frame_ms`), supports `--metric NAME`, `--args "LIST"` and `--build-only`,
  uses `cpu_median=` from `garden`/`terrain`, and refuses missing, non-finite or
  non-positive durations instead of falling back to earlier JSON records.
- Several environments in one scene: `LitRenderer::set_environments` takes up to 16 of one
  size and format, and `Mesh::with_environment` picks the one that lights an object and shows
  in it. They share one texture binding. `Environment::write` replaces one in a running scene,
  `AssetData::environment` reads it from a `.vela` file.
- `RenderList::pick` and `Raycaster` no longer miss a mesh where a ray meets the edge or the
  corner of its triangles. A click at the centre of a sphere could pick its far side.
- `AlphaMode::Glass`: transparent like `Blend`, but in `LightingPipeline` opacity no longer
  dims what a dielectric reflects. A window of opacity 0.12 with `Blend` shows an eighth of
  the light it mirrors, with `Glass` all of it. `Blend` fades the whole surface, as glTF
  describes it, and importers go on choosing it: set `PbrMaterial::alpha`, or 3 in
  `asset::Surface::alpha` before a bake. The version of `.vela` stays, but an older engine
  refuses a file that holds glass.
- `Music::paused` fades: the stream plays on for the 128 frames of the gain ramp and comes back
  with it. Both ends were a click. `Music` has a field `sounding`.
- `baked-light`: light maps and light by vertex in `LightingPipeline`, up to four
  weighted layers that change without a new buffer, texture or scene. Virtual geometry
  loads the light with its pages, and transparent surfaces take it too. Example
  `baked_light`.
- Under a light with perspective the shadows of `gpu::Renderer` and `software::ShadowMap` no longer
  shrink and vanish with the distance. There `shadow_bias` and `bias` now count texels of the map:
  the default is half a texel. A scene shader of your own that reads the shadow map adds
  `frame.sun.w * 0.5 / q.w`. Parallel lights draw as before.
- `vela-compare` builds every base example before switching the worktree to build the new
  examples, avoiding repeated recompiles when comparing multiple examples across two commits.
- `vela-bake` reads glTF files with `EXT_meshopt_compression` (new feature `meshopt`, on
  by default, no dependency) and `KHR_mesh_quantization`, also when the buffer for other
  loaders is a placeholder. `BakeOptions::max_decompressed_size` limits the decoded size.
- The mips of a glTF map with `MIRRORED_REPEAT` or `CLAMP_TO_EDGE` no longer take in the colour of
  the opposite edge. Bake such files again; maps that repeat keep their bytes.
- `vela_bake::meshopt` decodes version 1 of the vertex codec, what meshoptimizer writes by
  default, version 0 of the index codecs and the filter `COLOR`. glTF files may use
  `KHR_meshopt_compression`.
- Physics rays no longer go through the common edge or corner of triangle colliders: 2 to 12 %
  of those aimed at one did. Without the `simd` feature of `vela-physics` rays now give the
  same answers as with it, in a third to a half of the time. `Ray::triangle_distance` tests a
  triangle without its normal.
- `oriented_capsule_triangle` returns the triangle face normal instead of a noisy direction
  when the capsule axis passes through or nearly grazes an edge, including far from the origin
  or nearly parallel to the edge.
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
- `vela_web::Options::frames_on_the_way` (default `None`) limits how many submitted frames
  may wait on the graphics card once the oldest unfinished frame lags behind, skipping extra
  draws while accumulating `Frame::delta` and still probing a silent or lost device.
- `CachedAsset::{upload_materials, upload_environment}` and `SharedImage::image`: an asset
  that owns its bytes uploads its textures at once, like a borrowed `Asset`.
- A `shared` struct with an atomic member compiles in GLSL, and so do copies of a struct or an
  array with an atomic inside, one member at a time. As the argument of a function it is an error.
- `vela_time::Instant` (`vela::time::Instant`): `std::time::Instant`, or
  `Performance.now()` in a browser.
- `vela_devtools::Hub::submit` queues a command without waiting for its reply.
- `cargo run -p vela-web-tests` checks a browser build: a lint, tests in Node, one
  frame and the web host in headless Chrome.
- `vela_web::WebApp::rests` (default `false`) lets an application pause rendering and
  animation frames while nothing changes so the canvas keeps its picture; input, resize or
  pixel ratio change, tab return, finished `Loading`, device restore, `Host::with`,
  `Host::request` and `Context::waker` wake one frame with an ordinary `Frame::delta`,
  while `Host::read` and `Host::stats` (`Stats::resting`) inspect without waking.
  A frame that `frames_on_the_way` puts off stays due, so its wake is not lost.
- `Bake::warnings` lists what an import left out. `vela-bake` prints it,
  `--report` stores it under `warnings`, and `--strict` turns it into an error.
- `OwnedExtraLayer::from_rgba8_with_alpha` for blended and cut-out layers.
  `from_rgba8` treats the layer as opaque.
- `vela_texture::mips`: the filtering rules shared by the baker and the loader,
  behind the new `mips` feature (`encode-bc` turns it on).
- `vela_web::Context::compile_ahead(FrameNeeds)` starts compiling first-frame pipelines in
  `open` before the first `await` so the browser compiles while assets download;
  `LightingPipeline::pipelines_for` builds the set from `FrameNeeds` (which adds `glass`,
  `rough_glass`, `clouds` and `Debug`), and `frame_pipelines` delegates to it.
- `vela_bake::maps::{compress_sources, bucket_sources, filter_layer, cap_layer}`
  take the alpha mode of each layer.
- Toggling `GtaoConfig::spatial_filter` no longer reallocates `ScreenTargets` (depth,
  visibility, HDR, filtered GTAO, and contact buffers) or bumps `ScreenTargets::generation`
  / `hdr_generation`; it only rebuilds bind groups with zero GPU allocations. Changing
  `GtaoConfig::downsample_factor` now resizes only `gtao_raw_texture` via
  `ScreenTargets::set_gtao_downsample`.
