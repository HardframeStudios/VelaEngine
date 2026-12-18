# Feedback from the Afterlight (Piscine des Ormes) Vela port

Context: native Rust port of a Three.js scene collection (19 arrival scenes,
~2.2–2.7M triangles per wing, custom offline mesh/texture/light packs, baked
3D light probes, custom GLSL materials, HDR post stack, streaming and
photographic transitions). Built as an external crate depending on `vela` by
path only — **no engine changes were needed** and the project compiles and runs
offline with `cargo run --release --offline`. The crate is
`afterlight-mirror/afterlight-vela`.

## What worked well

- **`vela::gpu` re-exports + `gpu::request_device`** were enough to build a
  custom wgpu renderer without fighting the engine. `AdapterInfo`, validation
  errors and `FramePacer` were clear and reliable.
- **`vela::shader::compile_glsl_str` + `ShaderContract`** compiled multi-entry
  GLSL (`#version 450`) with shared `#include "frame.glsl"` at build time and
  gave precise line/column diagnostics. Adding small debug branches was fast.
- **`vela::post::PostProcessor`** (TAA, bloom, filmic tone mapping, auto
  exposure, lens flare/vignette) slotted into a custom pass chain with only
  `PostInputs`/`PostFrame`. The quality jump versus hand-rolled tone mapping was
  immediate.
- **`vela::hud::Hud`** rendered crisp pixel fonts at 1280×720 and Retina sizes
  for titles, progress bars, controls and loading states.
- **`vela::devtools`** (`Inspector`, `Recorder::publish`, `web::listen_with_fallback`)
  worked even without a Vela `Scene`: timeline, frame endpoint and metrics were
  available while the custom renderer ran (~42 FPS at startup in a 1600×900
  window, DevTools reported).
- **`vela::winit` re-export + `FramePacer`** covered the winit 0.30 app loop
  (`about_to_wait` pacing, `RedrawRequested` draw, vsync/uncapped).

## Friction points and suggestions

1. **Auto-exposure behavior is hard to diagnose (`min_gain` pinning).**
   With `PostSettings::bodycam()` and `exposure.min_gain = 0.18`, when the HDR
   scene is brighter than `middle_grey / min_gain`, the meter gain clamps at
   `min_gain` for *every* `middle_grey` value. Changing `middle_grey` from 0.15
   to 0.5 or lowering `compensation_ev` changed the image only marginally,
   which looked like exposure settings being ignored. Raising `max_gain`/lowering
   `min_gain` (we ended with `min_gain = 0.01`, `max_gain = 4`) restored normal
   auto-exposure.
   - Suggestion: surface the current metered EV and adapted gain in
     `Frame.metrics` (or a small `PostProcessor` getter), and document that
     `min_gain` clamps both auto and manual exposure scaling on bright scenes.
   - Also consider a debug mode that displays target grey vs. current gain.

2. **Publishing frames in DevTools from a custom renderer needs boilerplate.**
   `Frame::default()` works, and setting `sample`, `eye`, `clip`, `size`,
   `metrics` gives a useful `/api/frame` payload, but writing it means reaching
   into `Inspector.recorder.publish` manually, servicing `Recorder::pending`
   for `Control` commands, and dealing with `Edit` requests that do not apply.
   The `Inspector::update` helper assumes `vela::App` + a capture closure; a
   documented lightweight pattern (or `Inspector::tick_custom(dt, |controller| ...)`)
   for apps that own their render loop would reduce copy-paste.
   - Our `/api/frame` returns empty `batches`/`nodes` (fine for our use), but
     the endpoint schema expects them; consider a metrics-only host mode.

3. **HUD lacks text measurement/alignment.**
   `Hud::text` only takes a top-left origin in physical pixels. Right-aligned
   counters and centered titles required guessing `len * 8 * scale` (font glyph
   advances are not exposed). Suggest `Hud::measure_text(text, scale) -> [f32; 2]`
   or right/center alignment options. DPI scaling also has to be derived
   manually (`size[1]/900`) because coordinates are physical pixels; a note in
   the skill/API docs with a recommended virtual-resolution pattern would help.

4. **Texture V orientation is a classic porting trap (WebGL/Three.js vs wgpu).**
   Three.js flips textures by default (`flipY = true`), while uploading decoded
   images into wgpu with row 0 at `v = 0` samples them vertically mirrored. This
   was silent for tiling materials and only showed up on signs/posters/atlas
   lighting (e.g. wrong sign row in an atlas strip, wrong archive ceiling
   lightmap). A short note in the shader/asset docs — or a helper for uploading
   WebGL-convention textures — would save hours in migration work.
   Similarly, 3D `Data3DTexture` probe data is *not* flipped, so mixed 2D/3D
   pipelines need explicit handling.

5. **Shader contract ↔ BindGroupLayout synchronization.**
   Adding a new texture (iris pane, sky panorama in water) required editing four
   places consistently: `ShaderContract`, `BindGroupLayout`, `BindGroup`, and
   pipeline layout. The validation errors are good, but a declarative bind group
   schema (used to derive both contract entries and layouts) would be a nice
   quality-of-life improvement.
   - Also worth a skill note: a texture cannot be bound as sampled in a
     bind group and used as the depth attachment in the same render pass scope
     (we had to build a separate frame bind group without the shadow texture for
     the shadow pass).

6. **Custom app hosting DevTools: server ownership is manual.**
   Keeping `web::Server` alive in our `App` struct and recreating `Frame`s on a
   120 ms timer worked, but the docs mainly show `Inspector::update` inside a
   Vela `App`. A minimal "host DevTools without Vela Scene/RenderList" example
   would be valuable (our target is `vela::devtools::Frame` + `Recorder`).

7. **Winit pointer-lock fallback.**
   On macOS, `set_cursor_grab(CursorGrabMode::Locked)` can fail; our
   `Locked.or_else(Confined)` fallback works. Worth mentioning in the Vela
   desktop app docs together with `DeviceEvent::MouseMotion` look control and
   releasing capture on `Focused(false)`.

8. **Asset pipeline scope.**
   Vela's loaders don't (and shouldn't) cover every bespoke offline pack:
   here `.bin.gz` packets with `AL` headers, delta/planar-compressed attribute
   streams, WebP-only texture packs, baked probe volumes and angular atlases.
   Building on `flate2` + `image` + wgpu worked well; the `texture-buckets` /
   `asset-cache` features weren't applicable. `vela::image`-independent design
   is a plus, not a blocker.

9. **Skill organization.**
   The terse reference cards are easy to scan; the `afterlight` example was the
   most useful reference for `winit` + `FramePacer` + `Inspector`. References
   with complete compilable snippets for "custom renderer without Vela Scene"
   would complement the existing `App`/`Scene`-centric examples.


## Vela skill itself (did it help?)

Short answer: the skill helped as a map and checklist, but not as the primary
API reference. A large share of the port was built from the `afterlight`
example and by reading Vela source directly.

What the skill genuinely gave:
- `SKILL.md` routing table was a quick way to know which subsystem to look at
  and what features exist (`devtools`, `shader`, `hud`, `post`, `pacing`).
- `references/devtools.md` gave the exact setup for `Inspector::new(cap)`,
  `web::listen_with_fallback(inspector.hub(), None)`, and the
  `Inspector::update` capture pattern; it saved time figuring out how the HTTP
  server and timeline are owned.
- `references/app.md` plus `references/scene.md` clarified the Vela frame-stage
  model and the basic window/surface lifecycle. The concise cards were fast to
  scan and did not drown the context.

Where the skill was not enough (why the example + source mattered):
- The skill is written for apps that use Vela's `App`/`Scene`/`RenderList`.
  This port needed a custom renderer (`vela::gpu` + own wgpu passes +
  `vela::post` + `vela::hud`). There is no "custom renderer / embed Vela
  subsystems in my own loop" recipe. `scene.md`, `render.md`, `geometry.md`,
  `assets.md` were largely inapplicable, and nothing told us which engine pieces
  are usable standalone.
- `devtools.md` only documents `Inspector::update(&mut App, ...)`. For a custom
  host we had to read `vela-devtools` source to learn `Frame::default()`,
  `Recorder::publish`, `Recorder::pending` and how to answer `Control`/`Edit`
  requests manually. There is no minimal metrics-only host example.
- Missing practical "glue" snippets that every non-trivial app needs:
  `shader::compile_glsl_str` + `ShaderContract` multi-entry compile
  (`#define ENTRY_*`, includes, bind group declarations), `PostProcessor::new` +
  `PostInputs`/`PostFrame` wiring, HDR color format, dynamic uniform offsets,
  `TextureFormat::is_srgb` surface selection, reverse-Z projection helpers.
  We found these by following `examples/afterlight/main.rs` and
  `examples/afterlight/window.rs`, not through the skill references.
- `FramePacer` + winit 0.30 (`ApplicationHandler`, `about_to_wait`, `resumed`
  surface/adapter ordering, mouse grab/`DeviceEvent::MouseMotion`) was copied
  from `examples/afterlight/window.rs`; `gameplay.md`/`app.md` do not show it.
- No troubleshooting section. The pitfalls that cost the most time
  (`PostSettings::bodycam` `min_gain` clamping auto-exposure, texture sampled in
  frame bind group while also used as depth attachment in the same encoder,
  WebGL/Three.js V-flip of 2D textures vs non-flipped 3D probe data,
  shader-contract ↔ bind-group sync) are not mentioned anywhere in the skill.
- The references are very terse (7–26 lines). Good for an overview, but many
  names/signatures were only discoverable by grepping the crates. Links go to
  example/crate names, not to a "how do I..." FAQ.

Suggestion: add to the skill an "engine embedding / custom renderer" path with
one complete compilable example (adapter+surface → custom pipelines →
PostProcessor → Hud → FramePacer/Inspector), a short DevTools-without-Scene
recipe, and a troubleshooting page with the pitfalls above. The existing
`afterlight` example is excellent and should be linked explicitly from
`SKILL.md` as the reference for windowing + pacing + DevTools.

Rating for this task: useful as an orientation map (~30% of the engine-specific
knowledge), while ~70% came from `examples/afterlight/*` and reading
`src/`/`crates/*` directly.

## Measurements (Apple M3, Metal)

- Per-wing geometry: 1.6M–2.3M triangles, 0.8–2.2M vertices; 6 wings total.
- Headless 1280×720 frame submission: ~3–4 ms/frame after shaders/textures are
  uploaded (TAA settled, no present/vsync).
- Windowed 1600×900 startup: ~42 FPS reported by DevTools while settling;
  vsync-paced loop via `FramePacer`.
- `--transition-test` (all 19 arrivals + wrap-around, background loading and
  residency/unloading in headless mode): all 20 transitions passed; cold wing
  loads 2–4 s, cached transitions ~0.95 s.

---

# Appendix: exhaustive list of API details we had to infer or assume

Everything below was either missing from `skills/vela/*` or only discoverable by
reading `examples/afterlight/*`, `src/`, `crates/*` or by hitting runtime
validation errors. Grouped by subsystem; "assumed" means we had no explicit
contract in the skill/docs and verified only empirically.

## 1. Crate setup, features and module paths

- **Feature matrix is not documented in the skill.** We ended up with:
  ```toml
  vela = { path = "../../vela", default-features = false, features = [
      "gpu", "desktop", "hud", "post", "taa", "devtools", "glsl",
  ] }
  ```
  Nothing in `SKILL.md` says that `glsl` (not `shader`) enables
  `compile_glsl_str`, that `taa` is separate from `post`, that `desktop` pulls
  winit/host support, or that `hud`/`devtools` are optional. We read Vela's
  `Cargo.toml` and `examples/afterlight/Cargo.toml` to choose them.
- **Feature-gating of module paths was guessed.** We import
  `vela::gpu`, `vela::shader`, `vela::post`, `vela::hud`, `vela::pacing`,
  `vela::winit`, `vela::devtools`, `vela::diagnostics`, `vela::cloud` directly.
  `vela::winit` being available at the crate root (we did not use
  `vela::devtools::winit`) was discovered by trial; `winit` is re-exported from
  `src/devtools/mod.rs` in the checkout.
- **`vela::cloud::f32_to_f16`** was used to pack per-vertex atlas coordinates as
  half floats. A public module called `cloud` for a scalar bit-conversion helper
  is not discoverable from the skill; we found it in engine source. (We assumed
  it returns the f16 bits as `u16`; worked. `half` crate is an alternative.)
- **`default-features = false` effect** is not explained: `devtools`/`desktop`
  re-exports and `vela::winit` availability depend on the feature set.
- **AGENTS.md guidance vs skill:** AGENTS says always enable `devtools`; the
  skill references do not mention that adding `devtools` changes what is
  linked/re-exported.

## 2. GPU init, device and winit/surface lifecycle

We did not use `vela::App`; we built our own loop. These are the exact calls we
had to reconstruct from `examples/afterlight/window.rs`:

- **Instance + surface**:
  ```rust
  let mut desc = w::InstanceDescriptor::new_with_display_handle(
      Box::new(events.owned_display_handle()));
  desc.flags = gpu::instance_flags();
  let instance = w::Instance::new(desc);
  let surface = instance.create_surface(window.clone())?;
  ```
  We did not know `gpu::instance_flags()` existed or that
  `new_with_display_handle` was required for winit 0.30; copied from the example.
- **Adapter request**: we needed `compatible_surface: Some(&surface)` and had to
  add `..Default::default()` because wgpu 30's `RequestAdapterOptions` has an
  `apply_limit_buckets` field not present in older docs. Skill never states the
  pinned wgpu version (this checkout is wgpu 30.0.2).
- **Device/queue**: `let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;`
  We assumed `gpu::request_device(adapter)` uses default limits/features and
  offers no obvious way to request extra `Features`/`Limits`; our port stayed
  inside defaults (u32 indices, 4096 textures, etc.). If a port needs additional
  features, the documented path is unclear.
- **Surface configuration**:
  - `surface.get_capabilities(&adapter)` → pick a format with
    `TextureFormat::is_srgb()`; example `.context("sRGB surface needed")`.
  - `gpu::pick_present_mode(&caps.present_modes, vsync)` (bool -> present mode).
  - `config.alpha_mode = caps.alpha_modes.first().copied().unwrap_or(Auto)`.
  - `config.desired_maximum_frame_latency = 2` (assumed reasonable; not in skill).
  - Surface must be configured with **our** `renderer.device`, so the sequence
    is window → instance → surface → adapter → Renderer::new(adapter) → surface.configure.
- **Surface acquisition / present**:
  - We matched `w::CurrentSurfaceTexture::{Success|Suboptimal, Lost|Outdated, Timeout|Occluded, Validation}`;
    the variants and handling were copied from example, not listed in skill.
  - `window.pre_present_notify()` before `queue.present(frame)`; assumed required
    order on winit 0.30.
  - `frame.texture.create_view(&Default::default())` per frame.
- **winit version/API**: `vela::winit` is winit 0.30 (`ApplicationHandler`,
  `ActiveEventLoop`, `WindowEvent`, `DeviceEvent::MouseMotion` are winit 0.30
  style; `WindowEvent::MouseInput` no longer carries modifiers, etc.). Skill
  says "winit" without version; old winit 0.29 snippets do not compile.
- **FramePacer exact API** (`vela::pacing::FramePacer`):
  - `new()`, `window_event(&WindowEvent)` **must** be called for every window
    event (we call it at top of `event`), `about_to_wait(&ActiveEventLoop, vsync) -> bool`
    sets control flow and tells whether to draw, `presented(&Window, vsync)` after
    `queue.present`, `starved(&Window)` on Timeout/Occluded.
  - We assumed the `vsync` bool passed to `pacer` must equal what was passed to
    `gpu::pick_present_mode`; not stated in skill.
- **Pointer capture**: `CursorGrabMode::Locked` can fail on macOS; we used
  `.Locked` then `.or_else(.Confined)` fallback, `set_cursor_visible(false)`,
  release on `Focused(false)` and `Escape`; not covered by skill refs.
- **Frame timing**: `Instant` delta clamped to 100 ms ourselves; no Vela helper
  documented for custom loops (only `FramePacer` and `FrameTimes`).

## 3. ShaderContract / GLSL compiler (`vela::shader`)

We compiled all shaders at runtime with `compile_glsl_str`; none of this is in
the skill references beyond "custom materials compile through `vela::shader`".

- **Contract builder methods we discovered / assumed**:
  - `ShaderContract::new("label")`
  - `.uniform(set, binding, "name", StageMask::VERTEX_FRAGMENT, Some(BYTES))`
  - `.uniform_dynamic(set, binding, "name", StageMask::..., BYTES)`
  - `.texture_2d(set, binding, "name", StageMask::FRAGMENT, true /* filterable */)`
  - `.texture_3d(set, binding, "name", StageMask::FRAGMENT, true)`
  - `.depth_texture_2d(0, 1, "shadow_map", StageMask::FRAGMENT)`
  - `.comparison_sampler(0, 2, "shadow_sampler", StageMask::FRAGMENT)`
  - `.sampler(set, binding, "name", StageMask::FRAGMENT)`
  - `.vertex_stream(0, stride, VertexStep::Vertex, &[VertexAttrSpec { location, offset, format }])`
  - `.vertex_entry("surface_vs")` / `.fragment_entry("surface_fs")`
  - `compile_glsl_str(source, &[("frame.glsl", frame_src)], contract)?`
    returning a compiled object with `.create_shader_module(&device, Some("label"))`.
  Exact method names, argument order, the `Option<NonZeroU64>`-like byte size,
  and the `bool` meaning "filterable" came from source/rustdoc, not skill.
- **Multi-entry convention is implicit**: each entry point must be guarded with
  `#ifdef ENTRY_<entry_name>` and Vela injects those defines. We guessed the
  `ENTRY_surface_vs` / `ENTRY_surface_fs` names from the example; skill does not
  explain multi-entry GLSL compilation or that a single `main()` is insufficient
  when `.vertex_entry` and `.fragment_entry` differ.
- **Includes are manual**: no filesystem include path. We pass a
  `&[(&str, &str)]` table with `("frame.glsl", include_str!(...))` matching
  `#include "frame.glsl"` exactly. This is undocumented in the skill.
- **WGSL-side conventions assumed**:
  - `#version 450`, `layout(set=N, binding=M)` and `layout(std140, set=0, binding=0) uniform Frame { ... }`
    must align exactly with contract indices/sets.
  - Separate texture + sampler bindings (`uniform texture2D albedo_tex; uniform sampler mat_sampler;`
    used as `sampler2D(albedo_tex, mat_sampler)`) work; combined `sampler2D` uniforms
    are not the model. We inferred this from examples/source.
  - Fragment MRT: multiple `layout(location=0/1) out vec4 o_color/o_depth;`
    requires matching pipeline color targets; no output declarations in contract.
  - Vela's compiler accepts `gl_VertexIndex` inside `#version 450` fullscreen
    vertex shaders (we used `gl_VertexIndex` for the sky/overlay triangle). Not in
    skill.
  - Depth-value target is not automatically provided: we manually wrote
    `o_depth = vec4(gl_FragCoord.z, 0, 0, 1)` in a second MRT target for
    `PostInputs.depth`. Whether Post expects `gl_FragCoord.z`, linearized view
    depth, or reverse-Z NDC was not documented; we **assumed** `gl_FragCoord.z`
    (reverse-Z NDC per our pipeline) and saw no obvious breakage, but this
    remains unverified against engine docs/source expectations.
- **Contract vs wgpu layout mismatch is not caught at compile time**: the GLSL
  compiles even if the bind group layout has a different sample type, binding
  set, visibility, or dynamic-offset flag; failure appears later as a wgpu
  validation error. We had to hand-keep them in sync (see §4).
- **Vertex attribute formats**: `AttrFormat` variants used:
  `Float32x3`, `Unorm8x4`, `Float32x2`, `Uint32x2`; we matched them to wgpu
  `vertex_attr_array!` entries manually. `VertexStep::Vertex`; no helper to build
  the wgpu vertex layout from `VERTEX_ATTRS`—we maintained both arrays by hand
  and had to remember normalized vs integer types (`Unorm8x4` vs `Uint32x2`).

## 4. Custom wgpu layouts, bind groups, textures, validation pitfalls

These are engine-agnostic wgpu 30 details, but several are exposed by Vela's
design and were not covered anywhere in the skill:

- **Uniform layout alignment**: we hand-wrote std140 `Frame` (464 bytes),
  `Draw` (64), `Wing` (80), `Water` (64), `Overlay` (32), with `#[repr(C)]`
  `Pod/Zeroable` structs and compile-time `size_of` asserts. Nothing shows how to
  compute or verify std140 padding; we had to include explicit padding (`[f32;4]`
  etc.) and pass exact sizes to the contract. A mismatch in the min binding size
  surfaced as runtime wgpu validation.
- **Dynamic offsets**:
  - `has_dynamic_offset: true` must be set in the bind group layout when using
    `.uniform_dynamic`; the contract method name doesn't explicitly say this.
  - We assumed 256-byte offset alignment (`DYNAMIC_STRIDE = 256`) from wgpu
    conventions instead of querying `adapter.limits().min_uniform_buffer_offset_alignment`.
  - Binding a buffer with `BufferBinding { offset: 0, size: BufferSize::new(STRUCT_BYTES) }`
    and then passing dynamic offsets in set_bind_group; order equals dynamic
    uniform declarations. One validation error came from trying to pass `&[]`
    when the bind group expected two dynamic offsets (our field bind group has
    dynamic `draw` + `wing`); we also learned to avoid binding that group at all
    in the shadow pass.
- **Shadow pass usage conflict**: binding the frame bind group (which samples
  `shadow_map`) while also rendering into `shadow_map` as depth attachment in the
  same command encoder produced:
  `Attempted to use Texture ... with conflicting usages. Current usage RESOURCE and new usage DEPTH_STENCIL_WRITE`.
  Fix required a **second frame bind group/layout without the shadow texture**
  (`shadow_frame_bg`/`l_shadow_frame`) and a shadow pipeline layout with only
  group 0. This is a very common custom-renderer trap and is worth a callout.
- **Sampler/texture layout types**:
  - For `comparison_sampler` / `depth_texture_2d` contract entries, the wgpu
    layout must use `SamplerBindingType::Comparison` and
    `TextureSampleType::Depth`; using `Filtering`/`Float` fails at pipeline
    creation. We inferred this mapping from examples/source.
  - For normal textures, `TextureSampleType::Float { filterable: true }`,
    `TextureViewDimension::D2`/`D3`, `multisampled: false`.
- **3D probe textures**: we created `TextureDimension::D3` `Rgba8Unorm` textures
  with `TEXTURE_BINDING | COPY_DST`, uploaded via `queue.write_texture` per
  slice (`bytes_per_row`/`rows_per_image`), bound with a linear filtering sampler.
  `TextureSampleType::Float { filterable: true }` worked for `Rgba8Unorm` 3D on
  Metal; no Vela doc/helper for volume uploads.
- **2D textures**: we wrote CPU mip chains (`build_mips`) manually; `upload_rgba`
  helper is ours. We had to create our own `SamplerDescriptor`s
  (repeat/clamp, linear) and guess anisotropy/mipmap filter settings. No Vela
  sampler/upload helper was referenced by the skill.
- **Texture format/colorspace**: albedo/bake/atlas/overlay textures uploaded as
  `Rgba8UnormSrgb` (hardware sRGB-decode on sample), normal/data as linear
  `Rgba8Unorm`; HDR target `Rgba16Float`, depth-value `R32Float`, depth
  `Depth32Float`, shadow depth `Depth32Float` sampled with comparison sampler.
  The skill does not enumerate expected formats for `PostInputs` or typical
  materials.
- **Vertex/index buffers**: u32 indices always; we did not use 16-bit indices;
  default `max_buffer_size` etc. untouched.
- **Readback**: for headless screenshots we created an `Rgba8UnormSrgb` target
  with `RENDER_ATTACHMENT | COPY_SRC`, copied to a buffer with
  `bytes_per_row` padded to 256 (wgpu requirement), removed padding rows, and
  wrote PNG. None of this is engine API, but it was needed to verify visuals; we
  assumed top-left row order without flipping and matched the browser reference.
- **Fullscreen triangle**: our overlay/sky vertex shader uses
  `vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2)); gl_Position = vec4(p*2.0-1.0, 0.5, 1.0);`
  We assumed this GLSL built-in layout maps to WGSL `vertex_index` and that the
  clip-space Z convention is wgpu's `[0,1]` (we write 0.5 for no-depth overlay /
  sky). Worked, but the clip-space convention wasn't documented in skill.
- **Reverse-Z and projections**: we wrote our own `look_at_rh`,
  `orthographic_rh`, `perspective_reverse_rh` with wgpu depth `[0,1]` and
  reverse-Z `[1..0]`, `depth_compare: Greater`, depth clear 0.0, transparent
  depth write off. The README architecture line ("Reverse-Z [1..0]") was the only
  hint; the skill refs don't mention it. Any mismatch with Vela's post/TAA
  assumptions would be silent, so we assumed our custom projection matrices are
  acceptable inputs to `PostFrame`.

## 5. PostProcessor / PostSettings / TAA wiring

We used `vela::post` directly (not `Renderer`), with these discovered details:

- **Construction & lifecycle**:
  - `PostProcessor::new(&device, output_format, post_settings())` where
    `output_format` must be the surface sRGB format.
  - `post.reset_history()` (TAA) called after construction and on scene teleport
    to avoid trails. We guessed this resets TAA only; it was not documented
    whether it also resets auto-exposure history (repeated resets after teleport
    were not visibly problematic, but uncertain).
  - `post.jitter_uv(size) -> Vec2` and free function
    `post::jitter_projection(projection, jitter_uv)` were discovered by source
    reading; we assumed the jittered projection must be the one used for the
    scene render and passed to `PostFrame.projection`, while `PostFrame.view`
    stays unjittered.
- **Encoding**:
  ```rust
  self.post.encode(
      &queue, &mut encoder,
      PostInputs { color: &hdr_view, depth: &depth_value_view, target, velocity: None },
      PostFrame {
          projection, view, jitter_uv, delta_seconds,
          sun_direction, sun_radiance, sun_radius, exposure,
      },
  );
  ```
  - We assumed `PostInputs.color` is an `Rgba16Float` linear HDR view and
    `PostInputs.depth` is a single-channel `R32Float` view (we used `R32Float`),
    with our second MRT output writing `gl_FragCoord.z`; the expected depth
    encoding (linear view depth vs NDC vs reverse-Z) is not documented in the
    skill. This is one of the biggest "assumed" points.
  - We assumed `PostProcessor` internally manages its own TAA/bloom/tonemap
    targets and resizes to the input/target extent at `encode` time (we didn't
    call any `ensure`/resize on `post`; it worked in headless and startup size;
    window resize path was not separately profiled).
  - We encoded post and then added our overlay/HUD pass to the same
    `CommandEncoder` after `post.encode`, before `queue.submit`; assumed
    `PostProcessor::encode` is safe to chain this way (it worked).
- **Settings fields**: we had to inspect `PostSettings` struct field names to set
  `exposure.middle_grey`, `percentiles`, `min_gain`, `max_gain`,
  `compensation_ev`, `brighten`, `darken`, `bloom.threshold/knee/strength/scatter/anamorphic/levels`,
  `lens.distortion/aberration_px/sharpening/vignette/grain/sun_flare/ghosts`,
  `color.white_balance/lift/saturation/contrast/highlight_chroma`. None are
  enumerated in skill references; we mutated public fields directly each frame
  and assumed `encode` picks them up per frame (it does).
- **Auto-exposure behavior (major undocumented trap)**: see item 1 above.
  Additional assumption: `middle_grey` multiplies `exposure_scale`, while
  `PostFrame.exposure` acts as another multiplier and `compensation_ev` shifts
  before clamping; we derived the clamping behavior from source. There is no
  getter for the currently adapted gain/EV, so calibration required rendering
  screenshots and comparing brightness empirically.
- **Sun flare parameters**: `PostFrame.sun_direction`, `sun_radiance`,
  `sun_radius`, `exposure` units are undocumented. We guessed
  `sun_radiance = sun_color * sun_power * 0.14`, `sun_radius = 0.008` radians-ish,
  `exposure = 1.0`; tuning was empirical. `sun_radius`/radiance semantics would
  benefit from docs.
- **TAA history/jitter**: we assumed `jitter_projection` should wrap projection
  only (`jitter_projection(frame.projection, jitter_uv) * frame.view`), and TAA
  requires the second MRT depth/velocity? `PostInputs.velocity` was set to
  `None`; we did not provide motion vectors. TAA still ran (static camera); we
  did not verify quality under motion because `velocity` semantics are
  undocumented in skill (could be needed for moving-camera trails).

## 6. Hud API

We used `vela::hud::Hud` for all text/HUD; these details were missing:

- **Construction**: `Hud::with_depth_format(&device, output_format, None)`.
  We found this constructor in source; the skill only shows `hud.begin`/`hud.draw`
  in a Vela-App context. The third `Option<TextureFormat>` depth argument was
  assumed to be optional depth format; we passed `None`.
- **Fields/methods used**:
  - `hud.glyphs` is public (`Vec<Glyph>`), we use `.len() > 0` to skip HUD pass.
  - `hud.begin(width, height)` — assumed it clears `glyphs` and sets viewport;
    we call it every frame (worked).
  - `hud.text([x, y], scale, [r,g,b,a], text)` — physical pixels, top-left origin;
    no alignment; `scale` is pixels per glyph texel; we assumed `[u8;4]` colors
    are linear-ish RGBA; contrast looked correct against web reference but color
    space is not documented.
  - `hud.rect([x, y, w, h], [r,g,b,a])` — used for progress bars/backing bands.
  - `hud.draw_without_depth(&device, &queue, &mut pass)` — we render HUD after
    post directly onto the sRGB surface target in a render pass with no depth
    attachment. The need to pass `&device` and `&queue` at draw time (even though
    `Renderer` already owns them) and the existence of a `draw_without_depth`
    variant (vs `draw`/`paint_with`) were discovered in source. Borrowing fields
    works, but the signature is easy to miss.
- **No measurement**: we approximated widths as `8 * scale * chars` for
  right-aligned counters and centering; glyph advances aren't exposed. A
  `measure_text` or alignment API would have avoided magic numbers.
- **DPI**: coordinates are physical pixels; we manually derive
  `u = min(w/1600, h/900)` and offsets for a virtual 1600×900 layout. Skill
  doesn't mention physical-pixel units or DPI handling.
- **No image/photo quads**: `Hud` has no textured rectangle for the approach
  photos or fullscreen fades, so we wrote our own `overlay` pipeline (texture +
  uniform + fullscreen triangle, blend) and rendered it before HUD in the same
  pass. The skill's `ui.md` shows typical HUD usage but not mixing a custom
  fullscreen image pass with `Hud::draw_without_depth`.
- **Colors/blending assumption**: overlay shader and Hud both write to the
  sRGB target with alpha blending; we assumed the target format is sRGB and that
  our overlay alpha/color mix is in linear space while HUD colors are accepted
  as-is. Output matched screenshots, but the intended color-space contract isn't
  documented.

## 7. DevTools without Vela App

`inspector.update(&mut app, dt, capture)` requires a `vela::App` and a `Probe`;
there is no documented custom-loop path. We ended up doing:

- `Inspector::new(120)`; fields `recorder` / `paused` (and `probe`, `previous`,
  `pick_serial`) are public but not mentioned in `devtools.md`; we relied on
  public fields to service requests manually.
- `let server = web::listen_with_fallback(inspector.hub(), None)?;` then store
  `Option<web::Server>`; print `server.addr`; dropping `server` closes listener.
  Default port 53353, fallback ephemeral — documented in skill, worked.
- **Request loop**:
  ```rust
  if let Some(req) = self.inspector.recorder.pending() {
      match req.command {
          Command::Control(action) => { /* update paused, req.reply.send(Ok(json!(...))) */ }
          Command::Edit(_) => { let _ = req.reply.send(Err(anyhow!("edit not supported"))); }
      }
  }
  ```
  Types `Request`, `Command`, `Action` are re-exported via `vela::devtools`, but
  the skill only mentions `Inspector::update`; we read `crates/vela-devtools`
  to learn request reply semantics and that every command should reply.
  `Action::Step` behavior in a custom loop is undefined/not documented; we only
  implemented pause/resume semantics.
- **Publishing**: `Frame::default()` exists (derive Default), and we filled:
  `sample.frame`, `sample.dt_ms`, `sample.wall_ms`, `sample.elapsed_ms`,
  `camera`, `eye`, `clip` (column-major 16 floats), `size`,
  `metrics` via `frame.metric("Arrival", ...)` etc. Skill doesn't state that
  `Frame` implements `Default`, that `clip` is column-major, that `image`/`pick`
  are skipped by serde, or that empty `nodes`/`batches` are acceptable to
  `/api/frame`. We publish every 120 ms whenever the HTTP server exists (no
  `Audience::watched()` check); `/api/frame` worked.
- **No metrics-only mode**: `Inspector::update` assumes a `Probe` capture
  closure; in our custom renderer we don't have Vela `Scene` nodes/batches, so
  `/api/frame` returns `batches: []`, `nodes: []` with metrics only. The schema
  accepts it, but the timeline/scene tools may expect more; a documented
  "metrics-only/custom host" mode or helper would remove boilerplate.
- **`Frame.metric` chaining/lifetimes**: `metric(key, value)` takes
  `impl Into<Value>` and returns `&mut Frame`; we assumed values should be
  numbers/strings and our `f64` FPS is accepted; verified in the JSON response.
- **`Frame.sample` fields unused** (`tick`, `extract_ms`, `render_ms`,
  `capture_ms`, `fixed_steps`, `clamped_ms`, `alpha`, `transforms`, ...): we set
  only wall/dt/elapsed/frame and left the rest at defaults; no docs on which
  fields the timeline UI expects beyond `capture`. `capture` is overwritten by
  `Recorder::publish`.
- **HTTP payload**: `POST /api/frame` with `{"include_nodes":false}` worked;
  `Inspector::update` docs mention `capture`/`probe`, but for custom host we just
  serve the last published frame. `Hub::await_fresh` behavior (waiting for a
  fresh publish) was inferred from source; our 120 ms cadence satisfied it.

## 8. Misc API details / helpers we had to guess

- **`FrameTimes`** (`vela::diagnostics::FrameTimes<120>`): we constructed via
  `Default`, called `.record(Duration)`, and read `.summary().fps`; exact
  methods weren't in skill refs (example uses it). We keep a separate
  `last_frame_ms` ourselves; no per-stage timing API was used.
- **`pollster`**: not mentioned in skill; required to block on
  `request_adapter`/`request_device` from sync context; we added the dependency
  ourselves based on the example.
- **Surface format/sRGB assumption**: we picked the first `caps.formats` entry
  with `.is_srgb()` and passed it to `PostProcessor::new`, `Hud::with_depth_format`,
  and our overlay/composite pipelines. The examples assert sRGB is needed, but
  skill refs don't say what happens on HDR/linear surfaces or where the surface
  format must be forwarded.
- **sRGB/linear texture sampling**: we assumed `Rgba8UnormSrgb` gives hardware
  decode and `Rgba8Unorm` remains linear for normal/bake/volume data. The skill
  asset/render refs don't cover this; for texture uploads we used raw wgpu
  `queue.write_texture`.
- **`bytemuck` Pod/Zeroable uniform structs**: we used `bytemuck` directly; no
  Vela uniform buffer helper or layout macro appears in skill docs.
- **`Mat4` convention**: we used `glam` directly; `clip.to_cols_array_2d()` for
  uniform upload and `(projection * view).to_cols_array()` for DevTools `clip`;
  assumed column-major. `PostFrame.projection`/`view` accept our glam matrices
  directly.
- **`Renderer::with_glsl`/`with_node_material` mentioned in skill** are not what
  we used for a fully custom multi-pass renderer; we compiled shaders manually
  and built all pipelines with raw wgpu. Skill could clarify that these
  convenience constructors are optional and how to mix them with custom passes.
- **`vertex_stream` layout**: we had to make `VERTEX_ATTRS` (wgpu) and
  `SURFACE_ATTRS` (Vela `VertexAttrSpec`) agree on location/offset/format
  manually; no helper to derive wgpu `VertexBufferLayout` from
  `VertexAttrSpec` was evident. We assumed `AttrFormat::Unorm8x4` corresponds to
  wgpu `Unorm8x4`, `Uint32x2` to `Uint32x2`, etc.
- **Shadow comparison sampling**: we wrote GLSL `sampler2DShadow(shadow_map, shadow_sampler)`
  with manual 3×3 PCF and assumed `comparison_sampler`/`depth_texture_2d`
  contract entries map to wgpu `SamplerBindingType::Comparison` / `TextureSampleType::Depth`.
  We also had to pass the texture's sample type/visibility in the layout
  exactly matching the shader; no Vela validation catches this before pipeline
  creation.
- **Texture coordinate V convention (WebGL vs wgpu)**: not Vela API per se, but
  the critical porting detail that the engine/skill never mentions: Three.js
  flips 2D textures on upload (`flipY=true`), so decoding webp top-row-first into
  a wgpu texture and sampling with original UVs produces vertically flipped
  images. This affected signs, posters, block labels, atlas lighting and lookup
  tables; we fixed with `uv = vec2(uv.x, 1.0 - uv.y)` and similar atlas flips.
  3D probe data and sky/cloud panoramas had to be checked separately. Definitely
  worth a "migrating WebGL/Three.js textures" warning in the skill.
- **Texture atlas layout**: our 2D atlas packs (bake/irradiance) are stored in
  WebGL layout (two halves, flipped V); we had to reverse-engineer row/side
  order from the original JS (`atlasUV` × (1, 0.5), sky half vs bounce half).
  Skill assets/render docs do not discuss atlas conventions or compact
  attribute packing; not a Vela bug, but token budget for porting would shrink
  with references to the original asset schemas.
- **`ARGB`/`Bgra` swap etc.**: not needed since we chose sRGB surface format,
  but skill doesn't mention surface format channel order assumptions.
- **GPU adapter info/logging**: `AdapterInfo` Debug display; we printed
  `adapter` details manually; no helper. `gpu::request_device` error context
  uses `anyhow`; we added `.context()`.
- **`App::step` vs own loop**: skill `app.md` only describes Vela App stepping;
  custom loop with `FramePacer` + `Inspector` + our own update/render was
  entirely modeled on `examples/afterlight` and source. A "standalone custom
  renderer" section in `app.md`/`render.md` with exact code would have removed
  most of the bootstrapping guesswork.

## 9. Error-message/symptom notes from the port (useful for troubleshooting docs)

- `BindGroup with 'afterlight field' label 2 expects 2 dynamic offsets. However 0 dynamic offset were provided.`
  → came from calling `set_bind_group(2, ..., &[])` in the shadow pass where the
  shadow pipeline layout only had group 0; solution: do not bind group 2 in
  shadow pass, or use separate layouts.
- `Attempted to use Texture ... with conflicting usages. Current usage RESOURCE and new usage DEPTH_STENCIL_WRITE.`
  → frame bind group sampled the shadow map while the same texture was the
  depth attachment in the same scope; solution: separate frame bind group
  without the shadow texture.
- `GLSL parse error in entry 'sky_vs': Unknown function 'cloud_vault'`
  → our include/function was defined only inside the fragment `#ifdef`; the
  compiler evaluates entries independently and gives line/column diagnostics.
- `request_adapter(...)` compile error `missing field apply_limit_buckets`
  → wgpu 30 `RequestAdapterOptions` requires `..Default::default()` in our
  initializer; version mismatch surprise.
- `PostSettings::bodycam()` `min_gain` clamping made exposure edits look ignored;
  see item 1.
- If a custom texture was bound in a bind group layout with `Filtering` sampler
  but the contract declared a comparison/depth binding (or vice versa), the
  shader compiled and the failure only showed at `create_render_pipeline` /
  `set_bind_group` validation.
- If a texture was declared `filterable: false` in contract but wgpu layout used
  a filtering sampler, pipeline layout validation failed; we kept them aligned.
- `FrameData` size mismatch: our manual `#[repr(C)]` struct was asserted against
  `FRAME_BYTES` to catch std140 padding mistakes early; without the assert wgpu
  reports a generic binding-size error. Worth recommending such asserts in docs.

## 10. What we assumed about Vela's `App` / Scene capabilities (not used)

- We assumed we did **not** need Vela's `Scene`, `Object`, `Camera`, `RenderList`
  or `App` scheduler for a port with custom wgpu render passes. The skill does
  not explicitly bless this; it is implied by the public nature of `vela::gpu`,
  `vela::post`, `vela::shader`, etc.
- We assumed `Inspector.update` is optional and that manual `Recorder` handling
  is supported (all fields public). That worked, but is not documented as a
  supported integration path.
- We assumed there is no built-in mesh/asset importer for our custom offline
  packs and implemented decoding ourselves with `flate2`/`image`/wgpu; skill
  `assets.md` only covers Vela's own asset/bake formats and didn't say whether
  raw mesh buffers/textures are a first-class path or expected to bypass Vela.
  For "port from an arbitrary Three.js app" the ability to bypass Vela loaders
  is essential and should be stated.
- We assumed `vela::gpu::wgpu` re-export is the official escape hatch and stable
  enough to write raw pipelines; references don't explicitly state that.
- We assumed `StageMask`, `AttrFormat`, `VertexStep`, `ShaderContract` are public
  and usable independently of `Renderer`/`NodeMaterial`; discovered by source.
- We assumed `taa` feature only affects `PostProcessor` temporal path; we enabled
  it and left `PostInputs.velocity = None`; motion-vector requirements for
  moving cameras were not documented.
- We assumed `Default` on `Frame` and public `Inspector` internals are stable API;
  both are public in this checkout.
