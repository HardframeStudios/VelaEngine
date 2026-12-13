# Vela — Vector Engine for Live Agents

A single Rust core crate for a game loop, an object hierarchy and real-time 3D views.
No engine executable, ECS macros or global allocator. The host
owns the clock, OS event loop, device, render passes and submission. Start with
`use vela::prelude::*`. The default build only needs `std` and the f32 subset
of `glam`; the reference repositories in the parent directory are independent.

## See it run

Run these commands inside `vela/` with current stable Rust:

```sh
cargo run --release --features devtools --example atom # native atom + browser inspector + MCP
cargo run --release --features showcase --example reef # interactive reef + performance HUD
cargo run --release --no-default-features --features reef --example reef -- --frames 120 --fish 65536
cargo run --release --example garden                   # garden.ppm: kinetic sculpture + shadows
cargo run --release --example flock -- 120             # flock.ppm: 16,384 instances, timing + LOD stats
cargo run --release --example phases -- 2000 64        # ns/object: animate, update_world, extract, get
cargo run --features gpu --example capture             # capture.ppm: same sculpture on a native GPU
cargo run --features desktop --example studio          # click to highlight, Space pause, Escape quit
cargo test                                             # separate integration test crate
cargo check --no-default-features                      # simulation + extraction only
cargo check --target wasm32-unknown-unknown --features gpu --lib
```

PPM files are binary RGB images (P6). `studio` optionally takes a frame limit,
e.g. `-- 30`. `flock` times simulation and extraction after eight warm-up frames, not
rendering, and draws the final frame once. `software` (default) is useful on CI
and for agents that cannot open windows. `gpu` adds wgpu 30; `desktop` adds
winit on desktop. The native capture example uses blocking readback;
browser hosts must drive wgpu asynchronously and supply their own surface.

## Flight recorder · `devtools`

Start the **native application**, the **browser panel** and the **MCP endpoint** together:

```sh
cargo run --release --features devtools --example atom
```

- **Native window:** Atom runs here, not in a browser. Click geometry
  to pause and send the exact hit to the inspector. Space toggles playback;
  Escape or closing the window stops the host and its server.
- **Interface:** open [http://127.0.0.1:53353/](http://127.0.0.1:53353/).
  This is a tools-only dashboard. It fetches telemetry, not rendered frames.
  Download the selected capture as JSON or request a PNG explicitly. The
  embedded panel needs no JS build, external assets or internet access.
- **MCP:** connect to `http://127.0.0.1:53353/mcp` from an agent, or use
  **MCP URL** in the panel to copy it. All clients share the same running
  scene, recorder and command queue. Don't launch a second process to attach.

`vela-devtools` is a separate, optional workspace crate. Nothing runs just
because a feature is enabled. The single `devtools` feature includes both
browser and MCP support. The Atom and Sun Garden examples start the listener.
Pass `--port 0` to choose a free port, `--headless` for a host with
no window, or `--frames N` for an unpaced benchmark with no window or listener:

```sh
cargo run --release --features devtools --example devtools -- --paused --history 30 --port 7331
cargo run --release --features devtools --example atom -- --frames 90
```

### Inspect a frame

**Space** pauses/resumes, **.** advances one host step, **← / →** browse
retained captures, **End** returns to newest. Click or drag on a graph to
pause and scrub, **Pin** a baseline and open **Changes**. History is read-only:
stepping always advances the live scene, not a historical fork.

- Search with `/` by component, name or ID. Expand the hierarchy or filter
  by culling. A native pick shows the object, triangle, barycentric and world
  coordinates, vertices, normal and area on the captured LOD.
- Inspect local/world transforms, lens, material, mesh/LOD, layers, instance,
  cull reason and inherited vs local visibility. Edit a numeric field or
  toggle visibility to pause and recapture without ticking. Host systems
  can overwrite changes on resume.
- **Frame budget** separates simulation, extraction, rendering and capture
  CPU time from wall intervals (including pacing). FPS and nearest-rank p95
  exclude zero intervals. **Capture trends** compares selectable series at
  their own scales. **Systems** shows priorities, registration sites and
  repeated fixed updates. Draws and geometry bytes describe the selected
  color view, not total VRAM. **Frame** includes custom counters and resources.

### Agent setup

Configure a Streamable HTTP client with the running server URL, for example:

```json
{
  "mcpServers": {
    "vela": { "url": "http://127.0.0.1:53353/mcp" }
  }
}
```

The endpoint accepts JSON-RPC over POST (stateless JSON responses, no SSE
stream). For a stdio-only client, build the example with `--features devtools`
and configure the absolute binary path with arguments `--stdio --paused`.
Add `--web` to also serve both URLs, or `--headless` to omit the window.
Logs go to stderr. EOF stops the stdio host.

The server binds only to IPv4 loopback, checks Host and Origin, and has **no
authentication**. Local processes can read and edit. Use a trusted machine;
never expose this debugging interface in a shipped build.

1. `timeline {}` returns samples, capacity, pause state and native selection.
   Set `limit` to request only the latest N samples. Use
   `control {"action":"pause"}` to freeze before a long inspection. Other
   actions are `step` and `resume`. A capture ID identifies a snapshot, not
   a simulation frame. Edits can produce several captures at the same frame.
2. `scene {"search":"electron","offset":0,"limit":20}` pages through handles.
   Use `inspect {"id":"…"}` for one, `pick {"x":0,"y":0}` for an NDC hit
   (Y up), `screenshot {}` for native PNG image content, or `frame {}` for
   **all** data except pixels. Use `frame {"include_nodes":false}` for a
   compact profiling report without the object list. Read tools other than timeline accept optional
   `capture`; omitted means latest. Evicted IDs report an error.
3. `edit {"id":"…","color":[0.1,0.7,0.4],"metallic":0.8}` applies a
   validated patch to the live generational handle. `diff {"from":1}` reports
   added, removed and changed IDs plus both sets of frame counters. Use
   `tools/list` for every field and range. No arbitrary code or filesystem API.

### Embed in your host

`devtools` does not require `software` or `gpu`. Create an
`Inspector::new(history_capacity)` from `vela::devtools` and keep it on the
owner thread. Retain the `web::listen(inspector.hub(), web::DEFAULT_PORT)?`
guard. It serves both the panel and the `/mcp` endpoint. To add
stdio, pass a cloned hub to `mcp::serve` on a separate thread. Call
`inspector.update(&mut app, dt, |app, probe| { … })` **instead of** `app.step`,
even while paused. Inside that closure extract a fresh `RenderList` and
return `probe.capture(&app.world, camera, &view)`. For custom loops use
`Probe::capture` and `Recorder::publish` directly and service `pending()` on
the host. Never synchronously wait on `Hub::send` from that same thread.

See `examples/devtools/host.rs` for a full integration including `Probe::watch`
for custom component values, `Frame::metric`, extract/render durations and
`Frame::pixels` for top-down packed sRGB. Pixels are optional for the tools;
only PNG export and screenshots require them. Call `inspector.select(x, y)`
with native pointer coordinates in NDC (Y up) to freeze and report a hit.
Use `Probe::watch_resource` for opt-in world resource values. GPU hosts can
call `gpu_metrics` with their renderer and latest
optional pass time; there is no forced readback. Snapshots keep draw streams,
shared geometry handles, object metadata and optional RGB plus cached PNG per
capture. Size history for your scene: the example retains 90 captures, about
85 MiB for RGB alone. Capture scans all objects and registered component
types; reduce history, resolution or sampling rate for large simulations.

## Reef: interactive stress scene

`showcase` combines `reef` with `desktop`. With `reef` alone or `--headless`,
render offscreen on a native GPU at 1280×720 and save `reef.ppm`. No window
system is needed for the offscreen example. Set `--frames N` for a finite run
(default: 120 offscreen, unlimited in a window). The offscreen simulation uses
1/60 s steps, waits for four warm-up frames, then measures all N submissions
through GPU completion. Loading and final readback are outside that interval.
The last stdout line is JSON for agents (`... | tail -1`): `fps` is the
GPU-drained average; visibility, draws and triangles are for the final color
view, with shadow counts separate. `gpu_color_ms` is nullable. Run `--help`
for the switches.

- `--fish N` sets the school population (default 24,576; 0–500,000). The scene
  also has seven rays, 320 outcrops, procedural terrain and a separate 2048²
  sun view. Use `--no-lod`, `--no-shadows`, `--no-hud` to compare workloads.
- Five original OBJ meshes are read from `examples/reef/assets` at startup.
  Pass `--assets DIR` to substitute the same filenames. In a window, **R**
  rebuilds from disk and keeps the old scene if loading fails. **Space** pauses,
  **arrows** orbit/zoom, **L/S/H** toggle LOD/shadows/HUD, **Esc** quits.
- The HUD shows the last 120 wall-clock frame intervals (including startup),
  mean and nearest-rank p95. SIM, VIEW and PREP are current CPU milliseconds
  for simulation, both extractions and renderer preparation. GPU COLOR is the
  latest asynchronous color-pass sample including HUD, not shadow or present;
  `n/a` means pending or unsupported. No per-frame readback wait.
- Visible/culled/LOD are color-view counts. Draws and triangles include the
  active shadow pass but not the HUD. BUFFERS counts allocated geometry and
  instance buffer capacity, **not** total VRAM. STREAM is instance data sent
  this frame. Use the separate GPU-drained FPS line for headless comparisons.

## Opt-in features and WESL

`--no-default-features` leaves only simulation, geometry, and extraction.
`obj` adds `vela::obj::decode(&bytes)` (Wavefront geometry, no external file
access or materials; zero-area faces are dropped when normals are generated); `diagnostics` adds `FrameTimes<N>` and, with `gpu`,
`Renderer::buffer_stats` and `gpu::PassTimer`. `hud` adds GPU ASCII text and
bar rendering. `reef` enables those three features without winit. The `flock`
example runs with no features; it only writes a picture with `software`.

All authored GPU shaders are WESL in `src/shaders`. `gpu` enables the optional
host-only `wesl` build dependency. `build.rs` links modules, tracks imports
and emits WGSL into Cargo's `OUT_DIR`; no shader compiler runs in the game.
`scene.wesl` imports shared lighting and uses `@if(reef)` for a second variant
with moving caustics and underwater light absorption. Both variants coexist;
`Renderer::with_shader` accepts compatible compiled source. `hud.wesl` draws
bit-packed glyphs and graph bars with one instanced triangle strip draw.

## First scene

The examples use `anyhow = "1"` for error propagation. The core returns typed errors.

```rust
use vela::prelude::*;
use std::time::Duration;

fn main() -> anyhow::Result<()> {
    let mut app = App::new();
    let scene = &mut app.world.scene;
    let camera = scene.add("camera").at(3., 2., 4.).look_at(Vec3::ZERO)
        .with(Camera::default()).id();
    let pivot = scene.spawn("pivot");
    let cube = Geometry::cube(1.)?;
    for x in [-0.8, 0.8] {
        scene.child(pivot, "box")?.at(x, 0., 0.)
            .with(Mesh::new(cube.clone(), Vec3::new(0.1, 0.7, 0.45)));
    }
    app.add_system(Stage::Update, move |world| {
        if let Ok(t) = world.scene.transform_mut(pivot) {
            t.rotation = Quat::from_rotation_y(world.time.elapsed().as_secs_f32());
        }
    });
    let mut view = RenderList::new();
    let mut canvas = Canvas::new(640, 360)?;
    app.step(Duration::from_millis(16));
    view.extract(&app.world.scene, camera, 640, 360)?;
    canvas.render(&view, Light::default(), Vec3::splat(0.02));
    canvas.write_ppm(std::fs::File::create("frame.ppm")?)?;
    Ok(())
}
```

- Constructors that can reject their arguments return typed errors:
  `Geometry::cube`, `Geometry::sphere`, `Mesh::with_lod`, `Canvas::new` and
  `ShadowMap::new` return `Result`. Nothing in the crate calls `unwrap` or `expect`.
  Every type, field and function is public, including `vela::store` and the
  scene graph; the doc comment on each struct states the invariants to keep
  when you bypass its methods.
- Right-handed, +Y up, -Z camera forward, radians, linear RGB, vertical FOV.
  `look_at` takes a target in **parent** space. Transforms are local TRS;
  world matrices are affine, retaining shear. `set_parent` keeps local TRS.
- An `Object` is a scene-scoped generational handle, not a pointer. `remove`
  retires its subtree; `take::<T>` removes just one component. Names need not
  be unique. Use `scene.get`, `get_mut`, `iter`, `iter_mut` and `animate::<T>`
  for your own plain Rust data. `Transform` is built into every node: edit it
  through `transform_mut`, not as a separate user component.
- `step` runs Startup once per registered startup system → PreUpdate → bounded
  FixedUpdate ticks → Update → PostUpdate → transform propagation → Extract.
  Within a stage, lower priorities run first, then registration order. The host
  passes a `Duration`; use `Schedule::new` to set tick interval, accepted delta
  cap and catch-up cap (a zero interval disables fixed updates). `FrameStats` separates clamped time and skipped ticks.
  `Time::elapsed` is accepted *frame* time, not fixed simulation time.
- Extract stages should read the scene. `RenderList::extract` rejects dirty
  transforms. Outside `App`, call `capture(&mut scene, camera, width, height)`
  to sync and extract. `pick(ndc)` uses the visible triangles in that snapshot,
  not live scene state. Check the returned handle if the scene changed.

## Plugins and native access

`app.add_plugin(P)` calls `Plugin::build` once per concrete type, including
nested dependencies. Use a system or resource for repeatable instances of the
same type. `add_system_at` and `on` return IDs for `remove_system` and `off`.
Systems can own closures and use `world.resources` for non-`Send` host state.
For borrowed native objects use a typed hook, e.g. with `gpu` enabled:

```rust,ignore
struct Overlay;
impl Hook for Overlay { type Data<'a> = vela::gpu::wgpu::RenderPass<'a>; }
app.on::<Overlay>(0, |_, pass| pass.insert_debug_marker("overlay"));
app.emit::<Overlay>(&mut pass); // invoke inside the host's render pass
```

See `examples/studio.rs` for a full host. `Renderer::prepare` uploads visible
streams and uniforms. Call `draw_shadows` before `draw`, and submit before the
next `prepare` on that renderer. Use an sRGB target and single-sample Depth32Float
cleared to zero (reverse-Z). The light view is an independent orthographic
camera aimed along `-light.direction`; pass `None` to disable shadows.
`shadow_bias` is only a depth offset and may be zero; `frame.radiance.w`
tells a custom shader whether a shadow map is bound. Plugins
can access the actual wgpu buffers, shadow texture view, WGSL, and vertex layouts,
or bypass the renderer entirely via `batches()`, `instances()` and `objects()`.

## Performance boundaries

- Dense per-type columns, slot reuse, iterative dirty subtrees, no full-world
  matrix pass on clean frames. Subtree edits scale with descendants. Removing
  an object visits every registered component type. Sparse indices scale with
  the highest slot used in each column. Structural edits can reorder iteration.
- Extraction scans meshes, rejects by layers, inherited visibility and six
  AABB planes, chooses optional whole-mesh LOD from projected error, then uses
  count/prefix/scatter batching instead of sorting; runs of meshes that share
  geometry skip the batch lookup. `lod_pixels` is a bound, not an estimate: a
  level with object-space error `e` is used only if `e·σ·f·r/z² ≤ lod_pixels`,
  with `σ` an upper bound of the model-view stretch, `z` the nearest depth and
  `r` the farthest distance of the bounds. It is whole-mesh selection, not
  virtual geometry streaming. Geometry identity, not material, determines a draw.
- `examples/phases.rs` is the hot-path benchmark. On the reference machine
  (16,384 LOD spheres) it reports about 5 ns per object for animation, 4 for
  transform propagation, 30 for extraction and 3 for one `Scene::get`.
- Geometry and LOD data are shared. Scratch vectors and GPU instance buffers
  retain capacity. An instance is 80 bytes: three affine rows plus two material
  vectors. Immutable geometry uploads once per renderer and is evicted after
  its last owner drops on a subsequent prepare. Device and allocator policy stay
  with the host; no architecture-specific intrinsics are required.
- Both paths draw opaque, two-sided triangles with GGX direct light, hemispheric
  ambient, emission, optional filtered shadows and tone mapping. A fragment is
  shaded with its normal turned toward the viewer, so the back of an open
  surface is lit from its own side, and ambient does not depend on the sun. CPU and GPU
  sampling differ at edges. No material textures, transparency, physics,
  audio, parallel scheduler or editor is bundled. The software rasterizer is a
  single-threaded reference, not an attempt to outperform a GPU.
