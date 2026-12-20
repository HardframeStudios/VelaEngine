# Post-processing: HDR → exposure → display

Choose **one** owner per view. `post` brings `gpu,hdr`; `taa` adds temporal AA. `PostSettings::default()` enables filmic grading, bloom, auto exposure and (with `taa`) feedback 0.9. `bodycam()` adds blur (180° shutter), distortion, grain and grading; `rain()` and `underwater()` add screen effects, not [world fog](atmosphere.md). Use `linear()` to diagnose the input without those effects, metering or TAA.

Camera **EV100** isn't a multiplier. For a physical profile, [normalize lights and exposure together](environment.md). Raising camera EV100 by one halves the manual multiplier; raising `compensation_ev` by one doubles it.

## With a Scene

```rust
// Once on a LightingPipeline, not on gpu::Renderer:
pipe.enable_post(vela::post::PostSettings::default());
// Every frame:
pipe.post_delta_seconds = dt.as_secs_f32();
pipe.render(&queue, &mut scene, camera, &target)?;
```

`STAGE_HDR`, `settings.hdr.enabled` and `DebugView::Lit` must all hold. The pipeline supplies exposure `settings.exposure * settings.hdr.exposure`, scene sun, motion and jitter. Do not jitter extraction or run a second tone mapper. Switching cameras resets history; origin rebase drops reprojection but preserves exposure. After teleporting the **same** camera, call `if let Some(post) = &mut pipe.post { post.reset_history(); }`.

## With your own renderer

Use an sRGB output view and leave `settings.color.gamma = 1.`; the attachment applies the display transfer. Inputs are **single-sample** and share the scene extent. Allocate once, resize on extent change:

```rust
use vela::{gpu::wgpu as w, post::{self, PostFrame, PostInputs, PostProcessor, PostSettings}};
let mut post = PostProcessor::new(&device, format, PostSettings::default());
let hdr = post::graph::image(&device, "radiance", extent, false);
let z = post::graph::image_with_format(&device, "reverse Z", extent, false, w::TextureFormat::R32Float);
```

1. Output linear unexposed `Rgba16Float` to location 0. Write reverse-Z as **float color** to location 1 (`R32Float`, clear 0). For raster meshes use `gl_FragCoord.z` with the matching projection. A `Depth32Float` test attachment (clear 0, compare Greater) is **separate**; it cannot occupy this float texture binding. For ray hits with positive forward distance `d`, finite perspective near `n`, far `f`, use `n*(f-d)/((f-n)*d)`; sky = 0. Not ray length, not linearized depth.
2. Keep ordinary projection `projection` and view `view`. Draw with the jittered transform, then end the scene pass. For procedural rays subtract `jitter_uv` from top-left screen UV **instead** of jittering a matrix.

```rust
let jitter_uv = post.jitter_uv(extent);
let raster_clip = post::jitter_projection(projection, jitter_uv) * view;
// Upload raster_clip, encode scene into hdr + z, end pass. target is a distinct final view.
post.encode(&queue, &mut encoder, PostInputs {
    color: &hdr, depth: &z, velocity: None, target: &target,
}, PostFrame {
    projection, view, jitter_uv, delta_seconds: dt.as_secs_f32(), exposure: 1.,
    ..Default::default()
});
```

3. `PostFrame` takes **unjittered** matrices. For flare also provide `sun_direction` (toward sun), linear `sun_radiance` and angular `sun_radius` in radians. Record once per submitted frame, then [draw HUD](hud.md) with Load and submit. Post manages its internal targets. Rebuild for a changed output format. `reset_history()` invalidates pose and meter, not allocations or the glass clock.

## Exposure appears stuck

The meter uses a center-weighted log-luminance histogram, trimming tails (`percentiles` default 5–95%). For metered log luminance `EV`:

- `target = clamp(middle_grey * 2^(-EV), min_gain, max_gain)`. Default grey 0.18, range **0.125…8**, including `bodycam()`. Gain approaches target in log space, fraction `1-exp(-rate*dt)` (`brighten`/`darken`); use seconds, not milliseconds.
- At luminance 8, grey 0.18 requests 0.0225 and grey 0.5 requests 0.0625. Both hit the same floor. Lower **min** for bright rooms, raise **max** for dark ones. Don't tune both blindly.
- `middle_grey = 0.` disables auto gain (1). Scene multiplier is `gain * max(frame.exposure, 0) * 2^clamp(compensation_ev,-16,16)`. **Manual compensation is outside the meter clamp**; filmic compression and clipping can obscure its effect. Compare a midtone patch at 0 and −1 EV with fixed camera, fresh history and bloom/flare off, then restore auto and let it settle. Inspect `crates/vela-post/src/{gpu.rs,shaders/meter.glsl,shaders/composite.glsl}`. No CPU gain getter is required for this test.

## Ghosts, blur and resolution

- `feedback = 0.` or no `taa` → no jitter/history resolve. Set `temporal.shutter_degrees = 0.` to isolate blur. `velocity: None` uses camera/depth reprojection, not object animation. External motion overrides it: XY = **current − previous** unjittered UV including camera, Z = expected previous reverse depth for moving geometry. `motion-vectors` + `temporal.motion_vectors = true` exports generated RGBA16F via `post.motion_vectors()`; external velocity suppresses generation. Not a prerequisite for TAA.
- `temporal-upscaling`: set `render_scale`, use `post.render_extent(display)` for inputs and jitter; keep display aspect and full-size target/HUD. `dynamic-resolution`: set `settings.dynamic_resolution`; `LightingPipeline` uses GPU timestamps, not CPU/vsync intervals. Custom hosts drive `post.resolution.update(display, config, gpu_ms)` before sizing; `None` for unavailable data.
- Built-in AgX: `settings.color.agx = Some(AgxLook::Base)` (or `ColorGrade::with_agx`, looks `Base`, `Punchy`, `VeryLowContrast`..`VeryHighContrast`, or `Custom { contrast, saturation, power }`) runs pure-ALU Rec.2020 AgX inside the final composite pass, replacing `filmic` while keeping TAA, metering, and bloom strictly scene-linear HDR. V4 asset color management (`asset.color_management()`) applies via `cm.apply(&mut post.settings)`.
- Custom display transform: `post.set_display_transform(Some("return color / (1.0 + color);"))?` installs a GLSL body (`vec3 color`, `vec2 uv`) **inside the final composite pass** after TAA, metering, bloom, and linear grading and before grain and gamma, replacing built-in filmic/AgX so only one display transform runs and preserving history/adaptation on hot-swap. `None` restores built-in mapping.
- Pre-chain mapping: `post.set_pre_tonemap(Some("return radiance / (1.0 + radiance);"))?` runs before TAA, metering, and bloom (start from `linear()` to avoid double grading). `None` removes it.
