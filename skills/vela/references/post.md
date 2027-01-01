# Post-processing (`post`)

`pipe.enable_post(PostSettings::default())` installs the integrated HDR chain. Use one `PostProcessor` per camera. Reset history on cuts with `post.reset_history()`.

## Passes and exposure

Pre-tonemap hook → TAA → meter → shutter → bloom → composite. Composite applies lens effects, exposure, bloom, grading and vignette before display conversion, then grain and gamma. Display precedence: custom → AgX → PBR Neutral → filmic → passthrough.

- Integrated `PostFrame.exposure` is `settings.exposure * settings.hdr.exposure`. Set both to 1 when post owns exposure. Meter target = `clamp(middle_grey * 2^(-EV), min_gain, max_gain)`; defaults 0.18, 0.125, 8. Adaptation factor = `1 - exp(-rate * dt_seconds)`.
- Final gain = `meter_gain * max(frame.exposure, 0) * 2^clamp(compensation_ev, -16, 16)`. `middle_grey = 0` fixes meter gain at 1 but a positive `lens.sun_flare` still requests metering.
- `PostSettings::linear()` disables the look, automatic gain, bloom and temporal feedback. `bodycam()` lifts blacks; `bodycam_dark_interior()` zeros lift, glass fog tint and ambient glint. `rain()` and `underwater()` build on the bodycam look.
- Configure `ColorGrade::default().with_agx(AgxLook::Punchy)`, `.with_pbr_neutral()` or `.with_daylight(kelvin, tint)`. `post-serde` adds settings serialization.

## Standalone frame

Supply unexposed filterable HDR color, matching single-sample texture-bindable reverse-Z depth (`Depth32Float` or `R32Float` values, clear 0), and a **distinct** display attachment matching `format`. Jitter the raster projection, not the frame matrices.

```rust
use vela::{gpu::wgpu as w, post::{self, PostFrame, PostInputs, PostProcessor, PostSettings}};

let mut post = PostProcessor::new(&device, format, PostSettings::default());
let hdr = post::graph::image(&device, "hdr", extent, false);
let z = post::graph::image_with_format(&device, "z", extent, false, w::TextureFormat::R32Float);
// Per frame: render scene color and reverse depth values into hdr and z.
let jitter_uv = post.jitter_uv(extent);
let raster_clip = post::jitter_projection(projection, jitter_uv) * view;
// Encode scene passes with raster_clip here, then:
post.encode(&queue, &mut encoder,
    PostInputs { color: &hdr, depth: &z, velocity: None, target: &target },
    PostFrame { projection, view, jitter_uv, delta_seconds: dt.as_secs_f32(),
                exposure: 1., ..Default::default() });
```

- `taa` gives default temporal feedback 0.9. `temporal-upscaling` adds `render_scale` (default 1, clamped 0.5–1, ignored without active TAA). Use `post.render_extent(display)` for raster targets and jitter; retain display aspect.
- `dynamic-resolution` adds `dynamic_resolution` (default `None`). Without GPU timestamps the integrated controller stays at its upper bound. Inspect `ResolutionController::rolling_scale_range()` and `PassTimings` before adjusting scale.
- `motion-vectors` adds `Temporal.motion_vectors`. External velocity overrides generated export: unjittered current minus previous UV, previous reverse depth, validity.

## Hooks

`set_pre_tonemap(Some("return radiance;"))?` and `set_display_transform(Some("return color;"))?` take GLSL function bodies (`glsl`); `None` restores built-ins. `PostSettings::user_params` supplies four `vec4` lanes as `f.user_params`. Pre-tonemap replacement discards targets and resets history; display replacement preserves history.

For precompiled modules use `set_*_wgsl` or `set_*_module`. Group 1 needs `set_*_module_with_layout(Some(&module), Some(&layout))` before `set_*_bind_group(Some(group))`. Subsequent group swaps need no module replacement.
