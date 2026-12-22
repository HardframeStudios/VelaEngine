# Post-Processing: Exposure, Bloom, TAA, AgX & Custom Hooks

Features: `post` (`gpu,hdr`), `taa`, `temporal-upscaling`, `dynamic-resolution`, `motion-vectors`.
`use vela::post::{AgxLook, ColorGrade, PostFrame, PostInputs, PostProcessor, PostSettings};`

## Math & Invariants

- **Exposure:** `target = clamp(middle_grey * 2^(-EV), min_gain, max_gain)` (default `0.125..8.0`); adapts by `1 - exp(-rate * dt_sec)`; `middle_grey = 0.` fixes `gain = 1`. Scene scale = `gain * max(frame.exposure, 0) * 2^clamp(compensation_ev, -16, 16)` (compensation is **outside** meter clamp). Leave `pipe.settings.exposure = 1.` when post is active.
- **Linear grade:** `c' = max(0, (sat * diag(wb) * mixer * contrast) * c + lift + 0.18 * (1 - contrast))`. **`bodycam()` sets `lift=(0.012,0.014,0.018)` + `contrast=1.06` → intentional cool black floor `(+0.0012, +0.0032, +0.0072)`. Use `PostSettings::bodycam_dark_interior()` for pitch-black indoor corridors (exact `[0,0,0]` black floor + zero `glass.{fog_tint, ambient_glint}`).**
- **Pass order:** `[pre_tonemap]` → `[TAA]` → `[meter]` → `[shutter]` → `[bloom]` → `composite` (distortion → water/glass UV → CA → sharpen → exposure → bloom → water/flare/glass → 3×4 grade → vignette → **`display_transform` | `agx` | `filmic`** → grain → gamma).
- **Standalone depth:** must be float-color `R32Float` reverse-Z (clear `0`; ray dist `d` → `n*(f-d)/((f-n)*d)`, sky `0`), **not** `Depth32Float`. `PostFrame` takes **unjittered** matrices; call `post.reset_history()` on cuts.

## `PostSettings` Defaults & Presets

```rust
// default():
//   temporal:   { feedback: 0.9(taa)|0., clip_sigma: 1.35, shutter_degrees: 0., max_radius_px: 24., max_taps: 13, motion_vectors: false }
//   exposure:   { middle_grey: 0.18, percentiles: [0.05, 0.95], min_gain: 0.125, max_gain: 8., compensation_ev: 0., brighten: 1.6, darken: 4. }
//   bloom:      { threshold: 0.95, knee: 0.5, strength: 0.12, scatter: 0.8, anamorphic: 0., levels: 6 }
//   lens:       { distortion: 0., aberration_px: 0., sharpening: 0.15, vignette: 0., grain: 0., sun_flare: 0.24, ghosts: 0.35 }
//   color:      { mixer: IDENTITY, white_balance: ONE, lift: ZERO, saturation: 1., contrast: 1., gamma: 1., filmic: true, pbr_neutral: false, highlight_chroma: 0., peak_white: 1., agx: None }
//   glass:      { condensation: 0., droplets: 0., refraction_px: 9., speed: 1., fog_tint: (0.41,0.49,0.57), ambient_glint: 0.27 }
//   underwater: { amount: 0., tint: (0.016,0.165,0.214), absorption: (0.083,0.032,0.019), refraction_px: 2.8, caustics: 0.42 }
// linear():  feedback=0, middle_grey=0, bloom.strength=0, lens=zeros, filmic=false, pbr_neutral=false, agx=None (note: inherits Glass::default(); zero fog_tint/ambient_glint if enabling droplets indoors)
// bodycam(): shutter=180, lens={0.155, 1.35, 0.28, 0.42, 0.032, 0.52, 0.7}, wb=(1.045,1,0.953), lift=(0.012,0.014,0.018), sat=0.9, contrast=1.06
// bodycam_dark_interior(): bodycam() with lift=ZERO, glass.fog_tint=ZERO, glass.ambient_glint=0.0
// rain(): bodycam + droplets=0.82, condensation=0.48, wb=(0.935,1,1.09) | underwater(): bodycam + amount=0.9, sun_flare=0.1, ghosts=0
// Indoor dark rooms: set glass.fog_tint = Vec3::ZERO / glass.ambient_glint = 0.0 and underwater.tint = Vec3::ZERO / underwater.caustics = 0.0 so wet-lens & underwater scatter stay dark with zero scene light!
// Helpers: ColorGrade::with_daylight(kelvin /*4000..25000*/, tint /*±0.05*/); ColorGrade::default() / ColorGrade::with_pbr_neutral() / ColorGrade::with_agx(AgxLook::{Base,Punchy,VeryLowContrast..VeryHighContrast,Custom{contrast,saturation,power}})
// V4 asset: if let Some(cm) = asset.color_management() { cm.apply(&mut post.settings); }
```

## Standalone Wiring & Custom Hooks

```rust
let mut post = PostProcessor::new(&device, format, PostSettings::default());
let hdr = post::graph::image(&device, "hdr", extent, false);
let z = post::graph::image_with_format(&device, "z", extent, false, w::TextureFormat::R32Float);
let jitter_uv = post.jitter_uv(extent);
let raster_clip = post::jitter_projection(projection, jitter_uv) * view; // render scene into hdr + z
post.encode(&queue, &mut encoder, PostInputs { color: &hdr, depth: &z, velocity: None, target: &target },
    PostFrame { projection, view, jitter_uv, delta_seconds: dt.as_secs_f32(), exposure: 1., ..Default::default() });
// Precompiled WGSL hooks (zero runtime `glsl` needed — build.rs can depend on `shader-contracts` with ZERO `wgpu`! Use `post::contracts::{pre_tonemap_contract, display_transform_contract, post_shader_include_dir, pre_tonemap_glsl_source, display_transform_glsl_source}`):
post.set_display_transform_wgsl(Some(DISPLAY_WGSL))?; // auto-invalidates cached plans; or set_display_transform_module[_with_layout](...)
post.set_pre_tonemap_wgsl(Some(PRE_WGSL))?;           // or set_pre_tonemap_module[_with_layout](...)
// Dynamic custom `set = 1` bind group updates (zero plan rebuild): post.set_display_transform_bind_group(Some(bg)); post.set_pre_tonemap_bind_group(Some(bg));
// CMOS shadow-toe grain & custom uniform params: `Lens { grain_model: GrainModel::CmosShadowToe, shadow_grain, chroma_grain, .. }`, `PostSettings::user_params: [[f32; 4]; 4]` (visible as `frame.user_params[4]` in hooks), `post-serde` derives `Serialize`/`Deserialize` on all settings, and `PostProcessor::time` wraps cleanly at `TIME_WRAP_PERIOD = 4096.0`.
// Runtime GLSL hooks (require `glsl` feature; `None` restores built-in):
post.set_display_transform(Some("return color / (1.0 + color);"))?; // inside composite (vec3 color, vec2 uv); keeps TAA/meter history!
post.set_pre_tonemap(Some("return radiance / (1.0 + radiance);"))?;  // before TAA/meter/bloom
```
- **Dynamic resolution telemetry (`dynamic-resolution`):** `ResolutionController` tracks `min_scale_observed`, `max_scale_observed`, `frames_at_min_scale`, `ms_at_min_scale`, `total_frames`, `resize_count`, `rolling_scale_range()` (16-frame window), and `reset_stats()` (compares config via bit-equality so NaN configs never reset). Pair with `PassTimings::{frame_ms, active_ms, elapsed_ms, extent, reallocated}` (`StageTimers::poll`).
