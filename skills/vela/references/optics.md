# Optics: dielectrics, transmission & caustics

`Dielectric` turns a node into an analytical closed glass unit sphere: its full world transform (translation, rotation, **nonuniform scale**) is the lens. No mesh, proxy, backface pass or tessellation is needed. Requires `transmission` (adds `gpu` + `hdr` + `vela-optics`); add `rough-transmission` (blurred background taps), `dispersion` (`dispersion` field), `iridescence` (`film_ior`/`film_nm`), `volume-scattering` (`scattering`/`anisotropy`), `transmission-shadows` (directional shadow chord), `caustics` (`focus` + photon splats), or use umbrella `optics` (default-on). Gate list → [features.md](features.md).

```rust
use vela::{
    lighting::{LightingPipeline, STAGE_HDR},
    optics::photons::Receiver, // needs `caustics`
    prelude::*,
};
let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 256);
pipe.settings.set_stage(STAGE_HDR, true);
pipe.settings.hdr.enabled = true; // needs HDR + STAGE_HDR + DebugView::Lit
// pipe.optics.panorama = Some(panorama_view); // equirectangular sky view (e.g. Rgba8UnormSrgb lat/long)
pipe.optics.gain = 1.;           // panorama radiance multiplier (ignored without panorama)
pipe.optics.probe_distance = 5.; // world units sampled along the refracted exit ray
pipe.optics.enabled = true;      // extract lenses
let glass = Dielectric {
    ior: 1.52,
    roughness: 0.08,             // >0 needs `rough-transmission` for blurred transmission
    dispersion: 1.8,             // needs `dispersion`: 20 / Abbe number
    film_ior: 2.1, film_nm: 385., // needs `iridescence`
    focus: 0.5,                  // needs `caustics`: fraction of direct flux redirected
    ..Default::default()
}.attenuate(Vec3::new(0.57, 0.88, 0.98), 2.); // linear RGB transmittance at 2 units
scene.add("lens").at(0., 1., 0.).scale(Vec3::splat(0.4)).with(glass);
// Optional horizontal caustic receiver:
pipe.optics.receiver = Some(Receiver { y: 0., resolution: 96, albedo: 0.24 }); // needs `caustics`
```

- Material defaults: `ior=1.5`, `transmission=1`, `roughness=0`, `absorption=Vec3::ZERO`, `casts_shadow=true`, `focus=0`, `dispersion=0`, `film_ior=1.35`, `film_nm=0`, `scattering=0`, `anisotropy=0`. Clamps: `ior` 1..4, `transmission` 0..1, `roughness` 0..1, `dispersion` 0..20, `film_ior` 1..4, `film_nm` 0..10000, `anisotropy` -0.95..0.95.
- `attenuate(color, distance)` sets Beer–Lambert absorption `-ln(clamp(color, 1e-6..1)) / max(distance, 1e-6)` in inverse world units (absorption is not a tint). Public `absorption` uses the same units; `extinction()` = absorption + scattering; `direct()` = `transmission * (1 - R)^2`, `R = ((ior-1)/(ior+1))^2` with `ior` clamped to 1..4. Nodes with non-finite or singular transforms are skipped.
- Behaviour: the nearest surface samples one pre-lens HDR snapshot along the exit ray (`probe_distance`, clamped ≥0); there is **no recursive lens-on-lens refraction**. Exit rays outside the viewport sample the panorama or hemisphere `Light` sky/ground; internal reflections are bounded to four boundary exit tests (TIR continues inside) and scattering is single-scatter, not multiple-scatter. Opaque geometry in front still occludes the lens, and the lens is drawn after opaque geometry, before transparents/post.
- Activation: only visible nodes (`slot_visible_world`) in component order; active only when `settings.hdr.enabled && settings.stage_enabled(STAGE_HDR) && settings.debug_view == DebugView::Lit` and at least one lens, panorama or procedural sky exists. `pipe.optics.enabled = false` stops lens extraction only; clear `panorama` and `sky` as well to disable the whole pass. Works with or without the post chain; with post, optics runs before post; without HDR/Lit view it is inactive. Diagnostics: `pipe.optics.lenses` (scene lenses), `visible` (GPU lenses this frame), `photons`, `focusing`, `active`.
- Sky inputs: `pipe.optics.panorama = Some(view)` is an equirectangular sky view (as in `examples/optics/cosmos.rs`) used for background, reflections and offscreen exits; `pipe.optics.sky = Some(vela::optics::gpu::SkyPass { pipeline, group })` renders a procedural reverse-Z-far background while the panorama still supplies reflections/offscreen rays (`examples/optics/horizon.rs`). Without either, `environment()` falls back to `Light` sky/ground. `pipe.optics.gain` scales only the panorama.
- Transmission shadows (`transmission-shadows`): directional sun only. The **first 16 visible casters in component order** with `casts_shadow == true` get a flattened shadow row (world-to-unit sphere + extinction/direct); `casts_shadow=false` skips the slot. Use it to let glass tint/attenuate direct sunlight; set false for decorative beads (see `examples/optics/cosmos.rs`). No point/spot transmission shadows.
- Caustics (`caustics`): set `pipe.optics.receiver = Some(Receiver { y, resolution, albedo })` (`y` = horizontal receiver height, `resolution` clamped 4..256 and rounded up to a multiple of 4, default 64; `albedo` 0..1). Only visible casters with `casts_shadow && focus > 0` (at most 16) trace photons; requires sun `direction.y > 0` and non-zero radiance. `focus` ∈ 0..1 diverts that fraction of direct transmitted flux out of the direct shadow into photon splats. Per-lens tracing runs in parallel on `workers` via `trace_wide` (AVX2 8 lanes / 4-wide otherwise); results land in `pipe.optics.photons` (cleared each frame) and `focusing`. Only exit rays hitting the receiver at `t > 0` (finite, downward) contribute; TIR/aperture misses are rejected. Set `receiver = None` to stop tracing/splatting. Receiver is planar; there is no recursive/offscreen caustics.
- Tuning and cost: per-pixel lens quads pay the transport loop (up to 4 boundary tests), `rough-transmission` adds 12 background taps, `dispersion` repeats transport for red/blue, `iridescence` adds thin-film math, `volume-scattering` adds a phase term; caustics cost `O(resolution²)` photons per focusing lens. Reduce cost by fewer/smaller visible lenses, `roughness: 0.`, disabling unused optics features at build time, `casts_shadow: false`, `focus: 0.` or `receiver: None`, and lowering `Receiver::resolution`. Toggle `pipe.optics.enabled` for lens A/B; inspect `pipe.optics.visible.len()`/`photons.len()`; benchmark `examples/optics/main.rs --benchmark`, tests `tests/gpu/optics.rs`.
- Limits: a dielectric is an isolated closed sphere (arbitrary shapes/meshes are not lenses), no lens-on-lens recursion, no multiple scattering, max 4 internal exit tests, first 16 directional shadow casters, caustics only from directional sun to one horizontal plane. Separate post-processing glass/refraction effects live in [post.md](post.md); PBR/IBL in [materials.md](materials.md); lights in [lighting.md](lighting.md); renderer wiring in [render.md](render.md).
- Low-level custom renderer: `vela::optics::{Dielectric, Lens, GpuLens, gpu}`; `Lens::new(world, material) -> Option<Lens>`, `lens.shadow(sun, redirect)`, `lens.gpu(clip) -> Option<GpuLens>`, then `gpu::Renderer::new(&device, size).encode_targets(device, queue, encoder, &frame, Inputs { ... }, visibility)` with `gpu::Frame`/`Inputs`; helpers `gpu::pipeline`, `gpu::image`, `gpu::draw_targets`. Reference `examples/optics/main.rs` (`SceneOptics`) and `crates/vela-optics/src/shaders/optics.glsl`.
