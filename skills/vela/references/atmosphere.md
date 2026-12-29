# Atmosphere: Fog, Froxels, God Rays, GTAO, SSR, Sunset Clouds & Mip Blur

Features (`hdr` required except `mesh-fade`): `height-fog`, `volumetric-fog`, `aerial-perspective`, `mip-blur`, `sunset-clouds`, `gtao`, `contact-shadows`, `ssr`, `mesh-fade` (no `hdr` needed).

## Invariants

- `STAGE_ALL` excludes fog & SSR (`settings.set_stage(bit, true)` + nonzero density required). `STAGE_HEIGHT_FOG` alone does not scatter local lights (enable `STAGE_FROXEL_FOG` and/or `STAGE_GOD_RAYS`).
- Froxel HG `g` clamps `[-0.85, 0.85]` — high `+g` suppresses backscatter on camera-aligned flashlights; shrink `froxel_fog.max_distance` indoors and lower `history_weight` to cut trails. `gtao.max_screen_fraction` is a **viewport-width fraction**, not meters.
- With `local-shadows`, both froxel fog and god rays sample `local_shadow_array` for local spot/point shadow shafts (no per-light volumetric gain knob).

## Config Structs & Defaults (`pipe.settings.*`)

Custom GPU fog blocks must match `volumetric_layouts::GpuFogUniform` (std140, 240 bytes). At byte 32, `curve_and_sky_dissolve.xy` holds the curve ID and clamped sky dissolve. `inscatter_params` starts at byte 48.

```rust
// Stage bits: STAGE_{HEIGHT_FOG, LOCAL_FOG, GOD_RAYS, FROXEL_FOG, GTAO, BENT_NORMAL, CONTACT_SHADOWS, SSR}
FogSettings         { curve: Exponential /* | Gaussian | Linear | Aerial */,
                      layers: [HeightFogLayer { density: 0., height: 0., falloff: 0.08 }; 2],
                      inscatter_color: (0.42, 0.54, 0.72), start_distance: 0., cutoff_distance: 0., max_opacity: 1.,
                      sky_dissolve: 0., sky_max_distance: 600. /* INFINITY = no limit */, sky_fade_start: 0., sun_angular_radius: 0.,
                      sun_inscatter_intensity: 0.85, sun_inscatter_start: 4., phase: JendersieDeonMie { droplet_diameter_um: 12. },
                      #[cfg(feature="sunset-clouds")] sunset: Option<SunsetClouds> }
FroxelFogConfig     { tile_pixel_shift: 4 /*3..=5*/, z_slices: 64 /*16..=128*/, log_z_scale: 16., max_distance: 160. /* up to 1e6; near fog fades past ~1e4 */,
                      history_weight: 0.90 /*0..0.96*/, multi_scatter_octaves: 2, multi_scatter_attenuation: 0.5,
                      multi_scatter_contribution: 0.5, multi_scatter_eccentricity: 0.65, tricubic_upsample: false }
GodRayConfig        { intensity: 0.85, max_distance: 150., steps: 24, extinction: 0.012, local_light_steps: 8 /*0..=16*/, depth_sigma: 0.025 }
GtaoConfig          { enabled: true, bent_normals: true, downsample_factor: 2, slice_count: 3, steps_per_slice: 4,
                      max_screen_fraction: 0.085, thickness_fraction: 0.25, reject_power: 2., spatial_filter: true }
ContactShadowConfig { enabled: true, ray_length: 0.075, world_space_length: false, num_steps: 8,
                      compare_tolerance_scale: 2.0, casting_intensity: 1.0, non_casting_intensity: 0.3 }
SsrConfig           { distance: 32., thickness: 0.25, max_roughness: 0.5, strength: 1., steps: 24 }
```

## Analytic Haze, Clouds, Mip Blur & Local Volumes

- **Aerial perspective (`aerial-perspective`):** `STAGE_HEIGHT_FOG` + `fog.curve = FogFalloffCurve::Aerial`, `T = 1 - max_opacity * (1 - exp(-τ))`, luma × `T`, chroma × `T²`.
- **Sunset clouds (`sunset-clouds`):** `fog.sunset = Some(SunsetClouds::default())`; advance `offset` in cells/sec (distant sky deck, `coverage = 0` keeps sunset glow).
- **Mip blur & HDR blur mips (`mip-blur`):** `settings.hdr.mip_blur = Some(vela::lighting::MipBlur { start: 32., end: 285., max_lod: 1.7 })`. Distance-fog resolve blur is bypassed on debug views, `linear_output`, or dim `< 4`, **but** setting `mip_blur = Some(...)` in `linear_output` mode still allocates the 5-level HDR pyramid. Control HDR blur mip timing via `settings.hdr.blur_mips = Some(HdrBlurMips::{Off, AfterOpaque, AfterEffects, Manual})`.
- **Mesh fade (`mesh-fade`):** `RenderList::mesh_fade = Some(vela::view::lod::MeshFade { near_layers, far_layers, start, end, overlap })` (disjoint layer masks).
- **Fog heights:** `HeightFogLayer::height` is an altitude of the world (`Scene::origin[1]` + local Y); leave it alone after `scene.rebase_origin`.
- **Sphere clouds (`clouds` + `height-fog`):** `LightingPipeline` applies height-fog haze, sun transmittance, and aerial perspective to GPU `SphereCloud` passes from the validated `GpuFogUniform` (with separate fog-free entry points when fog is off; froxel haze is not applied to clouds).
- **Local volumes:** attach `LocalFogVolume` / `WeatherZone` nodes + enable `STAGE_LOCAL_FOG`. Isolate AO/contact via `DebugView::{Gtao, BentNormals, ContactShadows}`.
