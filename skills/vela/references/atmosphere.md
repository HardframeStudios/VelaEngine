# Fog, shafts, ambient occlusion, contact shadows and SSR

Start from the [lit box](lighting.md). Use defaults or `devtools,lighting,taa`; add `ssr` for reflections. These GPU effects need `LightingPipeline` with **both** `STAGE_HDR` and `settings.hdr.enabled`. Without HDR, the forward fallback strips the depth-based passes. `lighting` compiles `volumetric-fog`, `gtao` and `contact-shadows`; `STAGE_ALL` includes AO and contact but **not** volumetrics or SSR. Test `pipe.settings.stage_enabled(bit)` and the individual effect settings. Use `set_stage`, not wholesale mask replacement.

**Visible sky vs ambient light:** [an IBL probe](environment.md) does not draw a skybox. With active volumetrics the shader evaluates `sky_radiance` and integrates fog on empty pixels. Positive `fog.sun_angular_radius` adds a disk from directional irradiance and procedural sky detail. It also overrides shadow source radius; it isn't a separate sky brightness control.

Without volumetrics, legacy `settings.fog_density > 0` mixes shaded RGB toward the lighting sky color with transmittance `exp(−(distance × density)²)`. It has no sharp near boundary or independent fog tint. For near/far and color start with `FogSettings::stalker_aerial_haze(near, far, color)` and enable the height stage; verify distances rather than assuming linear fog.

## Sunset above the canopy

`sunset-clouds` enables an optional world-direction sky in the existing HDR resolve and `Canvas::render_volumetric`. Enable `STAGE_HEIGHT_FOG` even with zero density. Aim the directional light just above the horizon; set its color and the hemisphere ambient separately from the visible sky.

```rust
pipe.settings.set_stage(vela::lighting::STAGE_HEIGHT_FOG, true);
pipe.settings.fog.sun_angular_radius = 0.014;
pipe.settings.fog.sunset = Some(vela::lighting::SunsetClouds {
    offset: Vec2::new(4.3, 1.7), coverage: 0.57,
});
```

Advance `offset` in cloud cells per simulated second. Coverage 0 keeps a clear sunset; `None` restores the original sky. Radius 0 bypasses both. The deck projects `ray.xz * 2.05 / (max(ray.y, 0) + 0.14)` before wind. A shorter density probe toward the sun lights the edges. This is a distant sky, not a fly-through volume or cloud shadow map. Fog attenuates sky and fading geometry together. Garden starts hovering at 36 m; move to descend, hold Space to climb, P to pause wind, or launch with `--altitude 0` for the trail.

## Start with visible haze

Configure once. First draw with just the height block. Use a near and a distant object; a 300 m visibility range is subtle inside a 3 m room.

```rust
use vela::lighting::{DebugView, FogSettings, STAGE_HEIGHT_FOG, STAGE_GOD_RAYS};
pipe.settings.fog = FogSettings::from_koschmieder_visibility(300., Vec3::new(0.32, 0.44, 0.62));
pipe.settings.fog.layers[0].falloff = 0.08; // thinner with altitude; needed for sunlight from above
pipe.settings.set_stage(STAGE_HEIGHT_FOG, true);
pipe.settings.debug_view = DebugView::FogTransmittance; // white = clear, black = opaque

// Next, restore Lit and look toward an above-horizon sun through shadow casters.
pipe.settings.debug_view = DebugView::Lit;
pipe.settings.fog.sun_angular_radius = 0.012;
pipe.settings.god_rays.intensity = 1.;
pipe.settings.god_rays.max_distance = 120.;
pipe.settings.set_stage(STAGE_GOD_RAYS, true);
```

- `FogSettings::default()` has zero density. The visibility preset starts at `3.912 / max(visibility_m, 1)` with exponential attenuation and `PhaseModel::Schlick { g: 0.65 }`. For each layer `σ(y) = density * exp(-falloff*(y-height))`. `dual_layer_valley(density, height, falloff, droplet_um)` adds a second layer and Mie phase; `stalker_aerial_haze(near, far, color)` uses a linear curve. Leave `settings.fog_density` at 0: that's a separate legacy distance fog when volumetrics are inactive.
- **No shafts?** With height fog, rays use layer densities instead of `god_rays.extinction`. A nonempty homogeneous layer extends to infinity and blocks direct sunlight: use positive falloff with the sun above. For bands of light, check CSM and casters. `steps` controls sampling (4…64); `local_light_steps = 0` skips lamp shafts. The visible solar disk requires an active volumetric stage and positive `fog.sun_angular_radius`. Zero hides the disk but shadow/shaft sampling falls back to the sun's `source_radius`.

## Long views without a fog wall

Use `aerial-perspective` with HDR and `STAGE_HEIGHT_FOG`. No local volumes, grid, shafts or post pass required. Set `fog.curve = FogFalloffCurve::Aerial` and e.g. `fog.max_opacity = 0.8`. Analytic transmission is `T = 1 − max_opacity × (1 − exp(−τ))`, not a hard clamp. Surface luminance retains `T`, chroma `T²`; the sky and scattered light keep their color. Set `start_distance` for a clear foreground. Leave `cutoff_distance = 0` to avoid switching fog off on far objects.

`mip-blur` is independent of fog. Use `settings.hdr.mip_blur = Some(vela::lighting::MipBlur { start: 32., end: 285., max_lod: 1.7 })`. The built-in lit resolve maps axial distance to a fractional level in `[0,2]` (full, half, quarter). Filter display-linear RGB weighted by `min(lod,1)` before reduction; sky and focused pixels contribute zero. Normalize by coverage after trilinear sampling. `None`, invalid ranges, either dimension below 4, debug views and external `linear_output` bypass it. The software path uses `Canvas::render_volumetric`. Garden (`--altitude 36`) batches distant crowns in 48 m world tiles, dropping secondary boughs at a 0.57 m projected error cut. Keep the final sky fade inside the tile wrap distance; blur cannot replace missing geometry.

`mesh-fade`: set `RenderList::mesh_fade` to `Some(vela::view::lod::MeshFade { near_layers: 2, far_layers: 4, start: 124., end: 194., overlap: 36. })`. Keep layer masks disjoint. Garden blends in the tiled forest over 124–194 m and retires individual proxies over 160–230 m, before the 240 m streaming boundary. Allow at least half a tile diagonal for center offsets. Nonzero `lod_fade` reuses the GPU's 32 coverage ranks, split between at most two adjacent levels; zero (software) uses midpoint cuts. Shadow views ignore the handoff. Both the distance ramp and transitions between consecutive color mips use smoothstep.

## Local volumes, weather and froxels

```rust
use vela::lighting::{LocalFogVolume, STAGE_LOCAL_FOG, STAGE_FROXEL_FOG};
scene.add("mist").at(0., 0.6, 0.).scale(Vec3::splat(2.))
    .with(LocalFogVolume::sphere_gaussian(0.25, Vec3::new(0.7, 0.8, 1.)));
pipe.settings.set_stage(STAGE_LOCAL_FOG, true);
// Optional near-field 3D grid. Leave room for the shaft pass beyond it.
pipe.settings.froxel_fog.max_distance = 40.;
pipe.settings.set_stage(STAGE_FROXEL_FOG, true);
```

- Object scale sets sphere radius or box half-extents. Also `sphere_quadratic(density, albedo)` and `box_height(density, falloff, albedo)`. Inspect `DebugView::LocalFogTiles`, `pipe.extractor.telemetry.visible_fog_volumes`. `voxelize_into_froxels` defaults true.
- `WeatherZone` is a **camera-position** modifier, not a visible cloud. Use `WeatherZoneShape::Sphere { radius }` or `Box { half_extents, blend_margin }`, `weight` and overrides for density, color, droplet size or shaft intensity. Screen rain and underwater distortion are [post effects](post.md).
- Froxels integrate the near field; shafts start at their handoff, **not** at the eye. Equal shaft/froxel ranges can erase the separate shaft interval. Inspect `DebugView::VolumetricInscatter`, `active_froxels` and `timings.froxel_fog_ms`. Reduce `z_slices` or increase `tile_pixel_shift` for cost. Small camera motion preserves history; `history_weight = 0.` isolates trails.

## Screen-space detail

| Goal | Controls under `pipe.settings` | Diagnose |
| --- | --- | --- |
| Indirect creases | `STAGE_GTAO`, `gtao.enabled`, `STAGE_BENT_NORMAL`, `gtao.bent_normals` | `DebugView::Gtao` or `BentNormals`. Affects indirect light. `downsample_factor = 2` costs less than 1. |
| Sun contact near a foot | `STAGE_CONTACT_SHADOWS`, `contact.enabled = true`, `contact.num_steps` (8), `contact.ray_length` (0.075 of view depth; meters if `world_space_length = true`) | `DebugView::ContactShadows`. `Mesh::with_contact_shadows(false)` selects `non_casting_intensity` (default 0.3); set that to 0 to eliminate it. No lamp shadows. |
| Reflections | Add `ssr`, `pipe.settings.set_stage(vela::lighting::STAGE_SSR, true);` | `DebugView::Lit` only. One current-frame bounce on opaque surfaces; check `ssr.max_roughness` (0.5), `distance`, `thickness`, `steps` and `strength`. Offscreen misses use environment specular. |

Restore `DebugView::Lit` for SSR and post. Compare identical poses. See `tests/gpu/ssr.rs` and `crates/vela-lighting/src/shaders/god_rays.glsl`.
