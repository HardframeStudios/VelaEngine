# Fog, shafts, ambient occlusion, contact shadows and SSR

Start from the [lit box](lighting.md). Use defaults or `devtools,lighting,taa`; add `ssr` for reflections. These GPU effects need `LightingPipeline` with **both** `STAGE_HDR` and `settings.hdr.enabled`. Without HDR, the forward fallback strips the depth-based passes. `lighting` compiles `volumetric-fog`, `gtao` and `contact-shadows`; `STAGE_ALL` includes AO and contact but **not** volumetrics or SSR. Test `pipe.settings.stage_enabled(bit)` and the individual effect settings. Use `set_stage`, not wholesale mask replacement.

**Visible sky vs ambient light:** [an IBL probe](environment.md) does not draw a skybox. With active volumetrics the shader evaluates `sky_radiance` and integrates fog on empty pixels. Positive `fog.sun_angular_radius` adds a disk from directional irradiance and procedural sky detail. It also overrides shadow source radius; it isn't a separate sky brightness control.

Without volumetrics, legacy `settings.fog_density > 0` mixes shaded RGB toward the lighting sky color with transmittance `exp(−(distance × density)²)`. It has no sharp near boundary or independent fog tint. For near/far and color start with `FogSettings::stalker_aerial_haze(near, far, color)` and enable the height stage; verify distances rather than assuming linear fog.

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

Restore `DebugView::Lit` for SSR and post. Compare identical poses. See `examples/volumetrics_sim/scene.rs`, `examples/garden.rs`, `tests/gpu/ssr.rs` and `crates/vela-lighting/src/shaders/god_rays.glsl`.
