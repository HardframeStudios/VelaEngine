# Fog, screen-space effects and HDR blur

Enable the Cargo feature **and** `pipe.settings.set_stage(bit, true)`. The setter masks uncompiled stages. GPU rendering needs `gpu`. `STAGE_ALL` omits volumetrics and SSR; `STAGE_ALL_WITH_VOLUMETRICS` still omits SSR.

## Fog and clouds

- `height-fog` adds `STAGE_HEIGHT_FOG`: both height layers start at zero density. Set a layer density for global haze. Height fog alone does not scatter local lights. `aerial-perspective` adds `FogFalloffCurve::Aerial` (luma × T, chroma × T²).
- `volumetric-fog` also adds `STAGE_LOCAL_FOG`, `STAGE_GOD_RAYS`, `STAGE_FROXEL_FOG`. `LocalFogVolume` needs the local bit and has independent density. Node scale sets radius or half-extents. Froxel injection also needs `voxelize_into_froxels` and the froxel bit.
- `WeatherZone` blends camera-proximity overrides with any active volumetric stage. God rays have separate extinction (default 0.012). `local-shadows` lets GPU god rays and froxels sample spot and point shadows.
- `FroxelFogConfig`: `tile_pixel_shift` 3–5 (default 4), `z_slices` 16–128 (64), `max_distance` 160, `history_weight` 0–0.96 (0.90). Reduce distance indoors and history weight for trails. Phase anisotropy clamps to ±0.85; high positive values suppress flashlight backscatter.
- `sunset-clouds`: set `fog.sunset = Some(vela::lighting::SunsetClouds { offset: Vec2::ZERO, coverage: 0.5 })`, positive `sun_angular_radius` and a volumetric stage. Offset is in cloud cells (absolute components ≤65536). Both fields must be finite. Zero coverage retains sunset glow.

## Screen-space stages

- Forward+ disables GTAO, bent normals and contact shadows. The HDR-disabled fallback masks these and all volumetric stages. Inspect `DebugView::{Gtao, BentNormals, ContactShadows}`.
- `gtao`: `STAGE_GTAO` and `STAGE_BENT_NORMAL`. `max_screen_fraction` is a viewport-width fraction (default 0.085), not metres. Default downsample factor 2, 3 slices, 4 steps per slice.
- `contact-shadows`: `STAGE_CONTACT_SHADOWS` normally needs sun radiance above 1e-6. Default length 0.075, screen space, 8 steps.
- `ssr`: `STAGE_SSR` is independent of fog density. Default distance 32, thickness 0.25, max roughness 0.5, 24 steps.

## Mip blur and mesh fade

`mip-blur`: `settings.hdr.mip_blur = Some(vela::lighting::MipBlur { start: 32., end: 285., max_lod: 1.7 })`. Distance blur uses three levels and clamps `max_lod` to `[0,2]`. Debug views and linear output bypass the distance resolve.

With active HDR and lit linear output, blur allocates no pyramid below 4 pixels on the shorter axis, three levels at 4–15 and five at 16+. Clear `mip_blur` to let `HdrBlurMips::{Off, Manual, AfterEffects}` control scheduling independently.

`mesh-fade` needs no HDR. Set `list.mesh_fade = Some(vela::view::lod::MeshFade { near_layers, far_layers, start, end, overlap })` with disjoint layer masks.
