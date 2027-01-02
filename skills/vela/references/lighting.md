# Scene lighting

`vela::lights` components need no feature. `Canvas` and `gpu::Renderer` use a sun and hemisphere fill. Use `LightingPipeline` with `gpu,clustered-lights` for local lights. `lighting` includes clustering, CSM, shadow caching, HDR, GTAO, contact shadows and volumetrics but **not** `gpu`.

## Frame (`gpu,lighting`)

```rust
use vela::{lighting::LightingPipeline, prelude::*};

let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 1024);
scene.add("sun").at(4., 7., 3.)
    .with(DirectionalLight::new(Vec3::new(1., 0.94, 0.84), 3.2).with_shadows(true));
scene.add("spot").at(-3., 4., 2.)
    .with(SpotLight::new(Vec3::ONE, 30., 12., 0.5, 0.3).with_target(Vec3::ZERO).with_shadows(true));
pipe.render(&queue, &mut scene, camera, &target)?;
let stats = &pipe.extractor.telemetry;
```

- Sun direction toward source = `normalize(position - target)`; default target origin, angular radius 0.00465 rad. Radiance = color × intensity. Hemisphere diffuse blends ground to sky by `(1 + normal.y) / 2`.
- `PointLight::new(color, intensity, distance)` uses positive distance as culling radius. At distance 0 and default decay 2, radius = `clamp(sqrt(100 * max(color) * intensity), 1, 500)` for nonnegative inputs. `SpotLight::new` adds outer **half-angle in radians** and penumbra fraction. A spot without a target follows node −Z.
- `RectAreaLight::new(color, intensity, width, height)` emits along local −Z. `area-lights` enables analytic integration; otherwise it approximates a spot. Radiance = color × intensity / (π × area). Automatic radius adds the scaled half-diagonal.
- `spot-cookies`: `spot.with_cookie_map(layer)` selects a layer of `pipe.set_spot_cookies(Some(view))`. Supply mips. `local-shadows`: shadows also require `with_shadows(true)`. `pipe.settings.local_shadows.budget` defaults to 8, maximum 32. A point needs six slots; spot and rectangle need one each.
- Changing `settings.csm.shadow_layers`, `lod_scale` or `lod_fade_scale` invalidates cached shadow pages. A fade scale of zero selects a single LOD. Inspect `stats.visible_local_lights`, `active_cascades`, `local_shadow_slots`, `local_shadow_renders` and `local_shadow_cache_hits` with the corresponding features.

## Opaque rendering

Select `pipe.settings.render_method` from `RenderMethod::all_available()`. Tune `pipe.settings.render_config.hybrid` or `.forward_plus`. Read the path actually taken from `pipe.renderer.render_stats`.

- `RenderMethod::Hybrid` (default) resolves a reverse-Z visibility buffer. `render-hybrid` permits 8×8 compute tiles. Automatic selection prefers fragment resolve on discrete GPUs. Active baked light or an installed surface shader can force fragment resolve.
- `RenderMethod::ForwardPlus` (`render-forward-plus`) shades clustered lights directly into HDR. Default `z_prepass = true` uses depth equality in the shading pass. `msaa_samples` accepts 1 (default) or 4. God rays at 4 samples read the multisampled depth, or a prepass of half the size on AMD and without `z_prepass`; `ForwardPlusState::reads_msaa_depth` switches between the two to compare them.
- To prewarm before switching, finish `pipe.renderer.prepare_method(method)` with `.build()` on native or `.compile().await` in a browser. Restore `settings.debug_view = DebugView::Lit` before evaluating effects.

## Linear HDR cameras and effects

```rust
let mut scope = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 512, 512, 1024, pipe.scene_gpu.clone());
let hdr = scope.render_hdr(&queue, &mut scene, scope_cam, [512, 512])?;
```

Share geometry, not camera history. Install materials and environment per pipeline. Rebind sampled `hdr.view` when `hdr.generation` changes. Composite in `render_captured_with_effects` before post.

- The `effects` callback can call `draw_crawlers_hdr` (`gpu-crawlers`), `draw_decals_hdr` (`decals`), `draw_water_hdr` (`hdr-water`) and `draw_liquid_hdr` (`hdr-liquid`). Cache bindings from `pipe.screen_views()` by `generation` and `hdr_generation`.
- `contact-filter`: install `pipe.renderer.contact_filter = Some(Box::new(|encoder, screen| { /* … */ }))`. It runs after contact shadows, before lighting. Read `screen.contact_view` (1 = lit) and write back in a separate pass.

## Baked light (`baked-light`)

After `asset.instantiate`, use the returned objects in asset order. Load each map layer before rendering. For `instantiate_with_lod_options`, pass `&made.resolved` and `&made.plan` instead.

```rust
let light = std::sync::Arc::new(std::mem::take(&mut asset.light));
pipe.baked.load_map(&device, &queue, (&light, 1), layout, &mip_levels)?;
let groups = asset.attach_light(&mut scene, &light, &objects, &Default::default())?;
```

- All baked LODs of a mesh use maps or all use vertex data. Use `virtualized_lit` for baked virtual geometry. `AlphaMode::{Blend, Glass}` require `hdr-transparency` and draw the source mesh.
- `SUN` replaces live diffuse sun, not specular. `SKY` replaces diffuse environment light. `LOCAL` adds to live lamps. A zero-weight active layer still replaces light and uses memory; remove the layer to restore live lighting.
- `vela::lighting::baked::BakedGroup::set_weight(layer, weight)` uses one-based IDs and returns false for inactive layers. GTAO and contact shadows keep their own switches. Check `RenderError::BakedLight` on incompatible HDR state or data.

## Surface shader (`surface-shader`)

In Hybrid HDR visibility resolve, one function per renderer can edit opaque surfaces, including virtual geometry and SSR hits. No transparent, shadow or depth passes. `SurfaceDetail::App(id)` stores a `u8` ID in the metalness slot: set material metalness to zero. The shader may write final metalness. Use explicit LOD; derivatives are unavailable. `texelFetch` on `vis_tex` (`x == 0u` is sky) and `vis_depth_tex` at `ivec2(gl_FragCoord.xy)` reads the visibility buffer.

```rust
use vela::lighting::{gpu_surface::SurfaceInputs, surface_shader::SurfaceShader};
let shader = SurfaceShader::compile(include_str!("rug.glsl"))?; // glsl
pipe.renderer.set_surface_shader(Some((&shader, SurfaceInputs { params: params.clone(), maps, sampler })));
mesh.surface_detail = SurfaceDetail::App(0);
queue.write_buffer(&params, 0, bytes);
```

```glsl
layout(std140, set = 2, binding = 20) uniform Params { vec4 dirt; } app;
layout(set = 2, binding = 21) uniform texture2DArray app_maps;
layout(set = 2, binding = 22) uniform sampler app_sampler;
Surface app_surface(Surface s, uint id) {
    float m = textureLod(sampler2DArray(app_maps, app_sampler), vec3(s.p.xz, 0.0), 0.0).r;
    s.base.rgb = mix(s.base.rgb, app.dirt.rgb, m);
    return s;
}
```

Supply a uniform buffer ≥16 bytes and filterable D2Array view. Reinstall when resources change; pass `None` to remove. `VELA_APP_MATERIAL`, `VELA_APP_INDIRECT`, `VELA_APP_SUN`, `VELA_APP_CLOUD_LIGHT` and `VELA_APP_AIR` enable resolve-wide hooks independent of mesh ID.

## Neural fog (`npu`)

Call `let status = pipe.enable_neural_lighting(Default::default())?;` once. It enables height, local and froxel stages. Use ordinary HDR frames with `LocalFogVolume` and scene lights. `NeuralLighting::update_hz` defaults to 30; 0 uncaps updates.

Package ONNX Runtime or set `ORT_DYLIB_PATH`. `Auto` can return `NeuralStatus::Fallback(reason)` and keep native GPU fog. Select `vela::onnx::Target::Npu` to require the endpoint and propagate load errors.
