# Lighting & post-processing

- No adapter → `software`: `let mut c = Canvas::new(w,h)?; c.render(&mut scene,camera)?; c.write_ppm(out)?;` (top-down sRGB). Headless ≠ software. GPU forward → `vela::gpu::Renderer`; advanced → `LightingPipeline` (`gpu,lighting`, add `post`).

```rust
use vela::{lighting::LightingPipeline, post::PostSettings, prelude::*};
scene.add("sun").at(3., 5., 2.).with(DirectionalLight::new(Vec3::ONE, 3.).with_shadows(true));
let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
pipe.enable_post(PostSettings::bodycam()); // once per view
// each frame, target: wgpu::TextureView
pipe.post_delta_seconds = dt.as_secs_f32();
pipe.render(&queue, &mut scene, camera, &target)?;
```

- Sun points position → target; radius rad. `lighting` includes cascades/cache, GTAO, clustered point/spot lights, contact shadows, volumetric fog. `optics` → `scene.add("lens").scale(radii).with(Dielectric::default());` (transformed unit sphere, **no mesh**, no recursive refraction).
- HUD/readback → `render_with` overlay, same submission. Streaming/skinning → `capture_view` → `render_captured*`; no transform edits between.
- Post missing? HDR stage + `hdr.enabled` + `DebugView::Lit` required. sRGB target → γ=1. Teleport same camera → `post.reset_history()`. Optional `motion-vectors` (ΔUV=current−previous, no jitter), `ssr`, `temporal-upscaling`, `dynamic-resolution`.
