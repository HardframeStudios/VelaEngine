# Symptom → first check → fix

Reproduce in one small scene on the same adapter and enabled features. Capture the first error with pass, group and binding labels. Change one thing, then run the failing draw or control again.

| Symptom | First check and action |
| --- | --- |
| Module or method missing; “two different types” | Inspect `cargo tree -e features -i vela-engine` and `cargo tree -d`. Use [Vela's re-exports](features.md), not a second wgpu/winit/glam version. For `Mat4::look_at_rh` use [the camera helpers](embedding.md). |
| Window opens but doesn't draw, or stays capped | Separate redraw, acquisition, submission and present. Check `FramePacer.hidden` even when uncapped. [Surface recovery](desktop.md) · [Offscreen capture](capture.md). |
| `FnOnce` not general enough on overlay | Annotate `encoder: &mut w::CommandEncoder` at [closure creation](capture.md). |
| Panel lifetime error, lost edits or drag moves camera | Check [borrowed views, command order and capture](editors.md). |
| Textures change after adding a material | Trace [entry IDs, layer indices, mip order and capacity](material-arrays.md) across the replacement. |
| Fill disappears or sky stays flat with IBL | An [environment](environment.md) replaces hemisphere lighting, not background pixels. Zero gain is different from uninstalling. |
| Clear color only | Verify camera faces −Z in local space, transforms synced, layers visible, indices/winding, near/far, reverse-Z clear 0 + Greater. Temporarily draw unlit geometry. [Scene](scene.md). |
| Sun works, lamp doesn't | `gpu::Renderer` and `Canvas` don't apply clustered lamps. Check [LightingPipeline](lighting.md), stage, light grid, radius, spot direction and `visible_local_lights` before raising intensity. |
| No fog, rays or reflections | Compiling a stage doesn't enable it. Check [stage bits, HDR, density and debug view](atmosphere.md); `STAGE_ALL` excludes volumetrics and SSR. |
| Dark room, inverted poster, wrong sign row | Show unlit atlas tile IDs first. Check [texture orientation](coordinates.md) once, separately for image and volume. |
| GLSL helper missing or contract mismatch | Inspect **each entry's** preprocessed source and include names. Match stage visibility, set, binding, type, location, stride and host bytes. [Derive layouts](shaders.md) rather than duplicating them. |
| “expects 2 dynamic offsets … 0” | Supply offsets in ascending dynamic binding order, even for offset 0, or remove the unused group bind. Check payload size vs aligned stride. [Uniform rings](shaders.md). |
| `RESOURCE` conflicts with `DEPTH_STENCIL_WRITE` | Remove the shadow sampler/view from the **writing pass's** group and layout. Sample in a subsequent pass; no second encoder required. |
| Post absent or depth binding rejected | In Scene mode check HDR + `DebugView::Lit`. In custom passes supply filterable HDR and a matching **float color** reverse-depth texture, not a depth attachment. [Post inputs](post.md). |
| Grey target appears ignored | Fix exposure manually (`middle_grey = 0.`), disable flare/bloom and check midtones. Restore auto and test for a gain floor/ceiling. [Exposure math](post.md). |
| TAA swims, smears after teleport | Jitter raster once, give post unjittered matrices and matching UV displacement, reset history on cuts. Separate motion blur from TAA. |
| HUD disappears, scene erased, clicks offset | Draw after post, Load the same target, match depth mode. Convert logical and physical coordinates once. [HUD](hud.md) · [input](input.md). |
| Frame endpoint works but controls time out or Step freezes | Retain server; pump pending requests even while paused. Step advances once **and** stays paused. Publish before replying. Empty nodes are expected for a [metrics-only host](devtools.md). |
| Offscreen works, live output differs | Check actual present format, post history, overlay path, dimensions, camera, clock and resize. A headless draw doesn't test surface presentation. [Comparison checklist](coordinates.md). |
