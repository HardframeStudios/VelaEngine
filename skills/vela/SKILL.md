---
name: vela
description: Build, port, profile and debug Rust apps or games with VelaEngine (HardframeStudios/VelaEngine). Use for Vela APIs, Three.js migration, scenes, lighting and shadows, custom wgpu rendering, GLSL/TSL, post-processing, assets, gameplay, audio, UI and DevTools.
---

**Pick the owner of the frame first.** Load the linked card for the current step, not the whole directory. Paths like `examples/…` are relative to the app's [Vela checkout](https://github.com/HardframeStudios/VelaEngine) (often `vendor/vela`). Use that revision's `Cargo.toml` and API, not crates.io's unrelated `vela`.

| Goal | Start here | Working example |
| --- | --- | --- |
| New app, systems, fixed ticks | [App & schedule](references/app.md) → [scene, camera, picking, prefabs](references/scene.md) | `examples/studio.rs` |
| Render a Scene | [Choose software, forward or LightingPipeline](references/render.md) | `examples/garden.rs` |
| Light a scene or fix black objects | [Lights, shadows & debugging](references/lighting.md) → [fog, AO, shafts, reflections](references/atmosphere.md) | `examples/volumetrics.rs` |
| Own the render loop, no Scene required | [Embed Vela subsystems](references/embedding.md) → [window, pacing & mouse](references/desktop.md) | `examples/embedded/main.rs`; larger host: `examples/afterlight/window.rs` + `renderer.rs` |
| Port Three.js/WebGL or custom packs | [Porting & visual comparisons](references/porting.md) → [shader contracts](references/shaders.md) | `tests/gpu/packed_vertices.rs` |
| Missing symbol, wrong image, wgpu error | [Features & imports](references/features.md) · [symptom → check → fix](references/troubleshooting.md) | [DevTools & MCP](references/devtools.md) |

## Find an API by task

- Draw → [GLSL, TSL, bind groups](references/shaders.md) · [materials, PBR, IBL](references/materials.md) · [glass & transmission](references/optics.md) · [HDR, exposure, TAA & motion](references/post.md)
- Content → [baking, textures, uploads](references/assets.md) · [streaming & residency](references/streaming.md) · [geometry, instances, LOD & clouds](references/geometry.md) · [animation, skinning & particles](references/animation.md)
- Gameplay → [input & gamepads](references/input.md) · [collision & character movement](references/physics.md) · [events, navigation & replay](references/gameplay.md) · [audio & acoustics](references/audio.md)
- Interface → [bitmap HUD, DPI & alignment](references/hud.md) · [UI, menus, editors & charts](references/ui.md)
- Internals → [storage, time, workers, SIMD & profiling](references/core.md) · [inspect an App or publish custom metrics](references/devtools.md)

Keep `devtools` enabled and connected. Verify a **real draw** after shader or layout changes; `cargo check` cannot validate a GPU pass. For visual work fix the camera, time and settings before comparing captures. Report what was actually rendered, measured or tested.
