---
name: vela
description: Build, profile and debug Rust games and applications with VelaEngine. Use for Vela APIs, scene graphs, procedural geometry, lighting, sky/IBL, shadows, PBR, wgpu, GLSL/TSL, post-processing, assets, gameplay, audio, UI and DevTools.
---

**[Public API → feature → guide index](references/features.md)** · [Frame ownership](references/render.md) · [Install](references/app.md#install). `cargo add vela-engine` (lib `vela`, not crates.io `vela`); `cargo install vela-bake`; `examples/…` and `tests/…` are in the crate source (cargo registry cache). Load the card for the current task.

| Goal | Start here | Working example |
| --- | --- | --- |
| New app, systems, fixed ticks | [App & schedule](references/app.md) → [scene, camera, picking, prefabs](references/scene.md) | `examples/studio.rs` |
| Render a Scene | [Choose software, forward or LightingPipeline](references/render.md) | `examples/garden.rs` |
| Light a scene or fix black objects | [Light placement, edits & shadows](references/lighting.md) → [fog, AO, shafts, reflections](references/atmosphere.md) | `examples/volumetrics.rs` |
| Match a lighting profile or sky | [Lux, lumens, EV100, procedural IBL & interiors](references/environment.md) → [post](references/post.md) | `examples/shared/outdoors.rs` |
| Texture a generated world | [PBR](references/materials.md) → [dynamic arrays, mips & growth](references/material-arrays.md) | `examples/shader_lab/textures.rs` |
| Prove a frame was drawn | [Offscreen GPU, HUD & readback](references/capture.md) · [desktop stalls](references/desktop.md) | `examples/atom_sim/readback.rs` |
| Own the render loop, no Scene required | [Embed Vela subsystems](references/embedding.md) → [window, pacing & mouse](references/desktop.md) | `examples/embedded/main.rs`; larger host: `examples/afterlight/window.rs` + `renderer.rs` |
| Build or update a procedural world | [Chunk roots, geometry & live edits](references/procedural.md) → [LOD & instances](references/geometry.md) | `examples/terrain.rs` |
| Import custom data | [Coordinates, UVs & visual comparisons](references/coordinates.md) → [shader contracts](references/shaders.md) | `tests/gpu/packed_vertices.rs` |
| Missing symbol, wrong image, wgpu error | [Features & imports](references/features.md) · [symptom → check → fix](references/troubleshooting.md) | [DevTools & MCP](references/devtools.md) |

## Find an API by task

- Draw → [GLSL, TSL, bind groups](references/shaders.md) · [materials, PBR, IBL](references/materials.md) · [glass & transmission](references/optics.md) · [HDR, exposure, TAA & motion](references/post.md)
- Content → [baking, textures, uploads](references/assets.md) · [streaming & residency](references/streaming.md) · [geometry, instances, LOD & clouds](references/geometry.md) · [animation, skinning & particles](references/animation.md)
- Gameplay → [input & gamepads](references/input.md) · [collision & character movement](references/physics.md) · [events, navigation & replay](references/gameplay.md) · [audio & acoustics](references/audio.md)
- Interface → [bitmap HUD, DPI & alignment](references/hud.md) · [UI, menus, editors & charts](references/ui.md) · [borrowed views & interaction tests](references/editors.md)
- Internals → [storage, time, workers, SIMD & profiling](references/core.md) · [inspect an App or publish custom metrics](references/devtools.md)

Keep `devtools` enabled and connected. Verify a **real draw** after shader or layout changes; `cargo check` cannot validate a GPU pass. For visual work fix the camera, time and settings before comparing captures. Report what was actually rendered, measured or tested.
