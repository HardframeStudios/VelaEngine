---
name: vela
description: >-
  Build, debug, or optimize Rust games, 3D/2D applications and simulations with
  VelaEngine (Cargo package `vela-engine`, library `vela`). Use for Vela API
  lookups, feature selection and compile errors as well as scene graphs, App
  scheduling, desktop or WebGPU hosts, LightingPipeline, materials, GLSL/TSL,
  animation, physics, particles, water, audio, input, HUD and UI. Use also for
  `vela-bake` asset conversion, `.vela`, `.vanim` and `.vaud` files, streaming,
  `vela-web` and Vela DevTools HTTP/MCP inspection. Skip unrelated wgpu projects,
  other engines such as Bevy or Fyrox, and the unrelated `vela` package on crates.io.
license: Vela Public License 1.0 (see repository LICENSE)
compatibility: Rust 2024; native or wasm32 WebGPU
---

# Vela

`use vela::prelude::*;` imports the scene and runtime. The host supplies time, input and presentation. `App` runs systems on a `World`; the `Scene` holds transforms and typed components. A camera selects a `RenderList` for drawing and picking. Rendering is optional.

Choose the references needed for the task. Feature names below refer to `vela-engine` unless a different package is named.

## Host and state

- [Features](references/features.md) — Cargo defaults, minimal builds, imports
- [App](references/app.md) — frame order, fixed ticks, resources, hooks and plugins
- [Scene](references/scene.md) — objects, hierarchy, extraction, picking, prefabs and rebasing
- [Coordinates](references/coordinates.md) — projection, depth, screen pixels, UVs, normals and cubemaps
- [Core](references/core.md) — component columns, workers, timing and profiling
- [Desktop](references/desktop.md) — winit, surfaces, pacing and preview loops
- [Web](references/web.md) — wasm32 host, WebGPU, input and loading
- [DevTools](references/devtools.md) — inspection, MCP, edits, gizmos and headless screenshots

## Geometry and assets

- [Geometry](references/geometry.md) — primitives, procedural surfaces, instancing, LOD and cluster DAGs
- [Assets](references/assets.md) — bake, load and instantiate scenes, textures and lightmaps
- [Streaming](references/streaming.md) — asynchronous loading, residency budgets and page requests

## Rendering

- [Render](references/render.md) — software canvas, forward renderer, pipeline preparation and errors
- [Lighting](references/lighting.md) — lit pipeline, methods, lights, shadows, baked light, neural effects and debug views
- [Materials](references/materials.md) — PBR parameters, transparency and mapping
- [Material arrays](references/material-arrays.md) — buckets, map IDs, uploads, edits and height maps
- [Environment](references/environment.md) — IBL probes and environment slots
- [Atmosphere](references/atmosphere.md) — fog, clouds, occlusion, reflections and HDR mips
- [Optics](references/optics.md) — transmission, lenses and caustics
- [Post](references/post.md) — exposure, grading, temporal history, motion and resolution
- [Shaders](references/shaders.md) — GLSL, TSL node materials, contracts and reflection
- [Embedding](references/embedding.md) — custom wgpu passes, screen targets and bindings

## Simulation and interaction

- [Animation](references/animation.md) — clips, blending, skinning, morphs and root motion
- [Physics](references/physics.md) — queries, collision, dynamics, joints, fracture and crawlers
- [Fluids and water](references/fluids-water.md) — simulation, surfaces, ripples and GPU passes
- [Particles](references/particles.md) — sand, CPU/GPU particles and sprites
- [Input](references/input.md) — action bindings, gamepads and orbit cameras
- [Gameplay](references/gameplay.md) — events, navigation, replay and inference
- [Audio](references/audio.md) — voices, spatial sound, effects and output
- [HUD](references/hud.md) — immediate text, shapes, images and panels
- [UI](references/ui.md) — retained widgets, layout, controls and charts
