# GLSL & TSL

Choose **one** material at renderer setup. TSL and GLSL both target `scene_contract()` → WGSL → wgpu.
```rust
use vela::{gpu::Renderer, shader::NodeMaterial};
let mat = NodeMaterial::standard().color_node(|c| c.base_color * 0.8);
let renderer = Renderer::with_node_material(&device, format, 1024, &mat)?;
```
- GLSL (`gpu` ⇒ `glsl`) instead → `Renderer::with_glsl(&device, format, 1024, source, &[("lighting.glsl", lighting)])?`. `source` = shader text, `lighting` = text for `#include "lighting.glsl"`. Template: `vendor/vela/examples/shader_lab/orbital.glsl`.
- Keep `#version 450`, `ENTRY_depth`, `ENTRY_vertex`, `ENTRY_fragment`; deform depth + color identically. Contract error → match set/binding, location/type, stride, stage visibility + host packing. Row = `i_row & 0x03ffffffu`.
