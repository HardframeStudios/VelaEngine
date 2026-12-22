# GLSL `#version 450`, `ShaderContract` & Naga Rules

Features: `shader` (`ShaderContract`, `StageMask`, `ShaderError`, `tsl`), `glsl` (`compile_glsl_{str,file}`, `preprocess_{file,str}[_with_includes]`, `define_enabled`, `compile_preprocessed`), `gpu` (`create_bind_group_layout`, `create_{checked_}shader_module`, `wgpu_attr_format`), `packed-vertices`.

## Invariants & Naga GLSL 450 Dialect

- **Author custom GPU shaders in GLSL `#version 450` (or TSL) via `ShaderContract`, never raw WGSL.** `LightingPipeline` has no per-mesh custom shader (use [embedding.md](embedding.md) `render_captured_with_effects` or `gpu::Renderer::with_glsl`).
- **Naga strictness:** cast `uint i = uint(gl_VertexIndex);` + `1u`/`2u` before bitwise ops (mixed `int`/`uint` fails Validation); use `gl_VertexIndex`/`gl_InstanceIndex` (not `ID`); lowercase `inversesqrt`, `clamp(x, 0.0, 1.0)` (no `saturate`); avoid identifiers `near`, `far`, `packed`.
- **Depth binding rule:** `.depth_texture_2d` rewrites to `Depth` (pair with `.comparison_sampler` + `texture(sampler2DShadow(t,s), vec3(uv,ref))`, rewritten to `textureSampleCompareLevel` with LOD `0`). For raw `texelFetch(depth_tex, px, 0).r` use **`.texture_2d(..., false)`**; for uint buffers use `utexture2D` + **`.utexture_2d(...)`**.
- **Unit-test runtime shaders:** `compile_glsl_str` is unchecked by `cargo check`; add a `#[test]` calling `compile_glsl_str` for every runtime shader.
- **Shadow hazard & dynamic offsets:** never bind a depth target as sampled in the pass writing it; pass one offset per dynamic binding in ascending binding order (incl. `0`).

## `ShaderContract` Surface & Runtime Example

```rust
// StageMask::{ NONE, VERTEX, FRAGMENT, COMPUTE, VERTEX_FRAGMENT, ALL }
// ShaderContract::new(name)
//   .uniform(g,b,n,vis,Option<u64>) .uniform_dynamic(g,b,n,vis,u64) .storage_ro/rw(g,b,n,vis,Option<u64>)
//   .storage_atomic(g,b,n,vis) .storage_atomic_fields(g,b,n,vis,stride,&[fields])
//   .texture_2d/3d(g,b,n,vis,filterable) .utexture_2d(g,b,n,vis) .depth_texture_2d[_array](g,b,n,vis)
//   .storage_texture_2d/3d(g,b,n,vis,fmt,access) .sampler/comparison_sampler(g,b,n,vis)
//   .vertex_stream(slot,stride,VertexStep::Vertex|Instance,&[VertexAttrSpec{location,offset,format}])
//   .override_const(n,id,ty) .vertex_entry[_invariant](n) .fragment_entry(n) .compute_entry(n,[wx,wy,wz])
// CompiledShader { contract, wgsl, included_files }: create_shader_module, emit_rerun_if_changed, write_to_out_dir
use vela::shader::{ShaderContract, StageMask, compile_glsl_str};

let hdr = "layout(std140,set=0,binding=0) uniform Params { vec4 color; } f;";
let src = r#"#version 450
#include "frame.glsl"
#ifdef ENTRY_tri_vs
void main() { uint i = uint(gl_VertexIndex); vec2 p = vec2(float((i<<1u)&2u), float(i&2u)); gl_Position = vec4(p*2.0-1.0, 0.5, 1.0); }
#endif
#ifdef ENTRY_tri_fs
layout(location=0) out vec4 o_color;
void main() { o_color = f.color; }
#endif"#;
let c = ShaderContract::new("tint").uniform(0, 0, "f", StageMask::VERTEX_FRAGMENT, Some(16))
    .vertex_entry("tri_vs").fragment_entry("tri_fs");
let compiled = compile_glsl_str(src, &[("frame.glsl", hdr)], c)?; // auto-defines ENTRY_<name>, STAGE_*
let layout = compiled.contract.create_bind_group_layout(&device, 0, Some("tint"));
let module = compiled.create_shader_module(&device, Some("tint")); // entry_point: Some("tri_vs")
```

## Build-Time (`build.rs`) & Dynamic Uniform Ring

```rust
// Recommended shared-contract pattern (zero runtime GLSL compile, single source of truth):
// [build-dependencies] vela-shader = { version = "0.1", default-features = false, features = ["glsl"] }
// Or enable `vela-engine` with `default-features = false, features = ["shader-contracts"]` (ZERO `wgpu`) to access `vela::post::contracts::*` and `vela::lighting_contracts::contracts::lit_group0_contract_with(name, LitGroup0Flags)` directly in `build.rs`!
// Put `ShaderContract` builders in `src/shader_contracts.rs` importing `use shader::{ShaderContract, StageMask};`:
//   - In `build.rs`: `use vela_shader as shader; #[path = "src/shader_contracts.rs"] mod shader_contracts;`
//     println!("cargo:rerun-if-changed=src/shader_contracts.rs");
//     let compiled = vela_shader::compile_glsl_file("shaders/fx.glsl", shader_contracts::fx())?;
//     // (with defines/includes: let mut pp = vela_shader::preprocess_file_with_includes("shaders/fx.glsl", &[Path::new(vela_lighting::shader_include_dir())])?; pp.define_enabled(&vela_lighting::lit_group0_defines()); vela_shader::compile_preprocessed(pp, contract)?)
//     compiled.emit_rerun_if_changed(); compiled.write_to_out_dir("fx")?;
//   - At runtime (`src/main.rs` or `lib.rs`): `use vela::shader; mod shader_contracts;`
//     let module = shader::create_checked_shader_module(&device, Some("fx"), include_str!(concat!(env!("OUT_DIR"), "/fx.wgsl")));
//     let bgl = shader_contracts::fx().create_bind_group_layout(&device, 0, Some("fx"));

// Dynamic uniform ring (std140 [f32;4] lanes, never [Vec3;N]):
let stride = bytes.next_multiple_of(u64::from(device.limits().min_uniform_buffer_offset_alignment));
let binding = w::BufferBinding { buffer: &ring, offset: 0, size: w::BufferSize::new(bytes) };
pass.set_bind_group(0, &group, &[u32::try_from(index * stride)?]); // 1 offset per dynamic binding
```

## Linear-HDR Optional Passes (`gpu-crawlers`, `hdr-water`) & `crawler-view`

`vela-lighting` compiles `crawlers_hdr.glsl` (`gpu-crawlers`) and `water_hdr.glsl` (`hdr-water`) at build time, sharing `lit_group0.glsl` (Group 0 `LitFrame` + clustered/area lights + local shadows + IBL) so both composite directly into `LightingPipeline`'s linear-HDR target inside `render_captured_with_effects` without runtime GLSL compilation.

### Crawlers View (`crawler-view`)

`src/shaders/crawlers.glsl` compiles at build time through `crawlers_contract()` to `crawlers.wgsl` (`crawlers::render::Renderer` includes that artifact; no runtime GLSL compile). The contract declares uniform `frame` (`13 + 2 * (MAX_BLOCKS + 1)` `vec4`s = 1264 bytes for `MAX_BLOCKS = 32`), storage `spine` (48-byte `Bead`: center+tint, tangent+solved local length, right+frequency), shadow `texture2D`/`samplerShadow` on group 1, and entries `skin_vs`, `skin_depth`, `skin_fs`, `room_vs`, `room_depth`, `room_fs`.

- `frame.boxes` starts with two floor slots, then two `vec4`s per obstacle (`center.xyz`, `half extents`). Keep `MAX_BLOCKS = 32` and `boxes[66]` aligned; `prepare` uploads `0..=MAX_BLOCKS` blocks and `draw` ranges instances to the active count.
- The shader indexes `POINTS = 14` beads per instance (`int(gl_InstanceIndex) * 14`). Keep `POINTS`, `SIDES = 8`, and `INDICES` synchronized with the mesh.
- Per-bead `tangent.w` carries the solved local length; the vertex shader uses it (with the uniform link length) for mild volume-preserving thickness instead of time-based pulsing. `right` frames are transported across frames on the CPU and made robust to antiparallel or zero-length tangents in both CPU projection and GLSL fallbacks.
