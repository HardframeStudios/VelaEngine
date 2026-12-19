# GLSL, TSL and shader contracts

## Pick the boundary

`NodeMaterial` configures a whole `gpu::Renderer`, not a slot in a [lit material table](materials.md). Use table maps and scalar factors for per-mesh variation. For a custom effect in `LightingPipeline`, choose a [pass insertion point](render.md) by the inputs and output it needs.

- Change the whole forward `gpu::Renderer` material at setup: `let mat = vela::shader::NodeMaterial::standard().color_node(|c| c.base_color * 0.8);` then `vela::gpu::Renderer::with_node_material(&device, format, 1024, &mat)?`. TSL builds an arena, not GLSL strings. Or use `Renderer::with_glsl(&device, format, 1024, source, &[("lighting.glsl", lighting)])?`. Start from `examples/shader_lab/orbital.glsl`; match `vela::shader::scene_contract()` and `ENTRY_depth`, `ENTRY_vertex`, `ENTRY_fragment`. Deform depth and color identically; row = `i_row & 0x03ffffffu`.
- Need different vertex streams, attachments, bindings or passes? Use your own `ShaderContract` and [embed](embedding.md). Don't force custom packets into the scene contract. `glsl` enables compilation; `gpu` adds wgpu helpers and implies `glsl`.

## One source, multiple entry points

A minimal pair, with the header supplied by the caller:

```rust
use vela::shader::{ShaderContract, StageMask, compile_glsl_str};
let header = "layout(std140,set=0,binding=0) uniform Params { vec4 color; } f;";
let source = r#"#version 450
#include "frame.glsl"
#ifdef ENTRY_tri_vs
void main() {
    vec2 p = vec2(float((gl_VertexIndex<<1)&2), float(gl_VertexIndex&2));
    gl_Position = vec4(p*2.0-1.0, 0.5, 1.0);
}
#endif
#ifdef ENTRY_tri_fs
layout(location=0) out vec4 out_color;
void main() { out_color = f.color; }
#endif
"#;
let contract = ShaderContract::new("tint")
    .uniform(0, 0, "f", StageMask::VERTEX_FRAGMENT, Some(16))
    .vertex_entry("tri_vs").fragment_entry("tri_fs");
let compiled = compile_glsl_str(source, &[("frame.glsl", header)], contract)?;
let layout = compiled.contract.create_bind_group_layout(&device, 0, Some("tint"));
let module = compiled.create_shader_module(&device, Some("tint"));
```

Vela preprocesses **each** declared entry (`ENTRY_<name>`, stage macros such as `STAGE_FRAGMENT`), validates and links WGSL. Don't define the macros yourself. Guard stage-only inputs, outputs, builtins and helpers, not just `main`; shared helpers must be visible in every calling entry. Use pipeline `entry_point: Some("tri_vs")` etc., not `"main"`. `include_str!` embeds text; calling `compile_glsl_str` in `new` still compiles at runtime. For build scripts see `build.rs`, `compile_glsl_file` and `src/shader_contracts.rs`.

## Keep the contract authoritative

1. Match GLSL `(set,binding)` to `(group,binding)`, variable name, size, visibility and sample type. Use separate `texture2D` and `sampler` bindings; combine in GLSL `texture(sampler2D(tex, samp), uv)`. `.texture_2d(..., false)` permits unfilterable float with `texelFetch`; comparison sampling needs `.depth_texture_2d(...)` and `.comparison_sampler(...)`.
2. **Derive** each layout with `create_bind_group_layout`; pass the same layout to both the bind group and the corresponding slot of `PipelineLayoutDescriptor.bind_group_layouts` (`&[Some(&layout)]`). You still supply resources. Changing bindings means rebuilding affected layouts, groups and pipelines. Use `#[repr(C)]` plus explicit std140 padding (e.g. `[f32; 4]` lanes); verify `size_of`, offsets and column-major matrices. Don't assume Rust `Vec3` arrays have 16-byte stride.
3. For vertex buffers use `.vertex_stream(0, stride, VertexStep::Vertex, &attrs)`; each `VertexAttrSpec { location, offset, format }` describes **bytes**. Derive GPU formats with `vela::shader::wgpu_attr_format`. Normalized integers feed floats; raw unsigned integers feed `uvec*`. See `tests/gpu/packed_vertices.rs` for positive and negative cases.

## Raw textures and packet streams

- Map normalized color bytes to `AttrFormat::Unorm8x4`, raw IDs to `Uint32` (or `Uint16x4` with `packed-vertices`). Match the index slice separately with `w::IndexFormat::Uint16` or `Uint32`. Check normalized vs raw in the shader; don't convert twice.
- Albedo: `.texture_2d(1, 0, "albedo", StageMask::FRAGMENT, true).sampler(1, 1, "samp", StageMask::FRAGMENT)` with a filterable sRGB view decodes RGB to linear. For linear data use a non-sRGB format. `queue.write_texture` uploads the specified mip, **not** an entire generated chain. Supply every sampled level or allocate one. For managed uploads see [assets](assets.md).
- Volume: `.texture_3d(1, 2, "probes", StageMask::FRAGMENT, true)` with GLSL `texture3D` and `sampler3D(probes, samp)`. Allocate `w::TextureDimension::D3`, not a 2D array. Tightly packed RGBA8 XYZ: `bytes_per_row = Some(4 * width)`, `rows_per_image = Some(height)`, `depth_or_array_layers = depth` for `queue.write_texture`. Copy-buffer row alignment is a **different** rule. Verify [axis and atlas orientation](coordinates.md) independently.
- A reverse-Z shadow map uses clear 0, nearer depth greater; for comparison sampling match view, `.comparison_sampler`, `sampler2DShadow` and an appropriate compare op (e.g. `GreaterEqual` for lit receivers). Don't infer shadow depth convention from the main camera if your light has a separate projection.

## Per-draw uniforms and shadow passes

For `.uniform_dynamic(..., bytes)` with nonzero `bytes: u64`, allocate a ring of aligned records. The **binding** covers one payload, not the entire ring. Example for one dynamic uniform (`w = vela::gpu::wgpu`, `index: u64` within capacity):

```rust
let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
let stride = bytes.next_multiple_of(alignment);
let binding = w::BufferBinding { buffer: &ring, offset: 0, size: w::BufferSize::new(bytes) };
// Use w::BindingResource::Buffer(binding) in the group; upload at index * stride.
let offset = u32::try_from(index.checked_mul(stride).ok_or("offset overflow")?)?;
pass.set_bind_group(0, &group, &[offset]);
```

Supply **one offset per dynamic binding**, even zero, in [ascending binding order](https://docs.rs/wgpu/30.0.2/wgpu/struct.RenderPass.html#method.set_bind_group). Two dynamic bindings might need `&[draw_offset, 0]`, not `&[]`. Remove unused group binds. Keep `base + offset + bytes` within the allocation. `BufferSize::new` already returns `Option`.

A shadow pass writing depth cannot bind the same subresource as sampled, even through a group intended for a later draw. Give the shadow pipeline a smaller frame layout/group (uniform only), end that pass, then bind the sampled shadow in the color pass. **Same encoder is fine.** Submit a real draw after each layout change; `cargo check` cannot validate it.
