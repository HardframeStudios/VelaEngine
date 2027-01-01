# Shaders: Rust nodes or GLSL → ShaderContract → WGSL

`shader` exposes `vela::shader` (TSL, contracts, WGSL output); `glsl` adds GLSL compilation, Naga validation and reflection. `gpu` connects contracts to wgpu. Compile once at build time or cache the result outside the frame loop.

## Select the interface

- `vela::gpu::Renderer::with_node_material` builds a scene shader from Rust callbacks. `Renderer::with_glsl` expects `scene_contract()` bindings, vertex streams and `depth`, `vertex`, `fragment` entries.
- `LightingPipeline` takes one application surface function for opaque materials (`surface-shader`), not one shader per mesh. Use a separate pass and a custom `ShaderContract` for unrelated bindings or entry points.

## TSL material

```rust
use vela::shader::{NodeMaterial, tsl_ops::{color, float}};

let material = NodeMaterial::standard()
    .color_node(|_| color(0xe06030))
    .roughness_node(|_| float(0.35))
    .metalness_node(|_| float(0.1));
let renderer = vela::gpu::Renderer::with_node_material(&device, format, 1024, &material)?;
```

`material.compile()?` returns a `CompiledShader` for `Renderer::with_compiled_shader` instead. Build nodes **inside** each callback: compilation resets the arena. Hooks are `Fn + Send + Sync + 'static`. Set `renderer.time_seconds` for `ctx.time`.

- `position_node(VertexContext → Vec3Node)` changes local position in both depth and color passes.
- `MaterialContext → Vec3Node`: `color_node` and `emissive_node` take linear RGB (`color(0xRRGGBB)` decodes sRGB); `normal_node` takes a world normal, normalized on use.
- `MaterialContext → Float`: roughness clamps to `[0.08, 1]`, metalness to `[0, 1]`. `mask_node` returning false discards color fragments, not shadow depth.

## GLSL at runtime

```rust
use vela::shader::{ShaderContract, StageMask, compile_glsl_str};

let header = "layout(std140,set=0,binding=0) uniform Params { vec4 color; } f;";
let src = r#"#version 450
#include "frame.glsl"
#ifdef ENTRY_tint
layout(location=0) out vec4 o_color;
void main() { o_color = f.color; }
#endif"#;
let contract = ShaderContract::new("tint")
    .uniform(0, 0, "f", StageMask::FRAGMENT, Some(16)).fragment_entry("tint");
let compiled = compile_glsl_str(src, &[("frame.glsl", header)], contract)?;
compiled.assert_member_layouts(0, 0, &[("color", 0, 16)])?;
let layout = compiled.contract.create_bind_group_layout(&device, 0, Some("tint"));
let module = compiled.create_shader_module(&device, Some("tint"));
```

Each entry defines `ENTRY_<name>` and `STAGE_VERTEX`, `STAGE_FRAGMENT` or `STAGE_COMPUTE`. Add `.vertex_entry(name)` or `.compute_entry(name, [x, y, z])` as needed. `cargo check` does not compile runtime shader strings.

`compiled.block(group, binding)` returns the first entry's `Option<&ReflectedBlock>`; `compiled.layouts` holds all. Offsets and sizes are bytes: `compiled.assert_member_offsets(g, b, fields)` vs `block.assert_offsets(fields)`; both have `assert_member_layouts` for `(name, offset, size)`. Without `glsl`, TSL and `from_wgsl` have empty layouts and no full WGSL validation.

## GLSL at build time

For `build.rs` use `vela-engine` as a **build dependency**, defaults off, with `shader-contracts` and `glsl`. For standalone GLSL without engine contracts, `vela-shader` with `glsl` suffices. Match runtime bindings and preprocessor defines to the **same** flags; host Cargo features may differ from the target.

```rust
use vela::{lighting_contracts as lit, shader};

let flags = lit::LitGroup0Flags { csm: true, ..Default::default() };
let contract = lit::contracts::lit_group0_contract_with("fx", flags)
    .vertex_entry("vertex").fragment_entry("fragment");
let mut pp = shader::preprocess_file_with_includes("shaders/fx.glsl", &[lit::shader_include_dir()])?;
pp.define_enabled(&flags.defines());
let compiled = shader::compile_preprocessed(pp, contract)?;
compiled.emit_rerun_if_changed();
compiled.write_to_out_dir("fx")?;
```

Embed `include_str!(concat!(env!("OUT_DIR"), "/fx.wgsl"))`. Share contract builders between `build.rs` and the app; import `crate::shader` in the shared module if each crate root defines a `shader` alias.

## Layout and dialect constraints

- Use `gl_VertexIndex` / `gl_InstanceIndex`; cast to `uint` before `& 1u` or `<< 1u`. Use `inversesqrt`, `clamp(x, 0.0, 1.0)`. Avoid `near`, `far`, `packed`. Move initializers with side effects into `main`. Give globals and anonymous block members unique names per entry.
- `gl_ClipDistance`, `gl_CullDistance`, `early_fragment_tests` are unsupported. Clip via a varying and fragment discard; cull whole primitives before drawing.
- Use `std430` for storage, `std140` for uniforms. For `.uniform_dynamic`, align stride to `device.limits().min_uniform_buffer_offset_alignment`, bind the record size, and pass one offset per dynamic binding in binding order, including zeros.
- Pair `.depth_texture_2d` with `.comparison_sampler` and `texture(sampler2DShadow(t,s), vec3(uv,ref))` at LOD 0. For raw `texelFetch(t,px,0).r` use `.texture_2d(..., false)`; for `utexture2D` use `.utexture_2d`. Do not sample the pass's depth attachment.

## Shared includes

`compile_glsl_str` resolves only its include table: supply `("parallax.glsl", vela::shader::PARALLAX_GLSL)`. File preprocessing finds bundled headers. `height_ray_span(ray_ts, scale)` returns a UV span; `height_ray_depth` takes the march arguments and returns only depth. Height 1 is the top.

```glsl
vec2 dx = dFdx(uv), dy = dFdy(uv);
vec4 channel = vec4(1.0, 0.0, 0.0, 0.0);
vec3 hit = height_ray_march(tex, samp, channel, uv, dx, dy, view_ts, scale, 24);
float visibility = height_ray_shadow(tex, samp, channel, hit.xy, hit.z, dx, dy, light_ts, scale, 12);
```

`hit.xy` is displaced UV; `hit.z` is depth `[0,1]`. March/shadow steps cap at 64/32. `lighting.glsl` and `vela::shader::ggx` expose `ggx_cdf`, `ggx_interval(center, half_width, alpha)` for a finite slope interval, and the separate sky approximation `specular_sky_weight(ny, ry, rough)`.
