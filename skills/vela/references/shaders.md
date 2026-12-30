# GLSL `#version 450`, `ShaderContract` & Naga Rules

Features: `shader` (`ShaderContract`, `StageMask`, `ShaderError`, `tsl`), `glsl` (`compile_glsl_{str,file}`, `preprocess_{file,str}[_with_includes]`, `define_enabled`, `compile_preprocessed`), `gpu` (`create_bind_group_layout`, `create_{checked_}shader_module`, `wgpu_attr_format`), `packed-vertices`, `shader-contracts`.

## Contents

- [Invariants & Naga GLSL 450 Dialect](#invariants--naga-glsl-450-dialect)
- [`ShaderContract` Surface & Runtime Example](#shadercontract-surface--runtime-example)
- [Build-Time (`build.rs`) & Dynamic Uniform Ring](#build-time-buildrs--dynamic-uniform-ring)
- [Reflection, `switch`, `parallax.glsl`, `ggx_interval` & Material Previews](#reflection-switch-parallaxglsl-ggx_interval--material-previews)

## Invariants & Naga GLSL 450 Dialect

- **Author custom GPU shaders in GLSL `#version 450` (or TSL) via `ShaderContract`, not raw WGSL.** `LightingPipeline` allows one opaque function (`surface-shader`), not arbitrary per-mesh shaders — use `render_captured_with_effects` or `gpu::Renderer::with_glsl` / `with_shader_and_scene` for full custom passes (`with_trusted_shader_and_scene` is `unsafe` because it disables runtime bounds and loop checks).
- **Compile errors that name the rewrite:** `d[k++] += 3` → `uint i = k++; d[i] += 3;`, also in an `out`, `inout` or atomic argument (`atomicAdd(d[k++], 1u)`, `f(d[k], k++)`); `a && f()` / `a || f()` where `f` writes → `a ? f() : false` / `a ? true : f()` (`if (a && ray(p, t)) { … }` is fine if only the block reads `t`); `continue` in `do … while` → wrap the rest in an `if`; `float a[2][3]` → `float[3] a[2]`.
- With `clouds`, use `gpu::cloud::CloudRenderer::pipelines` for built-in shaders. Unsafe `gpu::cloud_layouts::{create_cloud_pipelines, cloud_pipelines}` require Naga-validated WGSL matching the cloud layouts and targets, in-bounds accesses and terminating loops.
  - Supply the public `CloudPipelines.election: Option<CloudElection>` in struct literals. Custom WGSL with motion output also needs `expand_motion` and `expand_motion_fog` (128 threads each). Match overrides 103 (packed owners), 104 (elect without shading) and 105 (shade the winner).
- **Naga strictness:** cast `uint i = uint(gl_VertexIndex);` + `1u`/`2u` before bitwise ops (mixed `int`/`uint` fails validation); use `gl_VertexIndex`/`gl_InstanceIndex` (not `ID`); lowercase `inversesqrt`, `clamp(x, 0.0, 1.0)` (no `saturate`); avoid identifiers `near`, `far`, `packed`.
- **Global names:** one entry point may declare a global name once (compile error otherwise), whether it is an `in`, `out`, `const`, variable, buffer or member of a block without an instance name; other stages, `ENTRY_*` branches, locals and parameters may use it again. A global that is used must not share its name with a member of a **later** block with an instance name (`in vec4 x; uniform A { vec4 x; } a;`, compile error): rename one or declare the block first.
- **Depth binding rule:** `.depth_texture_2d` rewrites to `Depth` (pair with `.comparison_sampler` + `texture(sampler2DShadow(t, s), vec3(uv, ref))`, rewritten to `textureSampleCompareLevel` at LOD `0`). For raw `texelFetch(depth_tex, px, 0).r` use `.texture_2d(..., false)`; for uint buffers use `utexture2D` + `.utexture_2d(...)`.
- **Storage blocks:** write `std430`. A `std140` `buffer` with `float[]`, or with a struct whose size is not a multiple of 16 bytes, is a compile error.
- **Unit-test runtime shaders:** `compile_glsl_str` is unchecked by `cargo check`; add a `#[test]` calling `compile_glsl_str` for every runtime shader.
- **Global initial values:** `vec4 y = i;` outside a function may use inputs, buffers, earlier globals and functions; it runs before `main` in source order. Assign in `main` instead (compile error otherwise) if the value has `?:`, `++`, an assignment, an `out` argument, an atomic, a `const` array with a changing index, or is a bare `constant_id` constant. With a `constant_id` constant of the same type in the shader, a value that is one built-in call (`float y = sin(i.x);`) is refused too.
- **Shadow hazard & dynamic offsets:** do not bind a depth target as sampled in the pass writing it; pass one offset per dynamic binding in ascending binding order (including `0`).
- **Not in GLSL here:** `gl_ClipDistance`, `gl_CullDistance` and `early_fragment_tests` are a compile error, they cannot be translated. `discard` by a distance of your own, or write WGSL.
- **Runtime compile cost (`glsl` enabled):** `NodeMaterial::compile()` and `CompiledShader::from_wgsl()` reuse the single WGSL parse from `ShaderContract::validate_wgsl_module` to populate `CompiledShader::layouts` — still prefer `build.rs` or caching compiled shaders outside hot loops.
- **Shadow map levels:** `textureLod` of a `sampler2DShadow` takes the constant level `0.0` only and `textureGrad` only `vec2(0.0)` twice, anything else is a compile error: WGSL compares depth at level 0 alone.
- **Weak devices:** drivers may lack cube arrays (`CUBE_ARRAY_TEXTURES`), `packHalf2x16` (`SHADER_F16_IN_F32`), or `MULTISAMPLED_SHADING`. Call `gpu::check_adapter(&adapter)` to see which engine shaders fail and which Cargo features bring them (`ibl` needs cube arrays; `csm`, `hdr`, `baked-light`, `post`, `clouds` need `packHalf2x16`). `gpu::request_device` logs each warning once and still opens the device; refused engine shaders name the missing capability in their error label.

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
// CompiledShader { contract, wgsl, included_files, layouts }: create_shader_module, emit_rerun_if_changed, write_to_out_dir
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
// Shared-contract pattern (zero runtime GLSL compile, single source of truth):
// [build-dependencies] vela-shader = { version = "0.1", default-features = false, features = ["glsl"] }
// Or `vela-engine` with `default-features = false, features = ["shader-contracts"]` (zero `wgpu`) for
// `vela::post::contracts::*` and `vela::lighting_contracts::contracts::lit_group0_contract_with(name, LitGroup0Flags)`.
// Put `ShaderContract` builders in `src/shader_contracts.rs` importing `use shader::{ShaderContract, StageMask};`:
//   - In `build.rs`: `use vela_shader as shader; #[path = "src/shader_contracts.rs"] mod shader_contracts;`
//     println!("cargo:rerun-if-changed=src/shader_contracts.rs");
//     let compiled = vela_shader::compile_glsl_file("shaders/fx.glsl", shader_contracts::fx())?;
//     // With defines/includes (`shader_include_dir()` already returns `&'static Path`):
//     // let mut pp = vela_shader::preprocess_file_with_includes("shaders/fx.glsl", &[vela_lighting::shader_include_dir()])?;
//     // pp.define_enabled(&vela_lighting::lit_group0_defines());
//     // let compiled = vela_shader::compile_preprocessed(pp, contract)?;
//     compiled.emit_rerun_if_changed(); compiled.write_to_out_dir("fx")?;
//   - At runtime (`src/main.rs` or `lib.rs`): `use vela::shader; mod shader_contracts;`
//     let module = shader::create_checked_shader_module(&device, Some("fx"), include_str!(concat!(env!("OUT_DIR"), "/fx.wgsl")));
//     let bgl = shader_contracts::fx().create_bind_group_layout(&device, 0, Some("fx"));

// Dynamic uniform ring (std140 [f32;4] lanes, never [Vec3;N]):
let stride = bytes.next_multiple_of(u64::from(device.limits().min_uniform_buffer_offset_alignment));
let binding = w::BufferBinding { buffer: &ring, offset: 0, size: w::BufferSize::new(bytes) };
pass.set_bind_group(0, &group, &[u32::try_from(index * stride)?]); // 1 offset per dynamic binding
```

## Reflection, `switch`, `parallax.glsl`, `ggx_interval` & Material Previews

- **Pure right side of `&&`:** it is evaluated even if the left side is false. In a trusted module (`create_trusted_shader_module`) guard a buffer index with a nested `if` or `min`, not with `i < n && d[i] …`.
- **Lists with an array:** `float a[2], b;` means what GLSL says. An array in the header of a `for` with another variable after it is a compile error, and so is `uint a[] = …` without a size.
- **GLSL `switch` with `return`:** terminating cases (`case 0u: return 1u; ... default: return 0u;`) are normalized automatically for WGSL across all Naga backends. Validation and WGSL writer errors include contract name, entry points, and source path when compiled from file.
- **Entries of one GLSL source** may declare different blocks at one binding, each reads its own; `block(group, binding)` is the block of the first entry, `layouts` has all.
- **Reflected member layout (`CompiledShader::layouts`):** `compiled.block(group, binding)`, `compiled.member_offset(group, binding, "field")`, `compiled.member_size(group, binding, "field")`, `compiled.assert_member_offsets(group, binding, &[("a", 0), ("b", 16)])?` (swapped equal-sized lanes), `compiled.assert_member_layouts(group, binding, &[("a", 0, 16), ("b", 16, 16)])?` (also catches narrowed std140 `vec4`→`vec3` lanes at identical offsets/span; mirrored on `ReflectedBlock`), and `block.generate_offsets_rs("MAT")` in `build.rs`.
- **Atomics in structs:** `atomicAdd(t.p, 1u)` works on members of `buffer` and `shared` structs, and `S c = t;` copies member by member, not as one step. Pass members, not such a struct, to a function.
- **Binding-free parallax & finite-window GGX helpers:**
  - Include or splice `vela::shader::PARALLAX_GLSL` (`#include "parallax.glsl"` via `vela_shader` built-in headers) for `height_ray_span`, `height_ray_depth`, `height_ray_march` (returns `vec3(hit_uv, depth)`), and `height_ray_shadow` taking any `(texture2D, sampler, vec4 channel, uv, dFdx(uv), dFdy(uv), ...)`.
  - `lighting.glsl` (re-exported via `common.glsl` and mirrored on CPU under feature `software` as `vela::lighting::software::{ggx_cdf, ggx_interval}`) provides cancellation-free `ggx_interval(center, half_width, alpha)` matching `specular_sky_weight`.
- **Pipeline constants:** a `constant_id` needs the same type and default value in every entry of a GLSL source (compile error otherwise).
- **Fullscreen procedural material preview (no scene bindings):** pass `&[vela::lighting::shader_include_dir()]` to `preprocess_str_with_includes` / `preprocess_file_with_includes` and `#include "common.glsl"` to reuse `brdf_energy`, `eval_pbr_split`, `ao_multibounce`, `ggx_interval`, and `tonemap`:

```glsl
#version 450
#ifdef ENTRY_vertex
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexIndex & 1) * 4 - 1), float(((gl_VertexIndex >> 1) & 1) * 4 - 1));
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
#endif
#ifdef ENTRY_fragment
#include "common.glsl"
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
void main() {
    vec3 n = normalize(vec3(v_uv * 2.0 - 1.0, 1.0));
    vec3 v = vec3(0.0, 0.0, 1.0);
    vec3 l = normalize(vec3(0.4, 0.6, 0.7));
    vec3 albedo = vec3(0.7, 0.25, 0.18), f0 = vec3(0.04);
    float rough = 0.3, nv = clamp(dot(n, v), 0.001, 1.0);
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);
    BrdfSplit split = eval_pbr_split(energy, f0, rough, n, v, l);
    vec3 rad = (split.diffuse + split.specular) * 2.5
        + energy.diffuse * ao_multibounce(0.85, albedo) * 0.2
        + energy.specular * ggx_interval(0.35, 0.15, rough * rough) * 0.5;
    o_color = vec4(tonemap(rad), 1.0);
}
#endif
```

- **Additional `lighting.glsl` / `vela::shader::ggx` helpers:** `ggx_rect_integral(center, half_size, alpha_xy)` (independently filtered 2D axes), `ggx_rect_subtract(outer_c, outer_h, inner_c, inner_h, alpha_xy)` (subtract sash rails/mullions analytically), and stage-safe `signed_coverage(d, fw)` / `signed_interval_coverage(d, lo, hi, fw)` / `signed_rim_coverage(d, half_w, fw)` (exact box-filtered coverage for subpixel rims, drying fronts, and wet grout).
