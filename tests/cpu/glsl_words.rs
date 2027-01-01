//! Words of GLSL that mean something else outside a layout, shadow levels that fold to zero,
//! and arrays of arrays whose dimensions the GLSL front end reads in the other order.

#[cfg(feature = "glsl")]
#[test]
pub fn atomics_keep_user_diagnostic_locations() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, compile_glsl_str};
    for call in ["", "atomicAdd(d[0], x);"] {
        let source = format!(
            "#version 450\nlayout(local_size_x=1) in;\n\
             layout(set=0,binding=0,std430) buffer D {{ uint d[]; }};\n\
             void main() {{\n  uint x = undefined_symbol;\n  {call}\n}}"
        );
        let contract = ShaderContract::new("line").compute_entry("main", [1, 1, 1]);
        let Err(error) = compile_glsl_str(&source, &[], contract) else {
            anyhow::bail!("accepted an undeclared identifier")
        };
        let message = error.to_string();
        assert!(message.contains("glsl:5:12"), "{message}");
    }
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
pub fn glsl_layout_words_and_folded_shadow_levels() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, StageMask, compile_glsl_str};
    let fragment = ShaderContract::new("layout_names").fragment_entry("main");
    let source = "#version 450
struct Data { float early_fragment_tests; };
layout(location=0) out vec4 color;
void main() { Data d=Data(1.0); color=vec4(d.early_fragment_tests); }";
    compile_glsl_str(source, &[], fragment.clone())?;
    let early = source.replace(
        "struct Data",
        "layout(early_fragment_tests) in; struct Data",
    );
    assert!(compile_glsl_str(&early, &[], fragment.clone()).is_err());
    for (layout, name) in [("std140", "std430"), ("std430", "std140")] {
        let src = format!(
            "#version 450
layout(local_size_x=1) in;
struct S {{ float v; }};
layout({layout},set=0,binding=0) buffer {name} {{ float x; S inner; }};
void main() {{ x=inner.v; }}"
        );
        let storage = ShaderContract::new("layout_name")
            .storage_rw(0, 0, name, StageMask::COMPUTE, None)
            .compute_entry("main", [1, 1, 1]);
        assert_eq!(
            compile_glsl_str(&src, &[], storage).is_ok(),
            layout == "std430"
        );
    }
    let shadow = fragment
        .depth_texture_2d(0, 0, "tex", StageMask::FRAGMENT)
        .comparison_sampler(0, 1, "cmp", StageMask::FRAGMENT);
    let sample = |lod: &str| {
        let src = format!(
            "#version 450
layout(set=0,binding=0) uniform texture2D tex;
layout(set=0,binding=1) uniform samplerShadow cmp;
layout(location=0) out vec4 color;
const float level = min(0.0,1.0);
void main() {{ color=vec4(textureLod(sampler2DShadow(tex,cmp),vec3(0.),{lod})); }}"
        );
        compile_glsl_str(&src, &[], shadow.clone())
    };
    for zero in ["0.0/2.0", "level", "abs(0.0)", "vec2(1.,0.).y"] {
        sample(zero)?;
    }
    for other in ["1.0/2.0", "vec2(1.,0.).x", "gl_FragCoord.x"] {
        assert!(sample(other).is_err_and(|e| e.to_string().contains("level 0")));
    }
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
pub fn glsl_rejects_reversed_array_extents() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, compile_glsl_str};
    let contract = ShaderContract::new("arrays").fragment_entry("main");
    let compile = |body: &str| {
        let src = format!(
            "#version 450\n#define DIMS [2][3]\nlayout(location=0) out vec4 color;\n{body}"
        );
        compile_glsl_str(&src, &[], contract.clone())
    };
    for declaration in [
        "float a[2][3];",
        "float a DIMS;",
        "float[2] b[3]; float a[2] /* ] */ [3];",
        "float[2][3] a;",
        "float b, a[2][3];",
    ] {
        let body = format!("void main(){{ {declaration} color=vec4(a[0][0]); }}");
        let Err(error) = compile(&body) else {
            anyhow::bail!("accepted {declaration}")
        };
        let message = error.to_string();
        assert!(
            message.contains("glsl:4:") && message.contains("float[3] a[2]"),
            "{message}"
        );
    }
    let member = "struct G { float g[2][3]; }; void main(){ G s; color=vec4(s.g[0][0]); }";
    assert!(compile(member).is_err_and(|e| e.to_string().contains("`float[3] g[2]`")));
    compile(
        "#if 0
float bad[2][3];
#endif
void main(){ float[3] a[2]; float b[2][1+1]; float c[2][3][2];
    color=vec4(max(0.,a[1][2])+b[1][1]+c[1][2][0]); }",
    )?;
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
pub fn environment_installed_bounds_checks_before_loading_probes() -> anyhow::Result<()> {
    use vela::shader::{
        BindingKind, BindingSpec, SampleKind, ShaderContract, StageMask, TextureDim,
        compile_glsl_str,
    };

    let env_glsl = include_str!("../../crates/vela-lighting/src/shaders/environment.glsl");
    let src = "#version 450
#define VELA_IBL 1
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) buffer Out { uint out_val[]; };
layout(set = 0, binding = 17) uniform sampler linear_sampler;
#include \"environment.glsl\"
void main() {
    uint id = out_val[0];
    out_val[1] = environment_installed(id) ? 1u : 0u;
}
";
    let contract = ShaderContract::new("env_bounds")
        .storage_rw(0, 0, "out_val", StageMask::COMPUTE, None)
        .sampler(0, 17, "linear_sampler", StageMask::COMPUTE)
        .with_binding(BindingSpec {
            group: 0,
            binding: 18,
            name: "environment_cube".into(),
            visibility: StageMask::COMPUTE,
            kind: BindingKind::Texture {
                dim: TextureDim::CubeArray,
                sample: SampleKind::Float { filterable: true },
                multisampled: false,
            },
        })
        .uniform(0, 19, "probes", StageMask::COMPUTE, None)
        .compute_entry("main", [1, 1, 1]);

    let compiled = compile_glsl_str(src, &[("environment.glsl", env_glsl)], contract)?;
    let wgsl = compiled.wgsl.as_ref();
    let fn_start = wgsl
        .find("environment_installed(")
        .ok_or_else(|| anyhow::anyhow!("missing `environment_installed(` in WGSL:\n{wgsl}"))?;
    let fn_tail = &wgsl[fn_start..];
    let fn_end = fn_tail.find("\n}\n").map_or(fn_tail.len(), |end| end + 3);
    let body = &fn_tail[..fn_end];

    let bound_pos = body
        .find("16u")
        .ok_or_else(|| anyhow::anyhow!("missing `16u` bounds check in:\n{body}"))?;
    let ret_false_pos = body
        .find("return false;")
        .ok_or_else(|| anyhow::anyhow!("missing early `return false;` in:\n{body}"))?;
    let probes_pos = body
        .find("probes[")
        .ok_or_else(|| anyhow::anyhow!("missing `probes[` read in:\n{body}"))?;

    assert!(
        bound_pos < ret_false_pos && ret_false_pos < probes_pos,
        "probes[...] must only be read after the 16u bounds check returns false:\n{body}"
    );
    assert_eq!(
        body.matches("probes[").count(),
        1,
        "probes[id].params should be loaded once after bounds check:\n{body}"
    );
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
pub fn spot_cookie_uv_is_shadow_slot_invariant() -> anyhow::Result<()> {
    let local_lights = include_str!("../../crates/vela-lighting/src/shaders/local_lights.glsl");
    let start = local_lights
        .find("vec2 spot_cookie_uv(")
        .ok_or_else(|| anyhow::anyhow!("missing `spot_cookie_uv` in local_lights.glsl"))?;
    let tail = &local_lights[start..];
    let end = tail
        .find("\n}\n")
        .ok_or_else(|| anyhow::anyhow!("unterminated `spot_cookie_uv` body"))?;
    let body = &tail[..end + 2];

    assert!(
        !body.contains("local_shadows") && !body.contains("VELA_LOCAL_SHADOWS"),
        "`spot_cookie_uv` must not switch projection basis based on shadow slot:\n{body}"
    );
    assert!(
        body.contains("cross(sd, ref_up)"),
        "`spot_cookie_uv` should construct the canonical right-handed spot basis:\n{body}"
    );
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
pub fn glsl_rejects_shared_array_declarator_type_leak() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, StageMask, compile_glsl_str};

    let frag = ShaderContract::new("c044").fragment_entry("main");
    let compile = |body: &str| {
        let src = format!("#version 450\nlayout(location = 0) out vec4 color;\n{body}");
        compile_glsl_str(&src, &[], frag.clone())
    };

    for bad in [
        "void main() {\n    float a[2], b;\n    a[0] = 1.0; color = vec4(a[0]);\n}",
        "void main() {\n    float a[2] = float[2](1.0, 2.0), b = 3.0;\n    color = vec4(a[0]);\n}",
        "void main() {\n    float x = 0.0, a[2], b;\n    a[0] = x; color = vec4(a[0]);\n}",
        "struct S {\n    float a[2], b;\n};\nvoid main() { S s; s.a[0] = 1.0; color = vec4(s.a[0]); }",
        "void main() {\n    if (gl_FragCoord.x > 0.0) { float y = 1.0; }\n    float a[2], b;\n    a[0] = 1.0; color = vec4(a[0]);\n}",
    ] {
        let Err(err) = compile(bad) else {
            anyhow::bail!("accepted leaking array declarator:\n{bad}");
        };
        let msg = err.to_string();
        assert!(
            msg.contains("glsl:") && msg.contains("leaks its array type"),
            "unexpected diagnostic for `{bad}`: {msg}"
        );
    }

    // Valid forms that must NOT be falsely rejected:
    compile(
        "float helper(vec3 poly[6], int count) { return poly[0].x + float(count); }\n\
         void main() {\n\
             float[2] a, b;\n\
             float x = 1.0, c[2];\n\
             a[0] = 1.0; b[0] = 2.0; c[0] = x;\n\
             vec3 p[6]; p[0] = vec3(a[0]);\n\
             color = vec4(helper(p, 1) + b[0] + c[0]);\n\
         }",
    )?;

    // Initializer indexing followed by another declarator (`vec4 a = cells[j], b = cells[j+1];`)
    // and comma expressions (`x = 1.0, a[0] = 2.0, b = 3.0;`) must remain valid.
    let compute = ShaderContract::new("c044_ok")
        .storage_rw(0, 0, "cells", StageMask::COMPUTE, None)
        .compute_entry("main", [1, 1, 1]);
    compile_glsl_str(
        "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer B { float cells[]; };
void main() {
    uint j = 0u;
    float a = cells[j], b = cells[j + 1u];
    float x = 0.0;
    x = 1.0, cells[0] = a, cells[1] = b;
}",
        &[],
        compute,
    )?;
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
pub fn glsl_rejects_side_effect_miscompilations_with_line_numbers() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, StageMask, compile_glsl_str};

    let compute = ShaderContract::new("c056")
        .storage_rw(0, 0, "d", StageMask::COMPUTE, None)
        .compute_entry("main", [1, 1, 1]);
    let compile = |src: &str| compile_glsl_str(src, &[], compute.clone());

    // 1. Compound assignment LHS side effect (`d[k++] += 3u;` on line 6).
    let compound_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void main() {
    uint k = 0u;
    d[k++] += 3u;
}";
    let Err(err) = compile(compound_bad) else {
        anyhow::bail!("accepted `d[k++] += 3u`");
    };
    let msg = err.to_string();
    assert!(msg.contains("glsl:6:"), "wrong line: {msg}");

    // 2. Atomic argument side effect (`atomicAdd(d[k++], 1u);` on line 6, even with stubs).
    let atomic_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void main() {
    uint k = 0u;
    atomicAdd(d[k++], 1u);
}";
    let Err(err) = compile(atomic_bad) else {
        anyhow::bail!("accepted `atomicAdd(d[k++], 1u)`");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("glsl:6:"),
        "wrong line with atomic stubs: {msg}"
    );

    // 3. `out`/`inout` argument side effect and sibling index mutation (`f(d[k], k++)`).
    let out_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void bump(inout uint x) { x += 1u; }
void main() {
    uint k = 0u;
    bump(d[k++]);
}";
    let Err(err) = compile(out_bad) else {
        anyhow::bail!("accepted `bump(d[k++])`");
    };
    let msg = err.to_string();
    assert!(msg.contains("glsl:7:"), "wrong line: {msg}");

    let sibling_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void bump2(inout uint x, uint y) { x += y; }
void main() {
    uint k = 0u;
    bump2(d[k], k++);
}";
    let Err(err) = compile(sibling_bad) else {
        anyhow::bail!("accepted `bump2(d[k], k++)`");
    };
    let msg = err.to_string();
    assert!(msg.contains("glsl:7:"), "wrong line: {msg}");

    // 4. Short-circuit `&&` / `||` RHS side effect (mutating call, `++`, assignment, atomic).
    let sc_call_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
bool inc() { d[0] = d[0] + 1u; return true; }
void main() {
    bool a = d[1] != 0u;
    if (a && inc()) { d[2] = 1u; }
}";
    let Err(err) = compile(sc_call_bad) else {
        anyhow::bail!("accepted `a && inc()`");
    };
    let msg = err.to_string();
    assert!(msg.contains("glsl:7:"), "wrong line: {msg}");

    let sc_inc_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void main() {
    uint k = 0u;
    if (d[0] != 0u || (k++ < 4u)) { d[1] = k; }
}";
    let Err(err) = compile(sc_inc_bad) else {
        anyhow::bail!("accepted `|| (k++ < 4u)`");
    };
    let msg = err.to_string();
    assert!(msg.contains("glsl:6:"), "wrong line: {msg}");

    let sc_atomic_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void main() {
    if (d[1] != 0u && atomicAdd(d[0], 1u) > 0u) { d[2] = 1u; }
}";
    let Err(err) = compile(sc_atomic_bad) else {
        anyhow::bail!("accepted `&& atomicAdd(...)`");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("glsl:5:"),
        "wrong line with atomic stubs: {msg}"
    );

    // 5. `continue;` inside `do { ... } while (...);` (line 7).
    let do_cont_bad = "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
void main() {
    uint k = 0u;
    do {
        continue;
    } while (false);
    d[0] = k;
}";
    let Err(err) = compile(do_cont_bad) else {
        anyhow::bail!("accepted `continue` in `do ... while`");
    };
    let msg = err.to_string();
    assert!(msg.contains("glsl:7:"), "wrong line: {msg}");

    // Valid equivalents MUST compile cleanly!
    let valid_contract = ShaderContract::new("c056_valid")
        .storage_rw(0, 0, "d", StageMask::COMPUTE, None)
        .storage_atomic(0, 1, "a", StageMask::COMPUTE)
        .compute_entry("main", [1, 1, 1]);
    compile_glsl_str(
        "#version 450
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer D { uint d[]; };
layout(std430, set = 0, binding = 1) buffer A { uint a[]; };
bool pure_ok(uint v) { uint t = v + 1u; return t > 1u; }
void step_on(inout uint x, inout uint idx) { x += 1u; idx += 1u; }
void main() {
    uint k = 0u;
    uint i = k++;
    d[i] += 3u;
    uint j = k++;
    atomicAdd(a[j], 1u);
    uint at = 0u;
    step_on(d[at], at);
    uint sum = 0u;
    for (uint m = 0u; m < 4u && pure_ok(m); ++m) sum += d[m];
    do {
        for (uint n = 0u; n < 2u; ++n) {
            if (n == 0u) continue;
            sum += n;
        }
        k += 1u;
    } while (k < 2u);
    d[0] = sum;
}",
        &[],
        valid_contract,
    )?;
    Ok(())
}
