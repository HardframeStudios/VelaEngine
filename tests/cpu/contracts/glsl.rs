#[cfg(feature = "glsl")]
#[test]
fn shared_shader_headers_resolve_from_vela_shader() -> anyhow::Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(vela::shader::LIGHTING_GLSL.contains("vec3 tonemap("));
    assert!(vela::shader::LOD_GLSL.contains("float spatial_noise("));
    assert!(vela::shader::MATERIAL_MAPS_GLSL.contains("struct SurfaceMaps"));
    let scene = vela::shader::preprocess_file(root.join("src/shaders/scene.glsl"))?;
    assert!(scene.source.contains("vec3 tonemap("));
    let lighting = vela::shader::preprocess_file(
        root.join("crates/vela-lighting/src/shaders/forward_lit.glsl"),
    )?;
    assert!(lighting.source.contains("vec3 tonemap("));
    Ok(())
}

/// Every `HashMap` has a seed of its own, so one that decides the order of the WGSL shows up
/// between compilations of one process: here each has an even chance to differ from the first.
#[cfg(all(feature = "glsl", feature = "lighting"))]
#[test]
fn glsl_compiles_to_the_same_wgsl_every_time() -> anyhow::Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/vela-lighting/src/shaders/instance_cull.glsl");
    let compile = || {
        let contract = vela::lighting::contracts::instance_cull_contract();
        vela::shader::compile_glsl_file(&path, contract)
    };
    let first = compile()?.wgsl;
    for _ in 0..16 {
        assert!(compile()?.wgsl == first, "the WGSL changed between runs");
    }
    Ok(())
}

/// GLSL that the front end takes and computes in another way is an error with the file, the line
/// and what to write instead. What looks like it and is right still compiles.
#[cfg(feature = "glsl")]
#[test]
fn glsl_that_would_be_misread_is_an_error() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, StageMask, compile_glsl_file};
    const HEADER: &str = "// shared\nuint g = 0u;\nbool hit() { g++; return true; }\nbool pure_f() { return g == 0u; }\nbool ray(uint p, out uint t) { t = p; return p > 1u; }\nuint next() { return g++; }\nvoid put(out uint a) { a = 9u; }\nvoid inc(inout uint a, uint b) { a += b; }\n";
    const HEAD: &str = "#version 450\n#include \"misread.h.glsl\"\n#define NEXT d[k++]\nlayout(local_size_x = 1) in;\n";
    const DATA: &str = "layout(std430, set = 0, binding = 0) buffer D { uint d[]; };\n";
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(dir.join("misread.h.glsl"), HEADER)?;
    let compile = |data: &str, body: &str| {
        let path = dir.join("misread.glsl");
        std::fs::write(
            &path,
            format!(
                "{HEAD}{data}void main() {{\nuint k = 0u; uint t; bool a = d[1] > 5u;\n{body}\nd[2] = k + uint(a);\n}}\n"
            ),
        )?;
        let contract = ShaderContract::new("misread")
            .storage_rw(0, 0, "D", StageMask::COMPUTE, None)
            .compute_entry("main", [1, 1, 1]);
        anyhow::Ok(compile_glsl_file(&path, contract).map_err(|error| error.to_string()))
    };
    let turned = "layout(std430, set = 0, binding = 0) buffer D { uint d[8]; uint m[2][3]; };\n";
    for (data, body, line, advice) in [
        (DATA, "d[k++] += 3u;", 8, "uint i = k++;"),
        (DATA, "NEXT *= 3u;", 3, "uint i = k++;"),
        (DATA, "atomicAdd(d[k++], 1u);", 8, "uint i = k++;"),
        (DATA, "atomicAdd(d[next()], 1u);", 8, "uint i = k++;"),
        (DATA, "put(NEXT);", 3, "uint i = k++;"),
        (DATA, "put(d[d[k++]]);", 8, "uint i = k++;"),
        (DATA, "uvec2 p[2]; put(p[k++].x);", 8, "uint i = k++;"),
        (DATA, "uint m[2]; inc(m[k++], 1u);", 8, "uint i = k++;"),
        (DATA, "inc(d[k], k++);", 8, "uint i = k; f(d[i], k++);"),
        (DATA, "a = a && hit();", 8, "a ? f() : false"),
        (DATA, "a = a || k++ > 1u;", 8, "a ? true : f()"),
        (DATA, "if (a && ray(k, t)) k = 1u; k += t;", 8, "a ? f()"),
        (DATA, "a = a && atomicAdd(d[0], 1u) > 0u;", 8, "a ? f()"),
        (
            DATA,
            "do { if (a) continue; k++; } while (k < 3u);",
            8,
            "do { if (!skip)",
        ),
        (turned, "k = m[1][2];", 5, "`uint[3] m[2]`"),
    ] {
        let Err(error) = compile(data, body)? else {
            anyhow::bail!("`{body}` compiles");
        };
        let place = format!("misread.glsl:{line}:");
        assert!(
            error.contains(&place) && error.contains(advice),
            "`{body}`: {error}"
        );
    }
    let rows = "layout(std430, set = 0, binding = 0) buffer D { uint d[8]; uint[3] m[2]; uint s[2][2]; };\n";
    for (data, body) in [
        (
            DATA,
            "d[k] += 3u; d[k++] = 1u; d[k++]++; d[k] += uint(hit());",
        ),
        (DATA, "d[k = 0u] += 3u; put(d[k = 0u]); uint x = d[k++];"),
        (DATA, "atomicAdd(d[k], next()); put(d[k + 1u]);"),
        (DATA, "uint j = 0u; inc(d[k], j++); inc(d[k], d[j++]);"),
        (DATA, "a = a && k > 1u; a = a && pure_f(); a = hit() && a;"),
        (DATA, "a = a ? hit() : pure_f(); if (a) { a = hit(); }"),
        (
            DATA,
            "for (uint i = 0u; i < 3u; i++) { if (a && ray(i, t)) k += t; }",
        ),
        (
            DATA,
            "for (uint i = 0u; i < 3u; i++) { if (a) continue; k++; }",
        ),
        (DATA, "while (k < 3u) { k++; if (a) continue; k++; }"),
        (
            DATA,
            "do { while (k < 3u) { k++; continue; } k++; } while (k < 9u);",
        ),
        (rows, "k = m[1][2] + s[1][0];"),
    ] {
        if let Err(error) = compile(data, body)? {
            anyhow::bail!("`{body}`: {error}");
        }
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
