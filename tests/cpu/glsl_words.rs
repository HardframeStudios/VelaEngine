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
