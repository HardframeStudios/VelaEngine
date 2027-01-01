//! CPU regression tests for verified shader & lighting semantics fixes:
//! - `environment.glsl`: bounds check before loading `probes[id].params` (no OOB UBO load).
//! - `local_lights.glsl` (`C218`): shadow-invariant `spot_cookie_uv` canonical basis.
//! - GLSL `C044` (`float a[2], b;`) and `C056` (compound assign LHS, `atomic*`/`out`/`inout`
//!   arg side effects, `&&`/`||` RHS side effects, `continue` in `do ... while`).
//! - TSL `C289` (`Var::get` snapshot), `C290` (`wgsl_call` vs `wgsl_call_pure`),
//!   `C291` (`loop_range` immutable `end`), `C292` (`while_` condition closure inside loop).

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

#[cfg(feature = "shader")]
#[test]
pub fn tsl_var_get_wgsl_call_loop_range_and_while_semantics() -> anyhow::Result<()> {
    use vela::shader::{
        ShaderContract, StageMask, tsl,
        tsl_ops::{
            Uint, bool_, if_, loop_range, return_void, uint, wgsl_call, wgsl_call_pure, while_,
        },
    };

    // C289: `Var::get` must emit an immutable snapshot BEFORE a subsequent `assign`.
    let c289_contract = ShaderContract::new("tsl_c289")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c289 = tsl::compile(c289_contract, |p| {
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |_| {
            let v = uint(5).to_var_named("v");
            let s = v.get();
            v.assign(uint(9));
            out.store(uint(0), s);
        });
    })?;
    let snap_pos = c289
        .wgsl
        .find("let snap_")
        .ok_or_else(|| anyhow::anyhow!("missing `Var::get` snapshot:\n{}", c289.wgsl))?;
    let assign_pos = c289
        .wgsl
        .find("v_0 = 9u;")
        .ok_or_else(|| anyhow::anyhow!("missing assignment:\n{}", c289.wgsl))?;
    let store_pos = c289
        .wgsl
        .find("out_buf[0u] = snap_")
        .ok_or_else(|| anyhow::anyhow!("store did not use snapshot:\n{}", c289.wgsl))?;
    assert!(
        snap_pos < assign_pos && assign_pos < store_pos,
        "snapshot must precede assign and feed store:\n{}",
        c289.wgsl
    );

    // C290: `wgsl_call` is never CSE'd, dropped by DCE, or hoisted above `if_`/`return_void`,
    // while `wgsl_call_pure` still participates in CSE.
    let c290_contract = ShaderContract::new("tsl_c290")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c290 = tsl::compile(c290_contract, |p| {
        p.wgsl_decl(
            "fn bump() -> u32 { out_buf[3u] = out_buf[3u] + 1u; return out_buf[3u]; }\n\
             fn pure_double(x: u32) -> u32 { return x + x; }",
        );
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |b| {
            let gid = b.global_invocation_id().x();
            if_(gid.gt(uint(10)), || {
                return_void();
            });
            // Two identical impure calls + one unused call must all remain.
            let a: Uint = wgsl_call("bump", &[]);
            let b_val: Uint = wgsl_call("bump", &[]);
            let _: Uint = wgsl_call("bump", &[]);
            // Multi-use inside `if_` must run once inside the `if`, never hoisted above it.
            if_(gid.eq(uint(0)), || {
                let c: Uint = wgsl_call("bump", &[]);
                out.store(uint(0), a + b_val + c + c);
            });
            // Pure helper must still CSE into one call.
            let p1: Uint = wgsl_call_pure("pure_double", &[gid.0]);
            let p2: Uint = wgsl_call_pure("pure_double", &[gid.0]);
            out.store(uint(1), p1 + p2);
        });
    })?;
    let fn_body = c290
        .wgsl
        .split("fn main(")
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("missing `fn main`:\n{}", c290.wgsl))?;
    assert_eq!(
        fn_body.matches("bump()").count(),
        4,
        "all 4 impure `wgsl_call` invocations must run exactly once (no CSE/DCE/dup):\n{fn_body}"
    );
    let ret_pos = fn_body
        .find("return;")
        .ok_or_else(|| anyhow::anyhow!("missing early return:\n{fn_body}"))?;
    let first_bump = fn_body
        .find("bump()")
        .ok_or_else(|| anyhow::anyhow!("missing bump():\n{fn_body}"))?;
    assert!(
        ret_pos < first_bump,
        "`wgsl_call` must not hoist above `return_void`:\n{fn_body}"
    );
    let last_if = fn_body
        .rfind("if (")
        .ok_or_else(|| anyhow::anyhow!("missing inner `if`:\n{fn_body}"))?;
    let last_bump = fn_body
        .rfind("bump()")
        .ok_or_else(|| anyhow::anyhow!("missing inner bump():\n{fn_body}"))?;
    assert!(
        last_if < last_bump,
        "multi-use `wgsl_call` must stay inside its `if_` block:\n{fn_body}"
    );
    assert_eq!(
        fn_body.matches("pure_double(").count(),
        1,
        "`wgsl_call_pure` should still deduplicate via CSE:\n{fn_body}"
    );

    // C291: `loop_range` snapshots `end` into an immutable `let _end_N` before `for`.
    let c291_contract = ShaderContract::new("tsl_c291")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c291 = tsl::compile(c291_contract, |p| {
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |_| {
            let n = uint(4).to_var_named("n");
            loop_range(uint(0), n.get(), |i| {
                n.assign(uint(100));
                out.store(i, i);
            });
        });
    })?;
    let end_let = c291.wgsl.find("let _end_").ok_or_else(|| {
        anyhow::anyhow!("missing immutable loop bound `let _end_`:\n{}", c291.wgsl)
    })?;
    let for_pos = c291
        .wgsl
        .find("for (var ")
        .ok_or_else(|| anyhow::anyhow!("missing `for` loop:\n{}", c291.wgsl))?;
    assert!(
        end_let < for_pos && c291.wgsl.contains("< _end_"),
        "`loop_range` must snapshot `end` before `for`:\n{}",
        c291.wgsl
    );

    // C292: `while_` takes a condition closure and evaluates `Var::get`/`StorageRef::load` inside
    // the loop body on every iteration (never hoisted before the loop).
    let c292_contract = ShaderContract::new("tsl_c292")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c292 = tsl::compile(c292_contract, |p| {
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |_| {
            let v = uint(0).to_var_named("v");
            while_(
                || v.get().lt(out.load(uint(0))),
                || {
                    v.add_assign(uint(1));
                },
            );
            while_(
                || bool_(false),
                || {
                    v.add_assign(uint(1));
                },
            );
            out.store(uint(1), v.get());
        });
    })?;
    let loop_pos = c292.wgsl.find("loop {").ok_or_else(|| {
        anyhow::anyhow!("stateful `while_` must lower to `loop {{`:\n{}", c292.wgsl)
    })?;
    let snap_in_loop = c292.wgsl.find("let snap_").ok_or_else(|| {
        anyhow::anyhow!("missing `Var::get` snapshot in `while_`:\n{}", c292.wgsl)
    })?;
    let load_in_loop = c292
        .wgsl
        .find("let load_")
        .ok_or_else(|| anyhow::anyhow!("missing `StorageRef::load` in `while_`:\n{}", c292.wgsl))?;
    let break_pos = c292.wgsl.find("break;").ok_or_else(|| {
        anyhow::anyhow!("missing `break;` exit check in `while_`:\n{}", c292.wgsl)
    })?;
    assert!(
        loop_pos < snap_in_loop && loop_pos < load_in_loop && load_in_loop < break_pos,
        "`while_` condition loads/snapshots must stay inside `loop {{` before `break;`:\n{}",
        c292.wgsl
    );
    assert!(
        c292.wgsl.contains("while (false) {"),
        "pure `while_` condition should still emit concise `while (...)`:\n{}",
        c292.wgsl
    );
    Ok(())
}
