//! GLSL path defects: preprocessor, contract checks, layouts, atomics, entry linking.
use anyhow::{Result, anyhow};
use std::path::Path;
use vela_audit_shader::{Gpu, open};
use vela_shader::{
    AttrFormat, BindingKind, BindingSpec, ScalarKind, ShaderContract, StageMask, StorageFormat,
    StorageTextureAccess, TextureDim, VertexAttrSpec, VertexStep, compile_glsl_str, preprocess_file,
};

fn short(e: impl std::fmt::Display, n: usize) -> String {
    format!("{e}").replace('\n', " | ").chars().take(n).collect()
}

fn cc(name: &str, stride: Option<u64>) -> ShaderContract {
    ShaderContract::new(name.to_string())
        .storage_rw(0, 0, "data", StageMask::COMPUTE, stride)
        .storage_rw(0, 1, "outp", StageMask::COMPUTE, None)
        .compute_entry("main_cs", [1, 1, 1])
}

fn run(gpu: &Gpu, title: &str, expect: &str, contract: ShaderContract, src: &str, data: Vec<u32>) -> Option<String> {
    println!("== {title}\n   expected {expect}");
    match compile_glsl_str(src, &[], contract) {
        Err(e) => {
            println!("   COMPILE ERR {}", short(e, 420));
            None
        }
        Ok(s) => {
            match gpu.run(&s.wgsl, "main_cs", &[data, vec![0; 16]], 1) {
                Ok(out) => {
                    let f: Vec<f32> = out[1].iter().take(8).map(|&b| f32::from_bits(b)).collect();
                    println!("   got outp u32={:?}\n       f32={f:?}\n       data={:?}", &out[1][..8], &out[0][..out[0].len().min(8)]);
                }
                Err(e) => println!("   GPU ERR {}", short(e, 420)),
            }
            Some(s.wgsl.into_owned())
        }
    }
}

const HEAD: &str = "#version 450\nlayout(local_size_x=1) in;\n";

fn preproc(dir: &Path) -> Result<()> {
    println!("\n#### preprocessor");
    std::fs::create_dir_all(dir.join("a"))?;
    std::fs::create_dir_all(dir.join("b"))?;
    let w = |p: &str, t: &str| std::fs::write(dir.join(p), t);
    w("common.glsl", "#pragma once\nfloat common_fn(float x) { return x; }\n")?;
    w("a/x.glsl", "#include \"../common.glsl\"\n")?;
    w("b/y.glsl", "#include \"../common.glsl\"\n")?;
    w("diamond.glsl", "#version 450\n#include \"a/x.glsl\"\n#include \"b/y.glsl\"\nvoid main() {}\n")?;
    let pp = preprocess_file(dir.join("diamond.glsl"))?;
    println!("P1 diamond through a/../common and b/../common with #pragma once: {} definitions (want 1), files {:?}",
        pp.source.matches("float common_fn").count(), pp.included_files.len());
    w("a/self.glsl", "#include \"../a/self.glsl\"\n")?;
    let exe = std::env::current_exe()?;
    let out = std::process::Command::new(exe).arg("cycle").arg(dir.join("a/self.glsl")).output()?;
    println!("P2 cycle via ../a/self.glsl: {} {}", out.status, short(String::from_utf8_lossy(&out.stdout), 100));
    w("off.glsl", "#version 450\n#if 0\n#include \"missing_platform.glsl\"\n#endif\nvoid main() {}\n")?;
    println!("P3 missing include inside #if 0: {}", preprocess_file(dir.join("off.glsl")).map_or_else(|e| format!("ERR {}", short(e, 160)), |_| "ok".into()));
    w("cmt.glsl", "#version 450\n/*\n#include \"missing.glsl\"\n*/\nvoid main() {}\n")?;
    println!("P4 include inside a block comment: {}", preprocess_file(dir.join("cmt.glsl")).map_or_else(|e| format!("ERR {}", short(e, 160)), |_| "ok".into()));
    w("trail.glsl", "#version 450\n#include \"common.glsl\" // helpers\nvoid main() {}\n")?;
    let t = preprocess_file(dir.join("trail.glsl"))?;
    println!("P5 include with a trailing comment: expanded={} literal #include left={}", t.source.contains("common_fn"), t.source.contains("#include"));
    w("trail_comp.glsl", "#version 450\nlayout(local_size_x=1) in;\n#include \"common.glsl\" // helpers\nvoid main() { float x = common_fn(1.0); }\n")?;
    println!("   compile: {}", vela_shader::compile_glsl_file(dir.join("trail_comp.glsl"), ShaderContract::new("t").compute_entry("m", [1, 1, 1])).map_or_else(|e| format!("ERR {}", short(e, 200)), |_| "ok".into()));
    w("err_inc.glsl", "// l1\n// l2\n// l3\nfloat h() { return undefined_symbol; }\n")?;
    w("err.glsl", "#version 450\nlayout(local_size_x=1) in;\n#include \"err_inc.glsl\"\nvoid main() { float y = h(); }\n")?;
    println!("P6 error in err_inc.glsl:4 reported as: {}", vela_shader::compile_glsl_file(dir.join("err.glsl"), ShaderContract::new("t").compute_entry("m", [1, 1, 1])).map_or_else(|e| short(e, 260), |_| "ok".into()));
    Ok(())
}

fn contracts(gpu: &Gpu) -> Result<()> {
    println!("\n#### contract rejection matrix (want reject unless noted)");
    let say = |name: &str, r: Result<vela_shader::CompiledShader, vela_shader::ShaderError>| {
        println!("{name}: {}", r.map_or_else(|e| format!("rejected: {}", short(e, 150)), |_| "ACCEPTED".into()));
    };
    let vs = "#version 450\n#ifdef STAGE_VERTEX\nlayout(location=0) in vec4 p; layout(location=1) in uint k;\nvoid main() { gl_Position = p + vec4(float(k)); }\n#else\nlayout(set=0,binding=0) uniform U { vec4 tint; };\nlayout(location=0) out vec4 c; void main() { c = tint; }\n#endif\n";
    let base = || ShaderContract::new("c").vertex_entry("vs").fragment_entry("fs");
    let attr = |location, offset, format| VertexAttrSpec { location, offset, format };
    say("C1 fragment uniform declared VERTEX-only", compile_glsl_str(vs, &[], base().uniform(0, 0, "u", StageMask::VERTEX, Some(16))));
    say("C2 vertex stream: no stream for location 0/1", compile_glsl_str(vs, &[], base().uniform(0, 0, "u", StageMask::FRAGMENT, Some(16))));
    say("C3 vertex stream: location 1 is Float32, shader reads uint", compile_glsl_str(vs, &[], base().uniform(0, 0, "u", StageMask::FRAGMENT, Some(16)).vertex_stream(0, 20, VertexStep::Vertex, &[attr(0, 0, AttrFormat::Float32x4), attr(1, 16, AttrFormat::Float32)])));
    say("C4 attribute offset 16 + 4 B past stride 16", compile_glsl_str(vs, &[], base().uniform(0, 0, "u", StageMask::FRAGMENT, Some(16)).vertex_stream(0, 16, VertexStep::Vertex, &[attr(0, 0, AttrFormat::Float32x4), attr(1, 16, AttrFormat::Uint32)])));
    say("C5 uniform size 32 vs 16 (control, must reject)", compile_glsl_str(vs, &[], base().uniform(0, 0, "u", StageMask::FRAGMENT, Some(32))));
    let hdr = format!("{HEAD}layout(set=0,binding=0,std430) buffer A {{ uint n; uint pad[3]; vec4 items[]; }};\nvoid main() {{ items[n] = vec4(1); }}\n");
    say("C6 storage stride 4 declared, header + vec4[] (stride 16) in shader", compile_glsl_str(&hdr, &[], ShaderContract::new("c").storage_rw(0, 0, "a", StageMask::COMPUTE, Some(4)).compute_entry("m", [1, 1, 1])));
    let img = format!("{HEAD}layout(set=0,binding=0,r32f) uniform image2D im;\nvoid main() {{ imageStore(im, ivec2(0), imageLoad(im, ivec2(1)) + 1.0); }}\n");
    say("C7 storage texture declared WriteOnly, shader reads and writes", compile_glsl_str(&img, &[], ShaderContract::new("c").storage_texture_2d(0, 0, "im", StageMask::COMPUTE, StorageFormat::R32Float, StorageTextureAccess::WriteOnly).compute_entry("m", [1, 1, 1])));
    let plain = format!("{HEAD}layout(set=0,binding=0,std430) buffer A {{ uint a[]; }};\nvoid main() {{ a[0] = 1u; }}\n");
    say("C8 override constant that the shader does not have", compile_glsl_str(&plain, &[], ShaderContract::new("c").storage_rw(0, 0, "a", StageMask::COMPUTE, Some(4)).override_const("QUALITY", Some(1), ScalarKind::U32).compute_entry("m", [1, 1, 1])));
    say("C9 read-only contract, writing shader (control, must reject)", compile_glsl_str(&plain, &[], ShaderContract::new("c").storage_ro(0, 0, "a", StageMask::COMPUTE, Some(4)).compute_entry("m", [1, 1, 1])));
    let dup = ShaderContract::new("c").storage_rw(0, 0, "a", StageMask::COMPUTE, Some(4)).with_binding(BindingSpec { group: 0, binding: 0, name: "b".into(), visibility: StageMask::COMPUTE, kind: BindingKind::Texture { dim: TextureDim::D2, sample: vela_shader::SampleKind::Depth, multisampled: false } }).compute_entry("m", [1, 1, 1]);
    say("C10 two specs for one slot", compile_glsl_str(&plain, &[], dup));

    let two = "#version 450\n#ifdef ENTRY_first\nlayout(local_size_x=1) in;\nlayout(set=0,binding=0,std430) readonly buffer P { float charge; float mass; } p;\n#else\nlayout(local_size_x=1) in;\nlayout(set=0,binding=0,std430) readonly buffer P { vec4 charge4; float mass; } p;\n#define charge charge4.x\n#endif\nlayout(set=0,binding=1,std430) buffer O { float o[]; };\nvoid main() {\n#ifdef ENTRY_first\n o[0] = p.mass; o[1] = p.charge;\n#else\n o[0] = p.mass; o[1] = p.charge;\n#endif\n}\n";
    println!("L1 entries declare slot (0,0) as {{float charge, mass}} and {{vec4 charge, float mass}}; data = [1,2,3,4,5,6,7,8]");
    match compile_glsl_str(two, &[], ShaderContract::new("c").storage_ro(0, 0, "p", StageMask::COMPUTE, None).storage_rw(0, 1, "o", StageMask::COMPUTE, Some(4)).compute_entry("first", [1, 1, 1]).compute_entry("second", [1, 1, 1])) {
        Err(e) => println!("   rejected: {}", short(e, 300)),
        Ok(s) => {
            let d: Vec<u32> = (1..9).map(|i| (i as f32).to_bits()).collect();
            for (entry, want) in [("first", "mass=2 charge=1"), ("second", "mass=5 charge=1")] {
                let out = gpu.run(&s.wgsl, entry, &[d.clone(), vec![0; 2]], 1)?;
                println!("   {entry}: want {want}; got mass={} charge={}", f32::from_bits(out[1][0]), f32::from_bits(out[1][1]));
            }
        }
    }
    Ok(())
}

fn layouts(gpu: &Gpu) {
    println!("\n#### std140 / std430 layouts (data word i holds float i)");
    let data: Vec<u32> = (0..64).map(|i| (i as f32).to_bits()).collect();
    let o = "layout(set=0,binding=1,std430) buffer O { float o[]; };\n";
    let cases = [
        ("Y1 std140 SSBO float a[4] (stride 16), then float b", "a[0]=0 a[1]=4 a[2]=8 a[3]=12 b=16",
         "layout(set=0,binding=0,std140) buffer D { float a[4]; float b; };", "o[0]=a[0];o[1]=a[1];o[2]=a[2];o[3]=a[3];o[4]=b;"),
        ("Y2 std430 vec3 + float", "a.z=2 b=3", "layout(set=0,binding=0,std430) buffer D { vec3 a; float b; };", "o[0]=a.z;o[1]=b;"),
        ("Y3 std430 float + vec3 + vec3", "b.x=4 c.x=8", "layout(set=0,binding=0,std430) buffer D { float a; vec3 b; vec3 c; };", "o[0]=b.x;o[1]=c.x;"),
        ("Y4 std430 mat3 then float", "m[1][0]=4 m[2][2]=10 b=12", "layout(set=0,binding=0,std430) buffer D { mat3 m; float b; };", "o[0]=m[1][0];o[1]=m[2][2];o[2]=b;"),
        ("Y5 std140 nested struct {float x;} then float", "s.x=4 b=8", "struct S { float x; };\nlayout(set=0,binding=0,std140) buffer D { float a; S s; float b; };", "o[0]=s.x;o[1]=b;"),
        ("Y6 std140 struct array {float x;} [3]", "s[1].x=4 s[2].x=8 b=12", "struct S { float x; };\nlayout(set=0,binding=0,std140) buffer D { S s[3]; float b; };", "o[0]=s[1].x;o[1]=s[2].x;o[2]=b;"),
        ("Y7 std140 mat2 then float", "m[1][0]=4 b=8", "layout(set=0,binding=0,std140) buffer D { mat2 m; float b; };", "o[0]=m[1][0];o[1]=b;"),
        ("Y8 std430 vec2 arrays", "a[1].y=3 b=4", "layout(set=0,binding=0,std430) buffer D { vec2 a[2]; float b; };", "o[0]=a[1].y;o[1]=b;"),
        ("Y9 std430 struct {vec3 p; float w; float q;}[]", "s[1].p.x=8 s[1].q=12", "struct S { vec3 p; float w; float q; };\nlayout(set=0,binding=0,std430) buffer D { S s[]; };", "o[0]=s[1].p.x;o[1]=s[1].q;"),
        ("Y10 layout(offset=32) member", "b=8", "layout(set=0,binding=0,std430) buffer D { float a; layout(offset=32) float b; };", "o[0]=b;"),
        ("Y11 row_major mat4: M*vec4(1,0,0,0).y with row_major storage", "4 (column-major reads 1)", "layout(set=0,binding=0,std430,row_major) buffer D { mat4 m; };", "o[0]=(m*vec4(1,0,0,0)).y;"),
    ];
    for (title, expect, decl, code) in cases {
        let src = format!("{HEAD}{decl}\n{o}void main() {{ {code} }}\n");
        run(gpu, title, expect, cc("y", None), &src, data.clone());
    }
}

fn atomics(gpu: &Gpu) {
    println!("\n#### atomics");
    let o = "layout(set=0,binding=1,std430) buffer O { uint o[]; };\n";
    let a = |b: &str| format!("{HEAD}layout(set=0,binding=0,std430) buffer D {{ uint d[]; }};\n{o}{b}");
    let cases = [
        ("A1 result used twice", "o=[5,5] d[0]=6", a("void main() { uint i = atomicAdd(d[0], 1u); o[0] = i; o[1] = i; }")),
        ("A2 two atomics in one expression", "o0 = 5 + 6*10 = 65, d0=7", a("void main() { o[0] = atomicAdd(d[0], 1u) + atomicAdd(d[0], 1u) * 10u; }")),
        ("A3 atomic in a short-circuit that must not run", "o0=0 d0=5", a("void main() { bool t = d[1] == 999u; if (t && atomicAdd(d[0], 1u) == 5u) { o[0] = 1u; } }")),
        ("A4 atomic in a ternary arm not taken", "o0=7 d0=5", a("void main() { o[0] = d[1] == 999u ? atomicAdd(d[0], 1u) : 7u; }")),
        ("A5 atomic as a loop condition", "o0=3 d0=9", a("void main() { uint n = 0u; while (atomicAdd(d[0], 1u) < 8u) { n++; } o[0] = n; }")),
        ("A6 atomic in helper with index arg", "o0=5 d0=7", a("uint take(uint k, uint v) { return atomicAdd(d[k], v); } void main() { o[0] = take(0u, 2u); }")),
        ("A7 atomicAdd with side-effect value arg order", "o0=5 d0=12", a("void main() { uint k = 0u; uint v = 7u; o[0] = atomicAdd(d[k++], v); o[1] = k; }")),
        ("A8 atomicMin/Max/Exchange", "o=[5,3,9] d0=1", a("void main() { o[0]=atomicMin(d[0],3u); o[1]=atomicMax(d[0],9u); o[2]=atomicExchange(d[0],1u); }")),
    ];
    for (t, e, src) in cases {
        run(gpu, t, e, cc("a", Some(4)), &src, vec![5, 1, 0, 0]);
    }
    let s = format!("{HEAD}struct Cell {{ uint count; uint plain; float f; uint z; }};\nlayout(set=0,binding=0,std430) buffer D {{ Cell d[]; }};\n{o}void main() {{ uint i = d[0].z; o[0] = atomicAdd(d[i].count, 2u); o[1] = d[i].plain; o[2] = uint(d[i].f); }}");
    let w = run(gpu, "A9 atomic on a struct field through a dynamic index (no contract hint)", "o=[5,1,3] d0=7", cc("a", Some(16)), &s, vec![5, 1, 3f32.to_bits(), 0]);
    if let Some(w) = w {
        println!("   struct: {}", w.lines().take_while(|l| !l.contains("fn ")).collect::<Vec<_>>().join(" "));
    }
    let sh = format!("{HEAD}shared uint cnt[4];\nlayout(set=0,binding=0,std430) buffer D {{ uint d[]; }};\n{o}void main() {{ cnt[1] = 0u; barrier(); atomicAdd(cnt[1], d[0]); memoryBarrierShared(); barrier(); o[0] = cnt[1]; }}");
    run(gpu, "A10 shared atomic array", "o0=5", cc("a", Some(4)), &sh, vec![5, 1, 0, 0]);
    let cas = a("void main() { o[0] = atomicCompSwap(d[0], 5u, 8u); }");
    run(gpu, "A11 atomicCompSwap (core GLSL 450)", "o0=5 d0=8", cc("a", Some(4)), &cas, vec![5, 1, 0, 0]);
    let mb = a("void main() { if (d[0] == 5u) { d[1] = 3u; memoryBarrierBuffer(); o[0] = d[1]; } }");
    if let Some(w) = run(gpu, "A12 memoryBarrierBuffer() in a data-dependent branch (no control barrier in GLSL)", "o0=3, WGSL without a control barrier", cc("a", Some(4)), &mb, vec![5, 1, 0, 0]) {
        println!("   emitted: {:?}", w.lines().filter(|l| l.contains("Barrier")).collect::<Vec<_>>());
    }
    let im = format!("{HEAD}layout(set=0,binding=2,r32f) uniform image2D im;\n{o}void main() {{ imageStore(im, ivec2(0), vec4(1)); memoryBarrierImage(); barrier(); o[0] = uint(imageLoad(im, ivec2(0)).x); }}");
    match compile_glsl_str(&im, &[], ShaderContract::new("i").storage_rw(0, 1, "o", StageMask::COMPUTE, Some(4)).storage_texture_2d(0, 2, "im", StageMask::COMPUTE, StorageFormat::R32Float, StorageTextureAccess::ReadWrite).compute_entry("m", [1, 1, 1])) {
        Ok(s) => println!("== A13 memoryBarrierImage(); barrier(); want textureBarrier; emitted {:?}", s.wgsl.lines().filter(|l| l.contains("Barrier")).collect::<Vec<_>>()),
        Err(e) => println!("== A13 ERR {}", short(e, 300)),
    }
    let sd = "#version 450\nlayout(set=0,binding=0) uniform texture2D t; layout(set=0,binding=1) uniform samplerShadow s;\nlayout(location=0) in vec3 uv; layout(location=0) out vec4 c;\nvoid main() { c = vec4(textureLod(sampler2DShadow(t, s), uv, 2.0)); }\n";
    match compile_glsl_str(sd, &[], ShaderContract::new("i").depth_texture_2d(0, 0, "t", StageMask::FRAGMENT).comparison_sampler(0, 1, "s", StageMask::FRAGMENT).fragment_entry("f")) {
        Ok(s) => println!("== S1 textureLod(sampler2DShadow, uv, 2.0): {:?}", s.wgsl.lines().filter(|l| l.contains("textureSample")).collect::<Vec<_>>()),
        Err(e) => println!("== S1 rejected {}", short(e, 300)),
    }
}

fn control_flow(gpu: &Gpu) {
    println!("\n#### control flow and evaluation order");
    let o = "layout(set=0,binding=1,std430) buffer O { uint o[]; };\n";
    let a = |b: &str| format!("{HEAD}layout(set=0,binding=0,std430) buffer D {{ uint d[]; }};\n{o}{b}");
    let cases = [
        ("F1 continue inside do-while must still test the condition", "o=[2,1]",
         a("void main() { uint i = d[1] - 1u, n = 0u; do { i++; if (i == 2u) continue; n++; } while (i < 2u); o[0] = i; o[1] = n; }")),
        ("F2 && with a side effect on the right", "o=[0,0]",
         a("uint hits; bool hit() { hits++; return true; } void main() { hits = 0u; bool t = d[1] == 999u; o[0] = uint(t && hit()); o[1] = hits; }")),
        ("F3 || with a side effect on the right", "o=[1,0]",
         a("uint hits; bool hit() { hits++; return true; } void main() { hits = 0u; bool t = d[1] == 1u; o[0] = uint(t || hit()); o[1] = hits; }")),
        ("F4 guarded read: i < n && d[i] == x (text below)", "o0=0",
         a("void main() { uint i = d[0]; o[0] = uint(i < d[1] && d[i + 100000u] == 0u); }")),
        ("F5 atomicAdd(d[k++], v): index before the increment", "o=[5,1] d=[12,1]",
         a("void main() { uint k = 0u; o[0] = atomicAdd(d[k++], 7u); o[1] = k; }")),
        ("F6 out argument d[k++]: index before the increment", "d=[9,1] o0=1",
         a("void set(out uint x) { x = 9u; } void main() { uint k = 0u; set(d[k++]); o[0] = k; }")),
        ("F7 compound assignment d[k++] += 3", "d=[8,1] o0=1",
         a("void main() { uint k = 0u; d[k++] += 3u; o[0] = k; }")),
        ("F8 -uint (two's complement)", "o0=4294967291",
         a("void main() { o[0] = -d[0]; }")),
        ("F9 switch fall-through with statements", "o0=3",
         a("void main() { uint r = 0u; switch (d[1]) { case 1u: r += 1u; case 2u: r += 2u; break; default: r = 9u; } o[0] = r; }")),
    ];
    for (t, e, src) in cases {
        let w = run(gpu, t, e, cc("a", Some(4)), &src, vec![5, 1, 0, 0]);
        if let Some(w) = w && (t.starts_with("F4") || t.starts_with("F1")) {
            println!("{}", w.lines().skip_while(|l| !l.contains("_body()")).take(40).map(|l| format!("      {l}\n")).collect::<String>());
        }
    }
    println!("== U1 uniform block (std140) layouts accepted by the contract, WGSL re-validated");
    for (name, size, decl, body) in [
        ("uniform float a[4]; float b", 80u64, "uniform U { float a[4]; float b; };", "o[0]=uint(a[1]+b);"),
        ("uniform {float a; S{float x} s; float b}", 48, "uniform U { float a; S s; float b; };", "o[0]=uint(s.x+b);"),
        ("uniform {vec4 a[2]; float b} (control)", 48, "uniform U { vec4 a[2]; float b; };", "o[0]=uint(a[1].x+b);"),
    ] {
        let src = format!("{HEAD}struct S {{ float x; }};\nlayout(set=0,binding=0,std140) {decl}\n{o}void main() {{ {body} }}\n");
        let c = ShaderContract::new("u").uniform(0, 0, "u", StageMask::COMPUTE, Some(size)).storage_rw(0, 1, "o", StageMask::COMPUTE, Some(4)).compute_entry("main_cs", [1, 1, 1]);
        match compile_glsl_str(&src, &[], c.clone()) {
            Err(e) => println!("   {name}: compile rejected {}", short(e, 200)),
            Ok(s) => println!("   {name}: compile OK with size_bytes={size}; validate_wgsl(own output): {}", c.validate_wgsl(&s.wgsl).map_or_else(|e| format!("FAILS {}", short(e, 200)), |()| "ok".into())),
        }
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some("cycle") {
        let p = args.next().ok_or_else(|| anyhow!("path"))?;
        println!("{}", preprocess_file(p).map_or_else(|e| format!("{:?} chars={}", short(&e, 60), format!("{e}").len()), |_| "ok".into()));
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("vela-audit-pp-{}", std::process::id()));
    preproc(&dir)?;
    std::fs::remove_dir_all(&dir)?;
    let gpu = open()?;
    println!("\nadapter: {}", gpu.info.name);
    contracts(&gpu)?;
    layouts(&gpu);
    atomics(&gpu);
    control_flow(&gpu);
    Ok(())
}
