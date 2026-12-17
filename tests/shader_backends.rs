//! Every shader through every naga backend, on the CPU and without a video adapter. The last three
//! tests also run the results on one, and skip themselves where there is none.
//!
//! A driver only ever runs one of these writers, so a shader that works on Metal says nothing about
//! Vulkan. Run with `--all-features` to cover every variant the engine can ship.
#![cfg(all(feature = "gpu", feature = "glsl", not(target_arch = "wasm32")))]

use naga::{
    ShaderStage, back,
    proc::{BoundsCheckPolicies, BoundsCheckPolicy},
    valid::{Capabilities, ModuleInfo, ValidationFlags, Validator},
};
use std::{
    collections::HashSet,
    panic::AssertUnwindSafe,
    path::Path,
    sync::{Mutex, MutexGuard, PoisonError},
};
use vela::{
    gpu::{self, wgpu as w},
    prelude::*,
    shader::{self, BindingKind, CompiledShader, ShaderError, StageMask, compile_glsl_str},
    workers,
};

pub type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// A preprocessor symbol, whether the build script sets it now, and the symbol it depends on.
pub type Switch = (&'static str, bool, Option<&'static str>);

/// Switches of `build.rs`. The first three are never set by it: `scene_textured.glsl` and
/// `scene_pbr.glsl` define two of them, and the third belongs to the lighting crate.
pub const ROOT_SWITCHES: &[Switch] = &[
    ("VELA_TEXTURES", false, None),
    ("VELA_PBR", false, None),
    ("VELA_MATERIALS", false, None),
    ("VELA_BUCKETS", cfg!(feature = "texture-buckets"), None),
    ("VELA_MORPHS", cfg!(feature = "morph-targets"), None),
];

/// Switches of `crates/vela-lighting/build.rs`.
#[cfg(any(feature = "csm", feature = "hdr"))]
pub const LIGHTING_SWITCHES: &[Switch] = &[
    ("VELA_SSR", cfg!(feature = "ssr"), None),
    ("VELA_IBL", cfg!(feature = "ibl"), None),
    ("VELA_MATERIALS", cfg!(feature = "advanced-lighting"), None),
    ("VELA_BUCKETS", cfg!(feature = "texture-buckets"), None),
    (
        "VELA_DAG_UVS",
        cfg!(feature = "textured-geometry"),
        Some("VELA_MATERIALS"),
    ),
    (
        "VELA_BLEND",
        cfg!(feature = "hdr-transparency"),
        Some("VELA_MATERIALS"),
    ),
];

/// Switches of `crates/vela-post/build.rs`.
#[cfg(feature = "post")]
pub const POST_SWITCHES: &[Switch] = &[
    ("VELA_UPSCALE", cfg!(feature = "temporal-upscaling"), None),
    ("VELA_DEFORMATION", cfg!(feature = "gpu-skinning"), None),
];

/// Shaders whose contract exists only with a feature: `(file stem, enabled)`.
pub const OPTIONAL_SHADERS: [(&str, bool); 4] = [
    ("scene_textured", cfg!(feature = "textures")),
    ("scene_pbr", cfg!(feature = "pbr")),
    ("skinning", cfg!(feature = "gpu-skinning")),
    (
        "deformation",
        cfg!(all(feature = "gpu-skinning", feature = "post")),
    ),
];

/// Every form an `out` / `inout` argument can take. `values` receives what the calls left behind.
pub const ARGUMENT_FORMS: &str = r#"#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) buffer Values { float values[]; };
struct Inner { vec3 normal; float weight; };
struct Outer { Inner inner; float list[3]; mat3 basis; };
Inner private_inner;
float private_both;
void twice(inout vec3 v) { v = v * 2.0; }
void add_ten(inout float f) { f = f + 10.0; }
void seven(out float f) { f = 7.0; }
void count(out mat3 m) { m = mat3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0); }
void step_on(inout float f, inout int i) { f = f + 1.0; i = i + 1; }
float pair(inout float a, inout float b) { a = a + 1.0; b = b + 2.0; return a + b; }
void forwarded(inout Outer o, int i) { twice(o.inner.normal); add_ten(o.list[i]); }
void next(inout int i) { i = i + 1; }
void part_and_whole(inout float f, inout Inner i) { f = f + 1.0; i.weight = i.weight + 2.0; }
void whole_and_part(inout Inner i, inout float f) { i.weight = i.weight + 2.0; f = f + 1.0; }
void main() {
    Outer o;
    o.inner = Inner(vec3(1.0, 2.0, 3.0), 4.0);
    o.list[0] = 0.0; o.list[1] = 1.0; o.list[2] = 2.0;
    o.basis = mat3(1.0);
    twice(o.inner.normal);             // member of a member
    values[0] = o.inner.normal.y;
    add_ten(o.inner.weight);           // scalar member
    values[1] = o.inner.weight;
    add_ten(o.inner.normal.z);         // vector component
    values[2] = o.inner.normal.z;
    twice(o.basis[1]);                 // matrix column
    values[3] = o.basis[1].y;
    seven(o.list[2]);                  // array element, constant index
    values[4] = o.list[2];
    int at = 1;
    step_on(o.list[at], at);           // the callee changes the index
    values[5] = o.list[1] * 10.0 + float(at);
    forwarded(o, 0);                   // part of a parameter
    values[6] = o.inner.normal.x + o.list[0];
    count(o.basis);                    // matrix member
    values[7] = o.basis[0].x + o.basis[1].x * 10.0 + o.basis[2].z * 100.0;
    private_inner.normal = vec3(5.0);
    twice(private_inner.normal);       // part of a module variable
    values[8] = private_inner.normal.x;
    float both = 1.0;
    float sum = pair(both, both);      // one variable, two parameters
    values[9] = sum * 10.0 + both;
    int index[2]; index[0] = 0; index[1] = 0;
    float turns = 0.0;
    for (; index[0] < 3; next(index[0])) {   // loop step, branch and switch
        turns = turns + 1.0;
        if (turns > 8.0) { break; }    // a lost copy must fail the test, not hang the GPU
        if (index[0] == 1) { next(index[1]); } else { twice(o.inner.normal); }
        switch (index[0]) { case 2: next(index[1]); break; default: break; }
    }
    values[10] = turns * 10.0 + float(index[1]);
    vec4 wide = vec4(1.0, 2.0, 3.0, 4.0);
    twice(wide.zyx);                   // swizzle
    values[11] = wide.x + wide.y * 10.0 + wide.z * 100.0 + wide.w * 1000.0;
    Inner mixed = Inner(vec3(0.0), 1.0);
    part_and_whole(mixed.weight, mixed);     // a part, then the whole: the last one stays
    values[12] = mixed.weight;
    mixed.weight = 1.0;
    whole_and_part(mixed, mixed.weight);
    values[13] = mixed.weight;
    private_both = 1.0;
    float private_sum = pair(private_both, private_both);
    values[14] = private_sum * 10.0 + private_both;
}
"#;

/// `values` after [`ARGUMENT_FORMS`], by the copy-in/copy-out rule of GLSL 4.50 section 6.1.1.
/// GLSL leaves the order of copying out open; `ir_calls` promises the order of the arguments.
pub const ARGUMENT_VALUES: [f32; 15] = [
    4.0, 14.0, 16.0, 2.0, 7.0, 22.0, 14.0, 941.0, 10.0, 53.0, 32.0, 4642.0, 3.0, 2.0, 53.0,
];

pub fn argument_forms() -> Result<CompiledShader, ShaderError> {
    let contract = ShaderContract::new("argument_forms")
        .storage_rw(0, 0, "values", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    compile_glsl_str(ARGUMENT_FORMS, &[], contract)
}

/// Run one writer. A panic inside naga becomes an ordinary failure, so one run lists them all.
pub fn attempt(
    failures: &mut Vec<String>,
    place: &str,
    write: impl FnOnce() -> Result<(), String>,
) {
    match std::panic::catch_unwind(AssertUnwindSafe(write)) {
        Ok(Ok(())) => {}
        Ok(Err(error)) => failures.push(format!("{place}: {error}")),
        Err(_) => failures.push(format!("{place}: naga panicked, see the message above")),
    }
}

/// Translate each entry point of `wgsl` as `wgpu` would on Vulkan, Metal, DirectX 12 and GLES.
/// Returns the number of entry points and one line per failure.
pub fn translate(name: &str, wgsl: &str) -> (usize, Vec<String>) {
    let checked = naga::front::wgsl::parse_str(wgsl)
        .map_err(|error| error.emit_to_string(wgsl))
        .and_then(|module| {
            Validator::new(ValidationFlags::all(), Capabilities::all())
                .validate(&module)
                .map_err(|error| error.emit_to_string(wgsl))
                .map(|info| (module, info))
        });
    let (module, info) = match checked {
        Ok(checked) => checked,
        Err(error) => return (0, vec![format!("{name}: {error}")]),
    };
    let mut failures = Vec::with_capacity(8);
    for entry in &module.entry_points {
        let place = |backend: &str| format!("{name}::{} to {backend}", entry.name);
        for policy in [BoundsCheckPolicy::Restrict, BoundsCheckPolicy::Unchecked] {
            attempt(
                &mut failures,
                &place(&format!("SPIR-V ({policy:?})")),
                || write_spirv(&module, &info, entry.stage, &entry.name, policy),
            );
        }
        attempt(&mut failures, &place("MSL"), || {
            let options = back::msl::Options {
                lang_version: (2, 4),
                fake_missing_bindings: true,
                ..Default::default()
            };
            let pipeline = back::msl::PipelineOptions {
                entry_point: Some((entry.stage, entry.name.clone())),
                ..Default::default()
            };
            back::msl::write_string(&module, &info, &options, &pipeline)
                .map(drop)
                .map_err(|error| error.to_string())
        });
        attempt(&mut failures, &place("HLSL"), || {
            let options = back::hlsl::Options {
                shader_model: back::hlsl::ShaderModel::V6_0,
                fake_missing_bindings: true,
                ..Default::default()
            };
            let pipeline = back::hlsl::PipelineOptions {
                entry_point: Some((entry.stage, entry.name.clone())),
            };
            let mut out = String::with_capacity(wgsl.len() * 2);
            back::hlsl::Writer::new(&mut out, &options, &pipeline)
                .write(&module, &info, None)
                .map(drop)
                .map_err(|error| error.to_string())
        });
        attempt(&mut failures, &place("GLSL ES 3.10"), || {
            let options = back::glsl::Options {
                version: back::glsl::Version::new_gles(310),
                ..Default::default()
            };
            let pipeline = back::glsl::PipelineOptions {
                shader_stage: entry.stage,
                entry_point: entry.name.clone(),
                multiview: None,
            };
            let mut out = String::with_capacity(wgsl.len() * 2);
            let policies = BoundsCheckPolicies::default();
            back::glsl::Writer::new(&mut out, &module, &info, &options, &pipeline, policies)
                .and_then(|mut writer| writer.write())
                .map(drop)
                .map_err(|error| error.to_string())
        });
    }
    (module.entry_points.len(), failures)
}

/// `Restrict` is what `wgpu` uses for checked modules, `Unchecked` for trusted ones.
pub fn write_spirv(
    module: &naga::Module,
    info: &ModuleInfo,
    stage: ShaderStage,
    entry: &str,
    policy: BoundsCheckPolicy,
) -> Result<(), String> {
    let options = back::spv::Options {
        bounds_check_policies: BoundsCheckPolicies {
            index: policy,
            buffer: policy,
            image_load: policy,
            binding_array: policy,
        },
        ..Default::default()
    };
    let pipeline = back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry.to_owned(),
    };
    back::spv::write_vec(module, info, &options, Some(&pipeline))
        .map(drop)
        .map_err(|error| error.to_string())
}

/// `VELA_*` symbols that `source` tests but does not define itself.
pub fn switches_in(source: &str) -> HashSet<&str> {
    let symbols = |directive: &'static str| {
        source
            .lines()
            .map(str::trim_start)
            .filter(move |line| line.starts_with(directive))
            .flat_map(|line| line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_'))
            .filter(|word| word.starts_with("VELA_"))
    };
    let defined: HashSet<&str> = symbols("#define").collect();
    symbols("#if")
        .chain(symbols("#elif"))
        .filter(|symbol| !defined.contains(symbol))
        .collect()
}

/// The shaders of one crate: GLSL directory, contracts, and the switches its build script sets.
pub type ShaderSet = (&'static str, Vec<ShaderContract>, &'static [Switch]);

pub fn shader_sets() -> Vec<ShaderSet> {
    vec![
        ("src/shaders", shader::all_root_contracts(), ROOT_SWITCHES),
        #[cfg(any(feature = "csm", feature = "hdr"))]
        (
            "crates/vela-lighting/src/shaders",
            vela::lighting::contracts::all_lighting_contracts(),
            LIGHTING_SWITCHES,
        ),
        #[cfg(feature = "post")]
        (
            "crates/vela-post/src/shaders",
            vec![vela::post::contracts::post_contract()],
            POST_SWITCHES,
        ),
    ]
}

/// Fail if a directory holds a shader with entry points that no contract names.
pub fn require_contracts(directory: &Path, contracts: &[ShaderContract]) -> TestResult {
    let mut included = HashSet::with_capacity(16);
    let mut entries = Vec::with_capacity(16);
    for file in std::fs::read_dir(directory)? {
        let path = file?.path();
        let source = std::fs::read_to_string(&path)?;
        included.extend(
            source
                .lines()
                .filter_map(|line| shader::glsl::parse_include_directive(line.trim()))
                .map(str::to_owned),
        );
        if source.contains("void main()") {
            entries.push(path);
        }
    }
    for path in entries {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let off = OPTIONAL_SHADERS.contains(&(stem.as_ref(), false));
        if !off && !included.contains(name.as_ref()) && !contracts.iter().any(|c| c.name == stem) {
            return Err(format!("{} is in no shader contract", path.display()).into());
        }
    }
    Ok(())
}

#[test]
fn every_entry_point_translates_to_every_backend() -> TestResult {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut jobs = Vec::with_capacity(128);
    for (directory, contracts, switches) in shader_sets() {
        let directory = root.join(directory);
        require_contracts(&directory, &contracts)?;
        for mut contract in contracts {
            let path = directory.join(format!("{}.glsl", contract.name));
            let source = shader::preprocess_file(&path)?;
            // Block sizes belong to the shipped variant, which the build script checks.
            for binding in &mut contract.bindings {
                match &mut binding.kind {
                    BindingKind::Uniform { size_bytes, .. } => *size_bytes = None,
                    BindingKind::Storage { stride_bytes, .. } => *stride_bytes = None,
                    _ => {}
                }
            }
            let tested = switches_in(&source.source);
            if let Some(unknown) = tested
                .iter()
                .find(|symbol| !switches.iter().any(|(known, ..)| known == *symbol))
            {
                return Err(format!("{}: no switch table has {unknown}", path.display()).into());
            }
            let enabled: Vec<_> = switches
                .iter()
                .filter(|(symbol, on, _)| *on && tested.contains(symbol))
                .collect();
            let mut covered = HashSet::with_capacity(enabled.len());
            for mask in 0..1_u32 << enabled.len() {
                let chosen: Vec<_> = enabled
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| mask >> bit & 1 == 1)
                    .map(|(_, switch)| **switch)
                    .collect();
                let has = |needed: &str| chosen.iter().any(|(symbol, ..)| *symbol == needed);
                // A dependency counts only where the shader can see it: tonemap.glsl tests
                // VELA_BLEND and not VELA_MATERIALS.
                let met = |needed: &str| !tested.contains(needed) || has(needed);
                if !chosen.iter().all(|(.., needs)| needs.is_none_or(met)) {
                    continue;
                }
                let defines: String = chosen
                    .iter()
                    .map(|(symbol, ..)| format!("\n#define {symbol} 1"))
                    .collect();
                covered.extend(chosen.iter().map(|(symbol, ..)| *symbol));
                let mut variant = source.clone();
                variant.source.insert_str("#version 450".len(), &defines);
                let name = format!("{}{}", contract.name, defines.replace("\n#define", ""));
                jobs.push((name, variant, contract.clone()));
            }
            if let Some((lost, ..)) = enabled.iter().find(|(s, ..)| !covered.contains(s)) {
                return Err(format!("{}: no variant sets {lost}", path.display()).into());
            }
        }
    }
    let results = workers::parallel_map(jobs.len(), workers::cpu_count(), |index| {
        let (name, source, contract) = &jobs[index];
        match shader::glsl::compile_preprocessed(source.clone(), contract.clone()) {
            Ok(compiled) => translate(name, &compiled.wgsl),
            Err(error) => (0, vec![format!("{name}: {error}")]),
        }
    });
    let entries: usize = results.iter().map(|(entries, _)| entries).sum();
    let failures: Vec<_> = results.into_iter().flat_map(|(_, lines)| lines).collect();
    println!("{} variants, {entries} entry points", jobs.len());
    assert!(
        failures.is_empty(),
        "{} of {entries} entry points in {} variants:\n{}",
        failures.len(),
        jobs.len(),
        failures.join("\n")
    );
    Ok(())
}

#[test]
fn node_material_translates_to_every_backend() -> TestResult {
    let compiled = NodeMaterial::standard().compile()?;
    let (entries, failures) = translate("node_material", &compiled.wgsl);
    assert!(entries > 0 && failures.is_empty(), "{failures:#?}");
    Ok(())
}

#[test]
fn every_inout_argument_form_translates_to_every_backend() -> TestResult {
    let compiled = argument_forms()?;
    let (entries, failures) = translate("argument_forms", &compiled.wgsl);
    assert_eq!((entries, failures), (1, Vec::new()), "{}", compiled.wgsl);
    Ok(())
}

#[test]
fn wgsl_pointer_to_a_part_is_an_error_with_a_line_and_a_remedy() -> TestResult {
    let contract = || ShaderContract::new("raw").compute_entry("main", [1, 1, 1]);
    let source = |call: &str| {
        format!(
            "struct S {{ n: vec3<f32>, list: array<f32, 2> }}\n\
             fn twice(v: ptr<function, vec3<f32>>) {{ *v = *v * 2.0; }}\n\
             fn add(f: ptr<function, f32>) {{ *f = *f + 1.0; }}\n\
             fn inner(s: ptr<function, S>) {{ {call} }}\n\
             @compute @workgroup_size(1, 1, 1) fn main() {{\n\
             var s: S; inner(&s);\n}}\n"
        )
    };
    let in_entry = source("").replace("inner(&s);", "\ntwice(&s.n);");
    let rejected = CompiledShader::from_wgsl(contract(), in_entry);
    assert!(
        matches!(&rejected, Err(ShaderError::Validation(m)) if m.starts_with("line 7:")),
        "{rejected:?}"
    );
    for call in [
        "twice(&(*s).n);",
        "add(&(*s).list[1]);",
        "if (*s).n.x > 0.0 { let p = &(*s).n; twice(p); }",
        "loop { if (*s).n.x > 9.0 { break; } continuing { twice(&(*s).n); } }",
    ] {
        match CompiledShader::from_wgsl(contract(), source(call)) {
            Err(ShaderError::Validation(message)) => {
                assert!(message.starts_with("line 4:"), "{call}: {message}");
                assert!(message.contains("local `var`"), "{call}: {message}");
            }
            other => return Err(format!("{call} was not rejected: {other:?}").into()),
        }
    }
    let whole = "var n = (*s).n; twice(&n); (*s).n = n;";
    let compiled = CompiledShader::from_wgsl(contract(), source(whole))?;
    assert_eq!(translate("whole", &compiled.wgsl), (1, Vec::new()));
    Ok(())
}

/// GLSL bodies never sit in the entry point itself, so this module comes from WGSL.
#[test]
fn calls_made_by_an_entry_point_are_lowered_too() -> TestResult {
    let wgsl = "fn twice(v: ptr<function, vec3<f32>>) { *v = *v * 2.0; }\n\
                @compute @workgroup_size(1) fn main() {\n\
                var list: array<vec3<f32>, 2>; twice(&list[1]);\n}\n";
    let mut module = naga::front::wgsl::parse_str(wgsl)?;
    shader::ir_calls::lower_partial_pointer_arguments(&mut module);
    let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
    let lowered = back::wgsl::write_string(&module, &info, back::wgsl::WriterFlags::empty())?;
    assert_eq!(translate("entry", &lowered), (1, Vec::new()), "{lowered}");
    Ok(())
}

/// A `private` pointer cannot become a local copy: lowering leaves it, and the check names the
/// right kind of variable.
#[test]
fn private_pointers_are_left_alone_and_get_their_own_remedy() -> TestResult {
    let source = |call: &str| {
        format!(
            "var<private> list: array<f32, 2>;\nvar<private> one: f32;\n\
             fn add(f: ptr<private, f32>) {{ *f = *f + 1.0; }}\n\
             @compute @workgroup_size(1) fn main() {{ {call} }}\n"
        )
    };
    let partial = source("add(&list[1]);");
    let mut module = naga::front::wgsl::parse_str(&partial)?;
    shader::ir_calls::lower_partial_pointer_arguments(&mut module);
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
    let contract = || ShaderContract::new("raw").compute_entry("main", [1, 1, 1]);
    match CompiledShader::from_wgsl(contract(), partial) {
        Err(ShaderError::Validation(message)) => {
            assert!(message.starts_with("line 4:"), "{message}");
            assert!(message.contains("`var<private>`"), "{message}");
            assert!(!message.contains("local `var`"), "{message}");
        }
        other => return Err(format!("not rejected: {other:?}").into()),
    }
    let whole = CompiledShader::from_wgsl(contract(), source("add(&one);"))?;
    assert_eq!(translate("private", &whole.wgsl), (1, Vec::new()));
    Ok(())
}

/// A material as a user writes it for `Renderer::with_glsl`, with parts of a struct as `inout`.
pub const USER_MATERIAL: &str = r#"#version 450
layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 clip; mat4 shadow; vec4 eye; vec4 parallel;
    vec4 sun; vec4 radiance; vec4 sky; vec4 ground;
} frame;
struct Instance { vec4 a; vec4 b; vec4 c; vec4 base; vec4 glow; };
layout(set = 0, binding = 1) uniform texture2D shadow_map;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;
layout(std430, set = 0, binding = 3) readonly buffer InstancesBuf { Instance instances[]; };
#ifdef STAGE_VERTEX
layout(location = 0) in vec3 i_p; layout(location = 2) in uint i_row;
vec4 world() {
    Instance inst = instances[i_row & 0x03ffffffu];
    vec4 p = vec4(i_p, 1.0);
    return vec4(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p), 1.0);
}
#endif
#ifdef ENTRY_depth
void main() { gl_Position = frame.shadow * world(); }
#endif
#ifdef ENTRY_vertex
void main() { gl_Position = frame.clip * world(); }
#endif
#ifdef ENTRY_fragment
layout(location = 0) out vec4 o_color;
struct Paint { vec3 color; float level; };
void twice(inout vec3 v) { v = v * 2.0; }
void raise(inout float f) { f = f + 0.25; }
void main() {
    Paint paint = Paint(vec3(0.125, 0.25, 0.0), 0.5);
    twice(paint.color);
    raise(paint.level);
    float lit = 1.0;                   // the renderer binds the shadow map, so it must be used
    if (frame.radiance.w != 0.0) {
        lit = texture(sampler2DShadow(shadow_map, shadow_sampler), vec3(0.5));
    }
    o_color = vec4(paint.color.xy, paint.level, 1.0) * lit;
}
#endif
"#;

/// `PostProcessor::set_pre_tonemap` takes the body of `custom_tonemap`. This one closes it, adds
/// helpers of its own and puts `graded` in its place.
#[cfg(feature = "post")]
pub const USER_TONEMAP: &str = "return radiance; }
struct Grade { vec3 color; float gain; };
void halve(inout vec3 v) { v = v * 0.5; }
vec3 graded(vec3 radiance, vec2 uv) {
    Grade grade = Grade(radiance, 1.0);
    halve(grade.color);
    return grade.color * grade.gain;
}
#define custom_tonemap graded
vec3 rest() { return vec3(0.0);";

#[test]
fn user_shaders_with_partial_inout_arguments_translate_to_every_backend() -> TestResult {
    let material = compile_glsl_str(USER_MATERIAL, &[], shader::scene_contract())?;
    assert_eq!(translate("material", &material.wgsl), (3, Vec::new()));
    #[cfg(feature = "post")]
    {
        let tonemap = vela::post::graph::custom_tonemap_shader(USER_TONEMAP)?;
        assert!(tonemap.wgsl.contains("halve("), "{}", tonemap.wgsl);
        assert_eq!(translate("tonemap", &tonemap.wgsl), (2, Vec::new()));
    }
    Ok(())
}

/// Vulkan loaders crash when several threads open devices at once, so the tests below take turns.
pub static DEVICE_TURN: Mutex<()> = Mutex::new(());

/// A device and the turn to use it, or `None` without an adapter.
pub fn open_device() -> TestResult<Option<(MutexGuard<'static, ()>, w::Device, w::Queue)>> {
    let turn = DEVICE_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let instance = w::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipped: no adapter");
        return Ok(None);
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    Ok(Some((turn, device, queue)))
}

/// Submit `encoder`, then read all of `staging`.
pub fn submit_and_read(
    device: &w::Device,
    queue: &w::Queue,
    encoder: w::CommandEncoder,
    staging: &w::Buffer,
) -> TestResult<Vec<u8>> {
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(w::MapMode::Read, |_| ());
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(staging.slice(..).get_mapped_range()?.to_vec())
}

pub const TARGET_SIZE: u32 = 64;

pub fn render_target(device: &w::Device) -> w::Texture {
    device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8Unorm,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Fail unless the pixel in the middle of `target` is within one step of `expected`.
pub fn expect_middle_pixel(
    device: &w::Device,
    queue: &w::Queue,
    target: &w::Texture,
    expected: [u8; 4],
) -> TestResult {
    let staging = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 4,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut source = target.as_image_copy();
    source.origin = w::Origin3d {
        x: TARGET_SIZE / 2,
        y: TARGET_SIZE / 2,
        z: 0,
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        source,
        w::TexelCopyBufferInfo {
            buffer: &staging,
            layout: Default::default(),
        },
        w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let pixel = submit_and_read(device, queue, encoder, &staging)?;
    assert!(
        pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
        "{pixel:?} is not {expected:?}"
    );
    Ok(())
}

#[test]
fn renderer_with_glsl_draws_a_partial_inout_material() -> TestResult {
    let Some((_turn, device, queue)) = open_device()? else {
        return Ok(());
    };
    let mut scene = Scene::new();
    scene
        .add("box")
        .with(Mesh::new(Geometry::box_geometry(2., 2., 2.)?, 0xffffff));
    let camera = scene
        .add("camera")
        .at(0., 0., 5.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let target = render_target(&device);
    let mut renderer = gpu::Renderer::with_glsl(&device, target.format(), 1, USER_MATERIAL, &[])?;
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, camera, &view)?;
    expect_middle_pixel(&device, &queue, &target, [64, 128, 191, 255])
}

#[cfg(feature = "post")]
#[test]
fn set_pre_tonemap_runs_a_partial_inout_body() -> TestResult {
    use vela::{
        lighting::{LightingPipeline, STAGE_HDR},
        post::PostSettings,
    };
    let Some((_turn, device, queue)) = open_device()? else {
        return Ok(());
    };
    let mut scene = Scene::new();
    scene.background = Vec3::new(1., 0.5, 0.25);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let target = render_target(&device);
    let view = target.create_view(&Default::default());
    let (width, height) = (target.width(), target.height());
    let mut pipe = LightingPipeline::new(&device, &queue, target.format(), width, height, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.exposure = 1.;
    pipe.enable_post(PostSettings::linear());
    pipe.render(&queue, &mut scene, camera, &view)?;
    expect_middle_pixel(&device, &queue, &target, [255, 128, 64, 255])?;
    let post = pipe.post.as_mut().ok_or("no post processor")?;
    post.set_pre_tonemap(Some(USER_TONEMAP))?;
    pipe.render(&queue, &mut scene, camera, &view)?;
    expect_middle_pixel(&device, &queue, &target, [128, 64, 32, 255])
}

/// The copies must also give the right numbers.
#[test]
fn inout_arguments_copy_in_and_out_on_the_gpu() -> TestResult {
    let compiled = argument_forms()?;
    let Some((_turn, device, queue)) = open_device()? else {
        return Ok(());
    };
    let size = size_of_val(&ARGUMENT_VALUES) as u64;
    let buffer = |usage| {
        device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let values = buffer(w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC);
    let staging = buffer(w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ);
    let module = shader::create_shader_module(&device, &compiled, Some("argument forms"));
    let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: shader::FAST_PIPELINE_OPTIONS,
        cache: None,
    });
    let bindings = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: values.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&values, 0, &staging, 0, size);
    let bytes = submit_and_read(&device, &queue, encoder, &staging)?;
    let read: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    assert_eq!(read, ARGUMENT_VALUES, "{}", compiled.wgsl);
    Ok(())
}
