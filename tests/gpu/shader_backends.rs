//! Every shader through every naga backend, on the CPU and without a video adapter. The last test
//! also runs the `inout` copies on one, and skips itself where there is none.
//!
//! A driver only ever runs one of these writers, so a shader that works on Metal says nothing about
//! Vulkan. Run with `--all-features` to cover every variant the engine can ship.
#![cfg(all(feature = "gpu", feature = "glsl", not(target_arch = "wasm32")))]

use crate::support;
use naga::{
    ShaderStage, back,
    proc::{BoundsCheckPolicies, BoundsCheckPolicy},
    valid::{Capabilities, ModuleInfo, ValidationFlags, Validator},
};
use std::{
    collections::HashSet,
    panic::{AssertUnwindSafe, resume_unwind},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};
use vela::{
    gpu::wgpu as w,
    prelude::*,
    shader::{
        self, BindingKind, CompiledShader, ShaderError, StageMask, compile_glsl_str,
        glsl::PreprocessedGlsl,
    },
    workers,
};

#[cfg(feature = "optics")]
#[path = "../../examples/optics/sky_shader.rs"]
pub mod sky_shader;

pub type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// A preprocessor symbol, whether the build script sets it now, and the symbol it depends on.
pub type Switch = (&'static str, bool, Option<&'static str>);

/// The scene wrappers set the first three switches. The fourth belongs to lighting.
pub const ROOT_SWITCHES: &[Switch] = &[
    ("VELA_TEXTURES", false, None),
    ("VELA_VERTEX_COLORS", false, None),
    ("VELA_PBR", false, None),
    ("VELA_MATERIALS", false, None),
    ("VELA_BUCKETS", cfg!(feature = "texture-buckets"), None),
    (
        "VELA_BUCKETS_4",
        cfg!(feature = "texture-buckets-4"),
        Some("VELA_BUCKETS"),
    ),
    ("VELA_PARALLAX", cfg!(feature = "pbr-parallax"), None),
    ("VELA_FORWARD_GLASS", cfg!(feature = "pbr-glass"), None),
    ("VELA_FORWARD_TRANSMITTANCE", false, None),
    ("VELA_FORWARD_HOOK", false, None),
    ("VELA_UV_PHASE", cfg!(feature = "instance-uv-phase"), None),
    ("VELA_MORPHS", cfg!(feature = "morph-targets"), None),
    ("VELA_PANELS", cfg!(feature = "ui-kit"), None),
];

/// Switches of `crates/vela-lighting/build.rs`.
#[cfg(any(feature = "csm", feature = "hdr"))]
pub const LIGHTING_SWITCHES: &[Switch] = &[
    // Set for whole contracts, see `variant`.
    ("VELA_BAKED", false, None),
    ("VELA_VERTEX_COLORS", false, None),
    ("VELA_TINT_TARGET", false, None),
    ("VELA_APP_SURFACE", false, None),
    ("VELA_MIP_BLUR", cfg!(feature = "mip-blur"), None),
    (
        "VELA_AERIAL",
        cfg!(feature = "aerial-perspective"),
        Some("VELA_FOG"),
    ),
    (
        "VELA_SUNSET_CLOUDS",
        cfg!(feature = "sunset-clouds"),
        Some("VELA_FOG"),
    ),
    ("VELA_SSR", cfg!(feature = "ssr"), None),
    (
        "VELA_LATE_HDR",
        cfg!(any(feature = "hdr-transparency", feature = "transmission")),
        None,
    ),
    (
        "VELA_COLORED_SHADOWS",
        cfg!(feature = "transmission-shadows"),
        None,
    ),
    ("VELA_IBL", cfg!(feature = "ibl"), None),
    ("VELA_MATERIALS", cfg!(feature = "advanced-lighting"), None),
    (
        "VELA_PARALLAX",
        cfg!(feature = "parallax"),
        Some("VELA_MATERIALS"),
    ),
    (
        "VELA_BUCKETS",
        cfg!(feature = "texture-buckets"),
        Some("VELA_MATERIALS"),
    ),
    (
        "VELA_BUCKETS_4",
        cfg!(feature = "texture-buckets-4"),
        Some("VELA_BUCKETS"),
    ),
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
    (
        "VELA_AREA_LIGHTS",
        cfg!(feature = "area-lights"),
        Some("VELA_CLUSTERED_LIGHTS"),
    ),
    (
        "VELA_LOCAL_SHADOWS",
        cfg!(feature = "local-shadows"),
        Some("VELA_CLUSTERED_LIGHTS"),
    ),
    (
        "VELA_SPOT_COOKIES",
        cfg!(feature = "spot-cookies"),
        Some("VELA_CLUSTERED_LIGHTS"),
    ),
    ("VELA_CSM", cfg!(feature = "csm"), None),
    (
        "VELA_CLUSTERED_LIGHTS",
        cfg!(feature = "clustered-lights"),
        None,
    ),
    ("VELA_FOG", cfg!(feature = "height-fog"), None),
    (
        "VELA_VOLUMES",
        cfg!(feature = "volumetric-fog"),
        Some("VELA_FOG"),
    ),
];

/// Switches of `crates/vela-post/build.rs`.
#[cfg(feature = "post")]
pub const POST_SWITCHES: &[Switch] = &[
    ("VELA_UPSCALE", cfg!(feature = "temporal-upscaling"), None),
    ("VELA_DEFORMATION", cfg!(feature = "gpu-skinning"), None),
    ("VELA_DISPLAY_TRANSFORM", false, None),
];

/// Shaders whose contract exists only with a feature: `(file stem, enabled)`.
pub const OPTIONAL_SHADERS: [(&str, bool); 20] = [
    ("sand", cfg!(feature = "gpu-sand")),
    ("cloud_compute", cfg!(feature = "clouds")),
    ("cloud_render", cfg!(feature = "clouds")),
    ("hud", cfg!(feature = "hud")),
    ("hud_image", cfg!(feature = "hud-images")),
    ("debug_lines", cfg!(feature = "debug-draw")),
    ("mip_blur", cfg!(feature = "mip-blur")),
    ("liquid", cfg!(feature = "gpu-liquid")),
    ("water", cfg!(feature = "gpu-water")),
    ("sprites", cfg!(feature = "particle-sprites")),
    ("photons", cfg!(feature = "caustics")),
    ("scene_textured", cfg!(feature = "textures")),
    ("scene_pbr", cfg!(feature = "pbr")),
    (
        "scene_pbr_transmittance",
        cfg!(feature = "forward-transmittance"),
    ),
    ("forward_ao", cfg!(feature = "forward-ao")),
    ("mip_gen", cfg!(feature = "texture-render-target")),
    ("skinning", cfg!(feature = "gpu-skinning")),
    ("skinning_batch", cfg!(feature = "gpu-skinning")),
    (
        "deformation",
        cfg!(all(feature = "gpu-skinning", feature = "post")),
    ),
    ("crawlers", cfg!(feature = "crawler-view")),
    ("crawlers_hdr", cfg!(feature = "gpu-crawlers")),
    ("water_hdr", cfg!(feature = "hdr-water")),
    ("decals_hdr", cfg!(feature = "decals")),
    ("liquid_hdr", cfg!(feature = "hdr-liquid")),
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

/// Room for the text a backend writes, enough for the longest lighting shaders.
pub const WRITTEN: usize = 512 * 1024;

/// Translate one entry point of a module without pipeline constants, a line per failure.
pub fn translate_entry(
    name: &str,
    module: &naga::Module,
    info: &ModuleInfo,
    entry: &naga::EntryPoint,
    failures: &mut Vec<String>,
) {
    let place = |backend: &str| format!("{name}::{} to {backend}", entry.name);
    for policy in [BoundsCheckPolicy::Restrict, BoundsCheckPolicy::Unchecked] {
        attempt(failures, &place(&format!("SPIR-V ({policy:?})")), || {
            write_spirv(module, info, entry.stage, &entry.name, policy)
        });
    }
    attempt(failures, &place("MSL"), || {
        let options = back::msl::Options {
            lang_version: (2, 4),
            fake_missing_bindings: true,
            ..Default::default()
        };
        let pipeline = back::msl::PipelineOptions {
            entry_point: Some((entry.stage, entry.name.clone())),
            ..Default::default()
        };
        back::msl::write_string(module, info, &options, &pipeline)
            .map(drop)
            .map_err(|error| error.to_string())
    });
    attempt(failures, &place("HLSL"), || {
        let options = back::hlsl::Options {
            shader_model: back::hlsl::ShaderModel::V6_0,
            fake_missing_bindings: true,
            ..Default::default()
        };
        let pipeline = back::hlsl::PipelineOptions {
            entry_point: Some((entry.stage, entry.name.clone())),
        };
        let mut out = String::with_capacity(WRITTEN);
        back::hlsl::Writer::new(&mut out, &options, &pipeline)
            .write(module, info, None)
            .map(drop)
            .map_err(|error| error.to_string())
    });
    attempt(failures, &place("GLSL ES 3.10"), || {
        let options = back::glsl::Options {
            version: back::glsl::Version::new_gles(310),
            ..Default::default()
        };
        let pipeline = back::glsl::PipelineOptions {
            shader_stage: entry.stage,
            entry_point: entry.name.clone(),
            multiview: None,
        };
        let mut out = String::with_capacity(WRITTEN);
        let policies = BoundsCheckPolicies::default();
        back::glsl::Writer::new(&mut out, module, info, &options, &pipeline, policies)
            .and_then(|mut writer| writer.write())
            .map(drop)
            .map_err(|error| error.to_string())
    });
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
    // `wgpu` writes the constants of a pipeline into the module before a backend sees it.
    let switches: &[f64] = if module.overrides.is_empty() {
        &[0.0]
    } else {
        &[0.0, 1.0]
    };
    for entry in &module.entry_points {
        for &switch in switches {
            let name = match switch {
                0.0 => name.to_owned(),
                _ => format!("{name} (constants on)"),
            };
            let constants = (module.overrides.iter())
                .filter_map(|(_, constant)| match constant.id {
                    Some(id) => Some((id.to_string(), switch)),
                    None => constant.name.clone().map(|name| (name, switch)),
                })
                .collect();
            let stage = Some((entry.stage, entry.name.as_str()));
            match back::pipeline_constants::process_overrides(&module, &info, stage, &constants) {
                Ok((module, info)) => {
                    translate_entry(&name, &module, &info, entry, &mut failures);
                }
                Err(error) => failures.push(format!("{name}::{}: {error}", entry.name)),
            }
        }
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
    let root = vela::shader_contracts::root_contracts_with_variants().collect();
    vec![
        ("src/shaders", root, ROOT_SWITCHES),
        #[cfg(feature = "gpu-particles")]
        (
            "crates/vela-particles/src/shaders",
            vec![vela::particles::contract::particles()],
            &[],
        ),
        #[cfg(feature = "transmission")]
        (
            "crates/vela-optics/src/shaders",
            vec![
                vela::optics::contracts::optics(),
                #[cfg(feature = "caustics")]
                vela::optics::contracts::photons(),
            ],
            &[
                (
                    "VELA_ROUGH_TRANSMISSION",
                    cfg!(feature = "rough-transmission"),
                    None,
                ),
                ("VELA_DISPERSION", cfg!(feature = "dispersion"), None),
                ("VELA_FILM", cfg!(feature = "iridescence"), None),
                ("VELA_SCATTER", cfg!(feature = "volume-scattering"), None),
            ],
        ),
        #[cfg(any(feature = "csm", feature = "hdr"))]
        (
            "crates/vela-lighting/src/shaders",
            [
                vela::lighting::contracts::all_lighting_contracts(),
                #[cfg(feature = "vertex-colors")]
                {
                    use vela::lighting::contracts;
                    vec![
                        contracts::colored(contracts::forward_lit_contract()),
                        #[cfg(feature = "hdr")]
                        contracts::colored(contracts::prepass_contract()),
                    ]
                },
                #[cfg(feature = "baked-light")]
                vec![
                    vela::lighting::baked_contracts::prepass_baked_contract(),
                    vela::lighting::baked_contracts::vis_resolve_baked_contract(),
                    #[cfg(feature = "hdr-transparency")]
                    vela::lighting::baked_contracts::blend_baked_contract(),
                ],
                #[cfg(feature = "surface-shader")]
                vec![
                    vela::lighting::surface_shader::surface_resolve_contract(),
                    #[cfg(feature = "baked-light")]
                    vela::lighting::surface_shader::surface_resolve_baked_contract(),
                ],
            ]
            .concat(),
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

/// The resolve with the shortest function of an application.
pub const APP_SURFACE: &str = "\n#define VELA_APP_SURFACE 1\n#define VELA_APP_SURFACE_SOURCE \
    Surface app_surface(Surface s, uint id) { return s; }";
pub const APP_SURFACE_BAKED: &str = "\n#define VELA_BAKED 1\n#define VELA_APP_SURFACE 1\n\
    #define VELA_APP_SURFACE_SOURCE Surface app_surface(Surface s, uint id) { return s; }";

/// The file of a contract, and the switch it always sets.
pub fn variant(contract: &str) -> (&str, &'static str) {
    const COLORS: &str = if cfg!(all(feature = "hdr", not(feature = "advanced-lighting"))) {
        "\n#define VELA_VERTEX_COLORS 1\n#define VELA_TINT_TARGET 1"
    } else {
        "\n#define VELA_VERTEX_COLORS 1"
    };
    match contract {
        "scene_pbr_vc" => ("scene_pbr", "\n#define VELA_VERTEX_COLORS 1"),
        "scene_pbr_transmittance_vc" => {
            ("scene_pbr_transmittance", "\n#define VELA_VERTEX_COLORS 1")
        }
        "prepass_vc" => ("prepass", COLORS),
        "forward_lit_vc" => ("forward_lit", COLORS),
        "prepass_baked" => ("prepass", "\n#define VELA_BAKED 1"),
        "vis_resolve_baked" | "blend_baked" => ("forward_lit", "\n#define VELA_BAKED 1"),
        "surface_resolve" => ("forward_lit", APP_SURFACE),
        "surface_resolve_baked" => ("forward_lit", APP_SURFACE_BAKED),
        name => (name, ""),
    }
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

/// Keep full exhaustive coverage up to `exhaustive` valid masks; for huge switch sets
/// (e.g. 15+ switches = 12,800+ variants) select a deterministic pairwise (t=2)
/// covering array plus all-off, all-on, and leave-one-out masks so every pair of
/// switches is still tested across all GPU backends in seconds instead of minutes.
fn select_covering_masks(valid: &[u32], bits: usize, exhaustive: usize) -> Vec<u32> {
    if valid.len() <= exhaustive || bits < 2 {
        return valid.to_vec();
    }
    // For a switch and its value, the later switches still to be seen off and on beside it.
    let mut wanted = vec![[[0_u32; 2]; 2]; bits];
    let later = |i: usize| ((1_u64 << bits) - (2_u64 << i)) as u32;
    let value = |mask: u32, i: usize| (mask >> i & 1) as usize;
    for &mask in valid {
        for (i, wanted) in wanted.iter_mut().enumerate() {
            let [off, on] = &mut wanted[value(mask, i)];
            *off |= !mask & later(i);
            *on |= mask & later(i);
        }
    }
    let gain = |mask: u32, wanted: &[[[u32; 2]; 2]]| -> u32 {
        let pairs = wanted.iter().enumerate().map(|(i, wanted)| {
            let [off, on] = wanted[value(mask, i)];
            (off & !mask | on & mask).count_ones()
        });
        pairs.sum()
    };
    let mut chosen = Vec::with_capacity(64);
    let mut add = |mask: u32, wanted: &mut [[[u32; 2]; 2]]| {
        if chosen.contains(&mask) {
            return;
        }
        chosen.push(mask);
        for (i, wanted) in wanted.iter_mut().enumerate() {
            let [off, on] = &mut wanted[value(mask, i)];
            *off &= mask;
            *on &= !mask;
        }
    };
    if let [first, .., last] = *valid {
        add(first, &mut wanted);
        add(last, &mut wanted);
        for b in 0..bits {
            let without = last & !(1 << b);
            if valid.binary_search(&without).is_ok() {
                add(without, &mut wanted);
            }
        }
    }
    loop {
        // The first of the best masks.
        let best = (valid.iter().rev()).max_by_key(|&&mask| gain(mask, &wanted));
        match best {
            Some(&mask) if gain(mask, &wanted) > 0 => add(mask, &mut wanted),
            _ => return chosen,
        }
    }
}

/// Combinations of switches that naga translates one by one.
pub const EXHAUSTIVE: usize = 512;
/// Chrome takes as long for twenty shaders as naga for hundreds.
pub const IN_CHROME: usize = 16;

/// A shader with its switches set, before it is compiled.
pub type Variant = (String, PreprocessedGlsl, ShaderContract);

/// Every contract with the switches of the enabled features on and off: all combinations
/// where there are at most `exhaustive`, else every pair of switches.
pub fn variants(exhaustive: usize) -> TestResult<Vec<Variant>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut jobs = Vec::with_capacity(128);
    for (directory, contracts, switches) in shader_sets() {
        let directory = root.join(directory);
        require_contracts(&directory, &contracts)?;
        for mut contract in contracts {
            let (file, always) = variant(&contract.name);
            let path = directory.join(format!("{file}.glsl"));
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
            let mut valid_masks = Vec::new();
            for mask in 0..1_u32 << enabled.len() {
                let chosen: Vec<_> = enabled
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| mask >> bit & 1 == 1)
                    .map(|(_, switch)| **switch)
                    .collect();
                let has = |needed: &str| chosen.iter().any(|(symbol, ..)| *symbol == needed);
                // A dependency counts only where the shader can see it.
                let met = |needed: &str| !tested.contains(needed) || has(needed);
                if chosen.iter().all(|(.., needs)| needs.is_none_or(met)) {
                    valid_masks.push(mask);
                }
            }
            let selected = select_covering_masks(&valid_masks, enabled.len(), exhaustive);
            let mut covered = HashSet::with_capacity(enabled.len());
            for mask in selected {
                let chosen: Vec<_> = enabled
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| mask >> bit & 1 == 1)
                    .map(|(_, switch)| **switch)
                    .collect();
                let defines: String = chosen
                    .iter()
                    .map(|(symbol, ..)| format!("\n#define {symbol} 1"))
                    .collect();
                covered.extend(chosen.iter().map(|(symbol, ..)| *symbol));
                let mut variant = source.clone();
                let at = "#version 450".len();
                variant.source.insert_str(at, &format!("{always}{defines}"));
                let name = format!("{}{}", contract.name, defines.replace("\n#define", ""));
                jobs.push((name, variant, contract.clone()));
            }
            if let Some((lost, ..)) = enabled.iter().find(|(s, ..)| !covered.contains(s)) {
                return Err(format!("{}: no variant sets {lost}", path.display()).into());
            }
        }
    }
    Ok(jobs)
}

/// Shaders that users and node graphs build at runtime, with every `inout` argument form.
pub fn built_at_runtime() -> TestResult<Vec<(&'static str, CompiledShader)>> {
    Ok(vec![
        ("node_material", NodeMaterial::standard().compile()?),
        ("argument_forms", argument_forms()?),
        #[cfg(feature = "optics")]
        ("binary_horizon", sky_shader::compile()?),
        (
            "user_material",
            compile_glsl_str(USER_MATERIAL, &[], shader::scene_contract())?,
        ),
        #[cfg(feature = "post")]
        (
            "user_tonemap",
            vela::post::graph::custom_tonemap_shader(USER_TONEMAP)?,
        ),
        #[cfg(feature = "post")]
        (
            "user_display_transform",
            vela::post::graph::display_transform_shader(USER_DISPLAY_TRANSFORM)?,
        ),
    ])
}

/// `task` of every index below `count`, in order, on threads of its own. The pool of the engine
/// serves one caller at a time: beside another test that holds it, all the work would stay on
/// this thread and take minutes.
pub fn on_own_threads<T: Send>(count: usize, task: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let work = || {
        let claim = || Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&index| index < count);
        std::iter::from_fn(claim)
            .map(|index| (index, task(index)))
            .collect::<Vec<_>>()
    };
    let mut done = Vec::with_capacity(count);
    std::thread::scope(|scope| {
        let helpers = workers::cpu_count().min(count);
        let helpers: Vec<_> = (0..helpers).map(|_| scope.spawn(work)).collect();
        for helper in helpers {
            match helper.join() {
                Ok(part) => done.extend(part),
                Err(panic) => resume_unwind(panic),
            }
        }
    });
    done.sort_unstable_by_key(|&(index, _)| index);
    done.into_iter().map(|(_, value)| value).collect()
}

/// Writes what `cargo run -p vela-web-tests -- shaders` gives to Chrome, whose rules for WGSL
/// are stricter than those of naga: a file for each text into the directory `VELA_WGSL`.
#[test]
#[ignore = "a step of vela-web-tests"]
fn write_every_shader() -> TestResult {
    let directory = std::env::var_os("VELA_WGSL").ok_or("VELA_WGSL names no directory")?;
    let directory = Path::new(&directory);
    let jobs = variants(IN_CHROME)?;
    let compiled = on_own_threads(jobs.len(), |index| {
        let (name, source, contract) = &jobs[index];
        shader::glsl::compile_preprocessed(source.clone(), contract.clone())
            .map(|compiled| (name.as_str(), compiled.wgsl))
            .map_err(|error| format!("{name}: {error}"))
    });
    let compiled = compiled.into_iter().collect::<Result<Vec<_>, _>>()?;
    let runtime = built_at_runtime()?;
    let runtime = runtime.iter().map(|(name, built)| (*name, &built.wgsl));
    let mut texts = HashSet::with_capacity(compiled.len() + runtime.len());
    let all = compiled.iter().map(|(name, wgsl)| (*name, wgsl));
    for (name, wgsl) in all.chain(runtime) {
        if texts.insert(wgsl) {
            let file = directory.join(format!("{:04}.wgsl", texts.len()));
            std::fs::write(file, format!("// {name}\n{wgsl}"))?;
        }
    }
    Ok(())
}

#[test]
fn every_entry_point_translates_to_every_backend() -> TestResult {
    let jobs = variants(EXHAUSTIVE)?;
    let mut results = on_own_threads(jobs.len(), |index| {
        let (name, source, contract) = &jobs[index];
        match shader::glsl::compile_preprocessed(source.clone(), contract.clone()) {
            Ok(compiled) => translate(name, &compiled.wgsl),
            Err(error) => (0, vec![format!("{name}: {error}")]),
        }
    });
    let extra = built_at_runtime()?;
    results.extend(
        extra
            .iter()
            .map(|(name, compiled)| translate(name, &compiled.wgsl)),
    );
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

#[cfg(feature = "post")]
pub const USER_DISPLAY_TRANSFORM: &str = "return color / (vec3(1.0) + max(color, vec3(0.0)));";

/// The copies must also give the right numbers.
#[test]
fn inout_arguments_copy_in_and_out_on_the_gpu() -> TestResult {
    let compiled = argument_forms()?;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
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
    let read: Vec<f32> = support::read_buffer(&device, &queue, encoder, &staging)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    assert_eq!(read, ARGUMENT_VALUES, "{}", compiled.wgsl);
    Ok(())
}
