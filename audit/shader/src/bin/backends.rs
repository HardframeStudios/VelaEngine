//! Every engine entry point through every naga writer; WGSL text layout vs the IR it was written from.
//! Usage: backends [out_dir] (build with --features full for every contract).
use anyhow::Result;
use naga::{back, valid};
use std::{collections::BTreeMap, panic::AssertUnwindSafe, path::Path};
use vela_shader::{ShaderContract, glsl::compile_preprocessed, preprocess_file};

fn layouts(m: &naga::Module) -> BTreeMap<String, (u32, Vec<(String, u32)>)> {
    m.types
        .iter()
        .filter_map(|(_, t)| match &t.inner {
            naga::TypeInner::Struct { members, span } => Some((
                t.name.clone().unwrap_or_default().trim_end_matches('_').to_string(),
                (*span, members.iter().map(|m| (m.name.clone().unwrap_or_default().trim_end_matches('_').to_string(), m.offset)).collect()),
            )),
            _ => None,
        })
        .collect()
}

fn check(name: &str, wgsl: &str, bad: &mut Vec<String>) -> Result<usize> {
    let module = naga::front::wgsl::parse_str(wgsl)?;
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all()).validate(&module)?;
    // What a WebGPU-class device exposes: no extra capability.
    if let Err(e) = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty()).validate(&module) {
        bad.push(format!("{name}: base capabilities: {}", format!("{e:?}").chars().take(160).collect::<String>()));
    }
    for (i, ep) in module.entry_points.iter().enumerate() {
        let mut try_one = |backend: &str, f: &mut dyn FnMut() -> Result<(), String>| {
            let r = std::panic::catch_unwind(AssertUnwindSafe(f));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => bad.push(format!("{name}::{} {backend}: {}", ep.name, e.chars().take(200).collect::<String>())),
                Err(_) => bad.push(format!("{name}::{} {backend}: PANIC", ep.name)),
            }
        };
        try_one("spv", &mut || {
            let o = back::spv::PipelineOptions { shader_stage: ep.stage, entry_point: ep.name.clone() };
            back::spv::write_vec(&module, &info, &back::spv::Options::default(), Some(&o)).map(|_| ()).map_err(|e| format!("{e:?}"))
        });
        try_one("msl", &mut || {
            let o = back::msl::Options { fake_missing_bindings: true, lang_version: (2, 4), ..Default::default() };
            let p = back::msl::PipelineOptions { entry_point: Some((ep.stage, ep.name.clone())), ..Default::default() };
            back::msl::write_string(&module, &info, &o, &p).map(|_| ()).map_err(|e| format!("{e:?}"))
        });
        try_one("hlsl", &mut || {
            let o = back::hlsl::Options { fake_missing_bindings: true, shader_model: back::hlsl::ShaderModel::V6_0, ..Default::default() };
            let mut s = String::with_capacity(1 << 16);
            let p = back::hlsl::PipelineOptions { entry_point: Some((ep.stage, ep.name.clone())) };
            back::hlsl::Writer::new(&mut s, &o, &p).write(&module, &info, None).map(|_| ()).map_err(|e| format!("{e:?}"))
        });
        for (label, version) in [("gles310", 310), ("gles320", 320), ("gles300", 300)] {
            if version == 300 && ep.stage == naga::ShaderStage::Compute { continue; }
            try_one(label, &mut || {
                let o = back::glsl::Options { version: back::glsl::Version::Embedded { version, is_webgl: version == 300 }, ..Default::default() };
                let p = back::glsl::PipelineOptions { shader_stage: ep.stage, entry_point: ep.name.clone(), multiview: None };
                let mut s = String::with_capacity(1 << 16);
                let mut w = back::glsl::Writer::new(&mut s, &module, &info, &o, &p, naga::proc::BoundsCheckPolicies::default()).map_err(|e| format!("{e:?}"))?;
                w.write().map(|_| ()).map_err(|e| format!("{e:?}"))
            });
        }
        let _ = i;
    }
    Ok(module.entry_points.len())
}

fn main() -> Result<()> {
    let out = std::env::args().nth(1);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut jobs: Vec<(String, std::path::PathBuf, ShaderContract, Vec<&str>)> = Vec::with_capacity(48);
    let full = cfg!(feature = "full");
    for c in vela::shader::all_root_contracts() {
        let defs = if full { match c.name.as_ref() { "skinning" => vec!["VELA_MORPHS"], "scene_pbr" => vec!["VELA_BUCKETS"], _ => vec![] } } else { vec![] };
        jobs.push((c.name.to_string(), root.join(format!("src/shaders/{}.glsl", c.name)), c, defs));
    }
    for c in vela_lighting::contracts::all_lighting_contracts() {
        let defs = if full { vec!["VELA_SSR", "VELA_IBL", "VELA_MATERIALS", "VELA_BUCKETS", "VELA_DAG_UVS", "VELA_BLEND"] } else { vec![] };
        jobs.push((format!("lighting/{}", c.name), root.join(format!("crates/vela-lighting/src/shaders/{}.glsl", c.name)), c, defs));
    }
    let defs = if full { vec!["VELA_UPSCALE", "VELA_DEFORMATION"] } else { vec![] };
    jobs.push(("post/post".into(), root.join("crates/vela-post/src/shaders/post.glsl"), vela_post::contracts::post_contract(), defs));
    let mut bad = Vec::with_capacity(64);
    let mut entries = 0;
    std::panic::set_hook(Box::new(|_| {}));
    for (name, path, contract, defs) in jobs {
        let mut pp = preprocess_file(&path)?;
        for d in &defs { pp.source.insert_str("#version 450".len(), &format!("\n#define {d} 1")); }
        match compile_preprocessed(pp, contract) {
            Err(e) => bad.push(format!("{name}: compile: {}", format!("{e}").chars().take(300).collect::<String>())),
            Ok(c) => {
                if let Some(o) = &out { std::fs::create_dir_all(o)?; std::fs::write(Path::new(o).join(format!("{}.wgsl", name.replace('/', "_"))), c.wgsl.as_bytes())?; }
                entries += check(&name, &c.wgsl, &mut bad)?;
                let m = naga::front::wgsl::parse_str(&c.wgsl)?;
                for (s, (span, members)) in layouts(&m) {
                    if std::env::var("LAYOUTS").is_ok() { println!("LAYOUT {name} {s} {span} {members:?}"); }
                }
            }
        }
    }
    let m = vela_shader::NodeMaterial::standard().compile()?;
    if let Some(o) = &out { std::fs::write(Path::new(o).join("node_material.wgsl"), m.wgsl.as_bytes())?; }
    entries += check("node_material", &m.wgsl, &mut bad)?;
    println!("{entries} entry points, {} problems", bad.len());
    for b in bad { println!("  {b}"); }
    Ok(())
}
