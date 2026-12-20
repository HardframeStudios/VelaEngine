#[cfg(feature = "gpu")]
#[path = "src/shader_contracts.rs"]
pub mod shader_contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(not(feature = "gpu"))]
    let _ = vela_shader::StageMask::NONE;
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/shader_contracts.rs");
        for contract in shader_contracts::all_root_contracts() {
            #[cfg(not(feature = "hud"))]
            if contract.name == "hud" {
                continue;
            }
            let name = contract.name.clone();
            compile(&name, contract)?;
        }
    }
    Ok(())
}

#[cfg(feature = "gpu")]
pub fn compile(
    name: &str,
    contract: vela_shader::ShaderContract,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = format!("src/shaders/{name}.glsl");
    let mut source = vela_shader::preprocess_file(&path)?;
    if cfg!(feature = "ui-kit") && name == "hud" {
        source
            .source
            .insert_str("#version 450".len(), "\n#define VELA_PANELS 1");
    }
    if cfg!(feature = "morph-targets") && name == "skinning" {
        source
            .source
            .insert_str("#version 450".len(), "\n#define VELA_MORPHS 1");
    }
    if cfg!(feature = "texture-buckets") && name == "scene_pbr" {
        source
            .source
            .insert_str("#version 450".len(), "\n#define VELA_BUCKETS 1");
    }
    if cfg!(feature = "texture-buckets-4") && name == "scene_pbr" {
        source
            .source
            .insert_str("#version 450".len(), "\n#define VELA_BUCKETS_4 1");
    }
    if cfg!(feature = "parallax") && name == "scene_pbr" {
        source
            .source
            .insert_str("#version 450".len(), "\n#define VELA_PARALLAX 1");
    }
    let compiled = vela_shader::glsl::compile_preprocessed(source, contract)
        .map_err(|error| format!("GLSL ({name}): {error}"))?;
    compiled.emit_rerun_if_changed();
    compiled
        .write_to_out_dir(name)
        .map_err(|error| format!("WGSL artifact ({name}): {error}"))?;
    Ok(())
}
