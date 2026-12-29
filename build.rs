#[cfg(feature = "gpu")]
#[path = "src/shader_contracts.rs"]
pub mod shader_contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(all(not(feature = "gpu"), feature = "shader"))]
    let _ = core::mem::size_of::<vela_shader::ShaderContract>();
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/shader_contracts.rs");
        let mut needs = vela_shader::ShaderNeeds::default();
        for contract in shader_contracts::all_root_contracts() {
            let name = contract.name.clone();
            compile(&mut needs, &name, contract)?;
        }
        needs.write_to_out_dir()?;
    }
    Ok(())
}

#[cfg(feature = "gpu")]
pub fn compile(
    needs: &mut vela_shader::ShaderNeeds,
    name: &str,
    contract: vela_shader::ShaderContract,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = format!("src/shaders/{name}.glsl");
    let mut source = vela_shader::preprocess_file(&path)?;
    source.define_enabled(&[
        (cfg!(feature = "ui-kit") && name == "hud", "VELA_PANELS"),
        (
            cfg!(feature = "morph-targets") && matches!(name, "skinning" | "skinning_batch"),
            "VELA_MORPHS",
        ),
        (
            cfg!(feature = "texture-buckets") && name == "scene_pbr",
            "VELA_BUCKETS",
        ),
        (
            cfg!(feature = "texture-buckets-4") && name == "scene_pbr",
            "VELA_BUCKETS_4",
        ),
        (
            cfg!(feature = "pbr-parallax") && name == "scene_pbr",
            "VELA_PARALLAX",
        ),
        (
            cfg!(feature = "pbr-glass") && name == "scene_pbr",
            "VELA_FORWARD_GLASS",
        ),
        (
            cfg!(feature = "instance-uv-phase") && name == "scene_pbr",
            "VELA_UV_PHASE",
        ),
    ]);
    let compiled = needs
        .compile(source, contract, |_| match name {
            "cloud_compute" | "cloud_render" => &["clouds"],
            _ => &[],
        })
        .map_err(|error| format!("GLSL ({name}): {error}"))?;
    compiled.emit_rerun_if_changed();
    compiled
        .write_to_out_dir(name)
        .map_err(|error| format!("WGSL artifact ({name}): {error}"))?;
    Ok(())
}
