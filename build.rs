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
        for contract in shader_contracts::root_contracts_with_variants() {
            let name = contract.name.clone();
            compile(&mut needs, &name, contract)?;
        }
        #[cfg(all(feature = "textures", feature = "instance-uv-phase"))]
        {
            // Keep the public custom-shader module on its three-binding contract.
            let source = vela_shader::preprocess_file("src/shaders/scene_textured.glsl")?;
            vela_shader::glsl::compile_preprocessed(
                source,
                shader_contracts::scene_textured_contract(),
            )?
            .write_to_out_dir("scene_textured_plain")?;
        }
        #[cfg(feature = "forward-hooks")]
        {
            let pre = vela_shader::preprocess_file("src/shaders/scene_pbr.glsl")?;
            for path in &pre.included_files {
                println!("cargo::rerun-if-changed={}", path.display());
            }
            println!("cargo::rerun-if-changed=src/shaders/scene_pbr.glsl");
            let out =
                std::path::Path::new(&std::env::var("OUT_DIR")?).join("forward_pbr_hook.glsl");
            std::fs::write(out, pre.source)?;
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
    let output = name;
    let name = match output {
        "scene_pbr_vc" => "scene_pbr",
        "scene_pbr_transmittance_vc" => "scene_pbr_transmittance",
        _ => output,
    };
    let path = format!("src/shaders/{name}.glsl");
    let mut source = vela_shader::preprocess_file(&path)?;
    source.define_enabled(&[
        (output != name, "VELA_VERTEX_COLORS"),
        (cfg!(feature = "ui-kit") && name == "hud", "VELA_PANELS"),
        (
            cfg!(feature = "morph-targets") && matches!(name, "skinning" | "skinning_batch"),
            "VELA_MORPHS",
        ),
        (
            cfg!(feature = "texture-buckets")
                && matches!(name, "scene_pbr" | "scene_pbr_transmittance"),
            "VELA_BUCKETS",
        ),
        (
            cfg!(feature = "texture-buckets-4")
                && matches!(name, "scene_pbr" | "scene_pbr_transmittance"),
            "VELA_BUCKETS_4",
        ),
        (
            cfg!(feature = "pbr-parallax")
                && matches!(name, "scene_pbr" | "scene_pbr_transmittance"),
            "VELA_PARALLAX",
        ),
        (
            cfg!(feature = "pbr-glass") && matches!(name, "scene_pbr" | "scene_pbr_transmittance"),
            "VELA_FORWARD_GLASS",
        ),
        (
            cfg!(feature = "instance-uv-phase")
                && matches!(
                    name,
                    "scene_pbr"
                        | "scene_pbr_transmittance"
                        | "scene_textured"
                        | "scene_textured_vc"
                ),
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
        .write_to_out_dir(output)
        .map_err(|error| format!("WGSL artifact ({name}): {error}"))?;
    Ok(())
}
