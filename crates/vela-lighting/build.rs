#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/contracts.rs");
    #[cfg(not(feature = "gpu"))]
    let _ = vela_shader::StageMask::NONE;
    #[cfg(feature = "gpu")]
    {
        let all = contracts::all_lighting_contracts();
        compile("forward_lit", &all)?;
        compile("depth_pyramid", &all)?;
        compile("occlusion", &all)?;
        compile("cluster_cull", &all)?;
        compile("dag_cull", &all)?;
        compile("cluster_compact", &all)?;
        compile("instance_cull", &all)?;
        #[cfg(feature = "csm")]
        compile("shadow_depth", &all)?;
        #[cfg(feature = "hdr")]
        {
            compile("prepass", &all)?;
            compile("tonemap", &all)?;
        }
        #[cfg(feature = "gtao")]
        compile("gtao", &all)?;
        #[cfg(feature = "contact-shadows")]
        compile("contact_shadows", &all)?;
        #[cfg(feature = "clustered-lights")]
        compile("light_grid", &all)?;
        #[cfg(feature = "volumetric-fog")]
        {
            compile("god_rays", &all)?;
            compile("froxel_scatter", &all)?;
            compile("froxel_integrate", &all)?;
        }
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn compile(
    name: &str,
    all: &[vela_shader::ShaderContract],
) -> Result<(), Box<dyn std::error::Error>> {
    let contract = all
        .iter()
        .find(|c| c.name == name)
        .cloned()
        .ok_or_else(|| format!("missing ShaderContract for `{name}`"))?;
    let compiled = vela_shader::compile_glsl_file(format!("src/shaders/{name}.glsl"), contract)
        .map_err(|error| format!("GLSL ({name}): {error}"))?;
    compiled.emit_rerun_if_changed();
    compiled
        .write_to_out_dir(name)
        .map_err(|error| format!("WGSL write ({name}): {error}"))?;
    Ok(())
}
