#[cfg(feature = "gpu")]
#[path = "src/lit_flags.rs"]
mod lit_flags;
#[cfg(feature = "gpu")]
use lit_flags::LitGroup0Flags;
#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(all(not(feature = "gpu"), any(feature = "contracts", feature = "software")))]
    let _ = core::mem::size_of::<vela_shader::ShaderContract>();
    println!("cargo::rerun-if-changed=src/contracts.rs");
    #[cfg(feature = "gpu")]
    {
        let all = contracts::all_lighting_contracts();
        compile("forward_lit", &all)?;
        #[cfg(feature = "mip-blur")]
        compile("mip_blur", &all)?;
        #[cfg(feature = "crawlers")]
        compile("crawlers_hdr", &all)?;
        #[cfg(feature = "hdr-water")]
        compile("water_hdr", &all)?;
        #[cfg(feature = "decals")]
        compile("decals_hdr", &all)?;
        #[cfg(feature = "hdr-liquid")]
        compile("liquid_hdr", &all)?;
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
    let mut source = vela_shader::preprocess_file(format!("src/shaders/{name}.glsl"))?;
    let defines = LitGroup0Flags::compiled().defines();
    source.define_enabled(&defines);
    let compiled = vela_shader::glsl::compile_preprocessed(source, contract)
        .map_err(|error| format!("GLSL ({name}): {error}"))?;
    compiled.emit_rerun_if_changed();
    compiled
        .write_to_out_dir(name)
        .map_err(|error| format!("WGSL write ({name}): {error}"))?;
    Ok(())
}
