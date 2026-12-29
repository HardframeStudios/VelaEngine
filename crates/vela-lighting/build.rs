#[cfg(feature = "gpu")]
#[path = "src/lit_flags.rs"]
mod lit_flags;
#[cfg(feature = "gpu")]
use lit_flags::LitGroup0Flags;
#[cfg(feature = "baked-light")]
#[path = "src/baked_contracts.rs"]
mod baked_contracts;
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
            #[cfg(feature = "area-lights")]
            {
                let mut flags = LitGroup0Flags::compiled();
                flags.area_lights = false;
                compile_with_flags(
                    "forward_lit",
                    contracts::vis_resolve_no_area_contract(),
                    flags,
                    &[],
                )?;
            }
        }
        #[cfg(feature = "baked-light")]
        {
            println!("cargo::rerun-if-changed=src/baked_contracts.rs");
            let baked = [(true, "VELA_BAKED")];
            compile_as("prepass", baked_contracts::prepass_baked_contract(), &baked)?;
            compile_as(
                "forward_lit",
                baked_contracts::vis_resolve_baked_contract(),
                &baked,
            )?;
            #[cfg(feature = "area-lights")]
            {
                let mut flags = LitGroup0Flags::compiled();
                flags.area_lights = false;
                compile_with_flags(
                    "forward_lit",
                    baked_contracts::vis_resolve_baked_no_area_contract(),
                    flags,
                    &baked,
                )?;
            }
            #[cfg(feature = "hdr-transparency")]
            compile_as(
                "forward_lit",
                baked_contracts::blend_baked_contract(),
                &baked,
            )?;
        }
        #[cfg(all(feature = "surface-shader", feature = "glsl"))]
        {
            let source = vela_shader::preprocess_file("src/shaders/forward_lit.glsl")?.source;
            let out = std::path::Path::new(&std::env::var("OUT_DIR")?).join("surface_resolve.glsl");
            std::fs::write(out, source)?;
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
    compile_as(name, contract, &[])
}

/// Compile `file` with more defines into the WGSL named by `contract`.
#[cfg(feature = "gpu")]
fn compile_as(
    file: &str,
    contract: vela_shader::ShaderContract,
    more: &[(bool, &str)],
) -> Result<(), Box<dyn std::error::Error>> {
    compile_with_flags(file, contract, LitGroup0Flags::compiled(), more)
}

/// Compile `file` with explicit group-0 flags and extra defines into the WGSL named by `contract`.
#[cfg(feature = "gpu")]
fn compile_with_flags(
    file: &str,
    contract: vela_shader::ShaderContract,
    flags: LitGroup0Flags,
    more: &[(bool, &str)],
) -> Result<(), Box<dyn std::error::Error>> {
    let name = contract.name.clone();
    let mut source = vela_shader::preprocess_file(format!("src/shaders/{file}.glsl"))?;
    let defines = flags.defines();
    source.define_enabled(&defines);
    source.define_enabled(more);
    let compiled = vela_shader::glsl::compile_preprocessed(source, contract)
        .map_err(|error| format!("GLSL ({name}): {error}"))?;
    compiled.emit_rerun_if_changed();
    compiled
        .write_to_out_dir(&name)
        .map_err(|error| format!("WGSL write ({name}): {error}"))?;
    Ok(())
}
