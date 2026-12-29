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
        let mut needs = vela_shader::ShaderNeeds::default();
        compile(&mut needs, "forward_lit", &all, BASE)?;
        #[cfg(feature = "vertex-colors")]
        {
            let flags = [
                (true, "VELA_VERTEX_COLORS"),
                (
                    cfg!(all(feature = "hdr", not(feature = "materials"))),
                    "VELA_TINT_TARGET",
                ),
            ];
            compile_as(
                &mut needs,
                "forward_lit",
                contracts::colored(contracts::forward_lit_contract()),
                &flags,
                &["vertex-colors"],
            )?;
            #[cfg(feature = "hdr")]
            compile_as(
                &mut needs,
                "prepass",
                contracts::colored(contracts::prepass_contract()),
                &flags,
                &["vertex-colors"],
            )?;
        }
        #[cfg(feature = "mip-blur")]
        compile(&mut needs, "mip_blur", &all, &[])?;
        #[cfg(feature = "crawlers")]
        compile(&mut needs, "crawlers_hdr", &all, &[])?;
        #[cfg(feature = "hdr-water")]
        compile(&mut needs, "water_hdr", &all, &[])?;
        #[cfg(feature = "decals")]
        compile(&mut needs, "decals_hdr", &all, &[])?;
        #[cfg(feature = "hdr-liquid")]
        compile(&mut needs, "liquid_hdr", &all, &[])?;
        compile(&mut needs, "depth_pyramid", &all, BASE)?;
        compile(&mut needs, "occlusion", &all, BASE)?;
        compile(&mut needs, "cluster_cull", &all, BASE)?;
        compile(&mut needs, "dag_cull", &all, BASE)?;
        compile(&mut needs, "cluster_compact", &all, BASE)?;
        compile(&mut needs, "instance_cull", &all, BASE)?;
        #[cfg(feature = "csm")]
        compile(&mut needs, "shadow_depth", &all, &[])?;
        #[cfg(feature = "hdr")]
        {
            compile(&mut needs, "prepass", &all, &["hdr"])?;
            compile(&mut needs, "tonemap", &all, &[])?;
            #[cfg(feature = "area-lights")]
            {
                let mut flags = LitGroup0Flags::compiled();
                flags.area_lights = false;
                compile_with_flags(
                    &mut needs,
                    "forward_lit",
                    contracts::vis_resolve_no_area_contract(),
                    flags,
                    &[],
                    &["hdr"],
                )?;
            }
        }
        #[cfg(feature = "baked-light")]
        {
            println!("cargo::rerun-if-changed=src/baked_contracts.rs");
            let baked = [(true, "VELA_BAKED")];
            compile_as(
                &mut needs,
                "prepass",
                baked_contracts::prepass_baked_contract(),
                &baked,
                &["baked-light"],
            )?;
            compile_as(
                &mut needs,
                "forward_lit",
                baked_contracts::vis_resolve_baked_contract(),
                &baked,
                &["baked-light"],
            )?;
            #[cfg(feature = "area-lights")]
            {
                let mut flags = LitGroup0Flags::compiled();
                flags.area_lights = false;
                compile_with_flags(
                    &mut needs,
                    "forward_lit",
                    baked_contracts::vis_resolve_baked_no_area_contract(),
                    flags,
                    &baked,
                    &["baked-light"],
                )?;
            }
            #[cfg(feature = "hdr-transparency")]
            compile_as(
                &mut needs,
                "forward_lit",
                baked_contracts::blend_baked_contract(),
                &baked,
                &["baked-light"],
            )?;
        }
        #[cfg(all(feature = "surface-shader", feature = "glsl"))]
        {
            let source = vela_shader::preprocess_file("src/shaders/forward_lit.glsl")?.source;
            let out = std::path::Path::new(&std::env::var("OUT_DIR")?).join("surface_resolve.glsl");
            std::fs::write(out, source)?;
        }
        #[cfg(feature = "gtao")]
        compile(&mut needs, "gtao", &all, &[])?;
        #[cfg(feature = "contact-shadows")]
        compile(&mut needs, "contact_shadows", &all, &[])?;
        #[cfg(feature = "clustered-lights")]
        compile(&mut needs, "light_grid", &all, &[])?;
        #[cfg(feature = "volumetric-fog")]
        {
            compile(&mut needs, "god_rays", &all, &[])?;
            compile(&mut needs, "froxel_scatter", &all, &[])?;
            compile(&mut needs, "froxel_integrate", &all, &[])?;
        }
        needs.write_to_out_dir()?;
    }
    Ok(())
}

/// The Cargo features of the engine that bring the passes of any lighting.
#[cfg(feature = "gpu")]
pub const BASE: &[&str] = match (cfg!(feature = "csm"), cfg!(feature = "hdr")) {
    (true, true) => &["csm", "hdr"],
    (true, false) => &["csm"],
    _ => &["hdr"],
};

/// `features` are the Cargo features of the engine that bring a shader. They matter only if
/// it needs what some devices lack, and then the build asks for them.
#[cfg(feature = "gpu")]
pub fn compile(
    needs: &mut vela_shader::ShaderNeeds,
    name: &str,
    all: &[vela_shader::ShaderContract],
    features: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let contract = all
        .iter()
        .find(|c| c.name == name)
        .cloned()
        .ok_or_else(|| format!("missing ShaderContract for `{name}`"))?;
    compile_as(needs, name, contract, &[], features)
}

/// Compile `file` with more defines into the WGSL named by `contract`.
#[cfg(feature = "gpu")]
pub fn compile_as(
    needs: &mut vela_shader::ShaderNeeds,
    file: &str,
    contract: vela_shader::ShaderContract,
    more: &[(bool, &str)],
    features: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    compile_with_flags(
        needs,
        file,
        contract,
        LitGroup0Flags::compiled(),
        more,
        features,
    )
}

/// Compile `file` with explicit group-0 flags and extra defines into the WGSL named by `contract`.
#[cfg(feature = "gpu")]
pub fn compile_with_flags(
    needs: &mut vela_shader::ShaderNeeds,
    file: &str,
    contract: vela_shader::ShaderContract,
    flags: LitGroup0Flags,
    more: &[(bool, &str)],
    features: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let name = contract.name.clone();
    let mut source = vela_shader::preprocess_file(format!("src/shaders/{file}.glsl"))?;
    let defines = flags.defines();
    source.define_enabled(&defines);
    source.define_enabled(more);
    let compiled = needs
        .compile(source, contract, |need| {
            // Environments are the only cube arrays, whatever shader reads them.
            if cfg!(feature = "ibl") && need == vela_shader::ShaderFeatures::CUBE_ARRAY_TEXTURES {
                &["ibl"]
            } else {
                features
            }
        })
        .map_err(|error| format!("GLSL ({name}): {error}"))?;
    compiled.emit_rerun_if_changed();
    compiled
        .write_to_out_dir(&name)
        .map_err(|error| format!("WGSL write ({name}): {error}"))?;
    Ok(())
}
