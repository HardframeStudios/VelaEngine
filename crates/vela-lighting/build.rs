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
#[cfg(feature = "render-deferred-tiled")]
#[path = "src/deferred_tiled_contracts.rs"]
mod deferred_tiled_contracts;
#[cfg(feature = "render-forward-plus")]
#[path = "src/forward_plus_contracts.rs"]
mod forward_plus_contracts;
#[cfg(feature = "render-sw-raster")]
#[path = "src/sw_raster_contracts.rs"]
mod sw_raster_contracts;
#[cfg(feature = "render-visibility-true")]
#[path = "src/true_vis_contracts.rs"]
mod true_vis_contracts;
#[cfg(feature = "render-vis-compute")]
#[path = "src/vis_compute_contracts.rs"]
mod vis_compute_contracts;
#[cfg(feature = "render-vrs-coarse")]
#[path = "src/vrs_coarse_contracts.rs"]
mod vrs_coarse_contracts;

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
        #[cfg(feature = "render-forward-plus")]
        {
            println!("cargo::rerun-if-changed=src/forward_plus_contracts.rs");
            compile("z_prepass", &all)?;
        }
        #[cfg(feature = "render-deferred-tiled")]
        {
            println!("cargo::rerun-if-changed=src/deferred_tiled_contracts.rs");
            compile("deferred_tiled", &all)?;
        }
        #[cfg(feature = "render-vis-compute")]
        {
            println!("cargo::rerun-if-changed=src/vis_compute_contracts.rs");
            compile("vis_classify", &all)?;
            compile("vis_compute_shade", &all)?;
        }
        #[cfg(feature = "render-vrs-coarse")]
        {
            println!("cargo::rerun-if-changed=src/vrs_coarse_contracts.rs");
            compile("vrs_coarse", &all)?;
        }
        #[cfg(feature = "render-sw-raster")]
        {
            println!("cargo::rerun-if-changed=src/sw_raster_contracts.rs");
            compile("sw_raster", &all)?;
        }
        #[cfg(feature = "render-visibility-true")]
        {
            println!("cargo::rerun-if-changed=src/true_vis_contracts.rs");
            compile("true_vis", &all)?;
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
    let name = contract.name.clone();
    let mut source = vela_shader::preprocess_file(format!("src/shaders/{file}.glsl"))?;
    let defines = LitGroup0Flags::compiled().defines();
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
