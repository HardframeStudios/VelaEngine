#[cfg(feature = "gpu")]
extern crate vela_shader_build as vela_shader;

#[cfg(feature = "baked-light")]
#[path = "src/baked_contracts.rs"]
mod baked_contracts;
#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
mod contracts;
#[cfg(feature = "render-forward-plus")]
#[path = "src/forward_plus_contracts.rs"]
mod forward_plus_contracts;
#[cfg(feature = "gpu")]
#[path = "src/lit_flags.rs"]
mod lit_flags;
#[cfg(feature = "gpu")]
use lit_flags::LitGroup0Flags;
#[cfg(feature = "render-hybrid")]
#[path = "src/vis_compute_contracts.rs"]
mod vis_compute_contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/contracts.rs");
        println!("cargo::rerun-if-changed=src/lit_flags.rs");
        #[cfg(feature = "render-forward-plus")]
        println!("cargo::rerun-if-changed=src/forward_plus_contracts.rs");
        #[cfg(feature = "render-hybrid")]
        println!("cargo::rerun-if-changed=src/vis_compute_contracts.rs");

        let features = LitGroup0Flags::compiled();
        let flags = features.defines();
        // Reflection exposes these contracts even when the pass is not built.
        for contract in contracts::all_lighting_contracts() {
            let enabled = match contract.name.as_ref() {
                "shadow_depth" => features.csm,
                "prepass" | "tonemap" => cfg!(feature = "hdr"),
                "gtao" => cfg!(feature = "gtao"),
                "contact_shadows" => cfg!(feature = "contact-shadows"),
                "light_grid" => features.clustered_lights,
                "god_rays" | "froxel_scatter" | "froxel_integrate" => features.volumetric_fog,
                _ => true,
            };
            if enabled {
                vela_shader::emit(contract, &flags)?;
            }
        }
        #[cfg(feature = "baked-light")]
        {
            println!("cargo::rerun-if-changed=src/baked_contracts.rs");
            let baked: Vec<_> = flags.into_iter().chain([(true, "VELA_BAKED")]).collect();
            vela_shader::emit_from("prepass", baked_contracts::prepass_baked_contract(), &baked)?;
            vela_shader::emit_from(
                "forward_lit",
                baked_contracts::vis_resolve_baked_contract(),
                &baked,
            )?;
            #[cfg(feature = "hdr-transparency")]
            vela_shader::emit_from(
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
    }
    Ok(())
}
