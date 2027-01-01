#[cfg(feature = "gpu")]
extern crate vela_shader_build as vela_shader;

#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
pub mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/contracts.rs");
        vela_shader::emit(
            contracts::post_contract(),
            &[
                (cfg!(feature = "temporal-upscaling"), "VELA_UPSCALE"),
                (cfg!(feature = "deformation"), "VELA_DEFORMATION"),
            ],
        )?;
    }
    Ok(())
}
