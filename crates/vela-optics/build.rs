extern crate vela_shader_build as vela_shader;

#[path = "src/contracts.rs"]
mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/contracts.rs");
    vela_shader::emit(
        contracts::optics(),
        &[
            (
                cfg!(feature = "rough-transmission"),
                "VELA_ROUGH_TRANSMISSION",
            ),
            (cfg!(feature = "dispersion"), "VELA_DISPERSION"),
            (cfg!(feature = "iridescence"), "VELA_FILM"),
            (cfg!(feature = "scattering"), "VELA_SCATTER"),
        ],
    )?;
    #[cfg(feature = "caustics")]
    vela_shader::emit(contracts::photons(), &[])?;
    Ok(())
}
