#[path = "src/contracts.rs"]
mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut source = vela_shader::preprocess_file("src/shaders/optics.glsl")?;
    for (enabled, symbol) in [
        (
            cfg!(feature = "rough-transmission"),
            "VELA_ROUGH_TRANSMISSION",
        ),
        (cfg!(feature = "dispersion"), "VELA_DISPERSION"),
        (cfg!(feature = "iridescence"), "VELA_FILM"),
        (cfg!(feature = "scattering"), "VELA_SCATTER"),
    ] {
        if enabled {
            source
                .source
                .insert_str("#version 450".len(), &format!("\n#define {symbol} 1"));
        }
    }
    let compiled = vela_shader::glsl::compile_preprocessed(source, contracts::optics())?;
    compiled.emit_rerun_if_changed();
    compiled.write_to_out_dir("optics")?;
    #[cfg(feature = "caustics")]
    {
        let photons =
            vela_shader::compile_glsl_file("src/shaders/photons.glsl", contracts::photons())?;
        photons.emit_rerun_if_changed();
        photons.write_to_out_dir("photons")?;
    }
    Ok(())
}
