fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        compile("scene", "scene")?;
        compile("cloud_compute", "cloud_compute")?;
        compile("cloud_render", "cloud_render")?;
        #[cfg(feature = "hud")]
        compile("hud", "hud")?;
        #[cfg(feature = "reef")]
        compile("scene", "reef")?;
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn compile(module: &str, name: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mut compiler = wesl::Compiler::default();
    compiler.options.features.set("reef", name == "reef");
    let shader = compiler
        .compile(format!("src/shaders/{module}.wesl"))
        .map_err(|error| format!("WESL ({name}): {error}"))?;
    shader.emit_rerun_if_changed();
    shader.write_artifact(name);
    Ok(())
}
