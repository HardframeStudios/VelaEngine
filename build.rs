fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        compile("scene")?;
        compile("instance_scatter")?;
        compile("cloud_compute")?;
        compile("cloud_render")?;
        #[cfg(feature = "hud")]
        compile("hud")?;
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn compile(name: &str) -> Result<(), Box<dyn std::error::Error>> {
    let shader = wesl::Compiler::default()
        .compile(format!("src/shaders/{name}.wesl"))
        .map_err(|error| format!("WESL ({name}): {error}"))?;
    shader.emit_rerun_if_changed();
    shader.write_artifact(name);
    Ok(())
}
