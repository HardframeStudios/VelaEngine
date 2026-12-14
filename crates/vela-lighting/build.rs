fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        compile("forward_lit")?;
        compile("depth_pyramid")?;
        compile("occlusion")?;
        compile("cluster_cull")?;
        compile("dag_cull")?;
        compile("cluster_compact")?;
        compile("instance_cull")?;
        #[cfg(feature = "csm")]
        compile("shadow_depth")?;
        #[cfg(feature = "hdr")]
        {
            compile("prepass")?;
            compile("tonemap")?;
        }
        #[cfg(feature = "gtao")]
        compile("gtao")?;
        #[cfg(feature = "contact-shadows")]
        compile("contact_shadows")?;
        #[cfg(feature = "clustered-lights")]
        compile("light_grid")?;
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
