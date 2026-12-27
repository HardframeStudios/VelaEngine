#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
pub mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(all(not(feature = "gpu"), feature = "contracts"))]
    let _ = core::mem::size_of::<vela_shader::ShaderContract>();
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/contracts.rs");
        let mut source = vela_shader::preprocess_file("src/shaders/post.glsl")?;
        source.define_enabled(&[
            (cfg!(feature = "temporal-upscaling"), "VELA_UPSCALE"),
            (cfg!(feature = "deformation"), "VELA_DEFORMATION"),
        ]);
        let compiled = vela_shader::glsl::compile_preprocessed(source, contracts::post_contract())?;
        compiled.emit_rerun_if_changed();
        compiled.write_to_out_dir("post")?;
        let mut needs = vela_shader::ShaderNeeds::default();
        needs.add(&compiled, |_| &["post"])?;
        needs.write_to_out_dir()?;
    }
    Ok(())
}
