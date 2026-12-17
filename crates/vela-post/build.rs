#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
pub mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/contracts.rs");
        let mut source = vela_shader::preprocess_file("src/shaders/post.glsl")?;
        if cfg!(feature = "temporal-upscaling") {
            source
                .source
                .insert_str("#version 450".len(), "\n#define VELA_UPSCALE 1");
        }
        if cfg!(feature = "deformation") {
            source
                .source
                .insert_str("#version 450".len(), "\n#define VELA_DEFORMATION 1");
        }
        let compiled = vela_shader::glsl::compile_preprocessed(source, contracts::post_contract())?;
        compiled.emit_rerun_if_changed();
        compiled.write_to_out_dir("post")?;
    }
    Ok(())
}
