#[cfg(feature = "gpu")]
#[path = "src/contracts.rs"]
pub mod contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/contracts.rs");
        let compiled =
            vela_shader::compile_glsl_file("src/shaders/post.glsl", contracts::post_contract())?;
        compiled.emit_rerun_if_changed();
        compiled.write_to_out_dir("post")?;
    }
    Ok(())
}
