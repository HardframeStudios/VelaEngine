#[cfg(not(feature = "gpu"))]
fn main() {}

#[cfg(feature = "gpu")]
#[path = "src/contract.rs"]
pub mod contract;
#[cfg(feature = "gpu")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=src/contract.rs");
    let source = vela_shader::preprocess_file("src/shaders/particles.glsl")?;
    let compiled = vela_shader::glsl::compile_preprocessed(source, contract::particles())?;
    compiled.emit_rerun_if_changed();
    compiled.write_to_out_dir("particles")?;
    Ok(())
}
